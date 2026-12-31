import { useEffect, useState } from "react";
import { api, defaultConfig, PairingRequiredError, type CourtCalibration, type CourtReference, type ExportMode, type ExportQuality, type ExportRecord, type Job, type MovementReport, type PoseFrame, type ProcessConfig, type Rally, type ShuttleDetector, type ShuttleReport, type Track, type VideoMetadata } from "./types";
import VideoStage from "./VideoStage";
import CourtCalibrator, { SHORT_LABELS, type CalibrationPick } from "./CourtCalibrator";
import MovementPanel from "./MovementPanel";
import ShuttlePanel from "./ShuttlePanel";

type View = "library" | "studio";
type PairState = { needed: boolean; code: string; error: string; busy: boolean };
type PreviewRequest = { rallyId: string; token: number };

function formatTime(seconds: number) {
  const mins = Math.floor(seconds / 60);
  const secs = (seconds % 60).toFixed(1).padStart(4, "0");
  return `${mins}:${secs}`;
}

function formatBytes(bytes: number | null) {
  if (bytes == null) return "";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function ConfigFields({ config, onChange, poseOnly = false }: { config: ProcessConfig; onChange: (config: ProcessConfig) => void; poseOnly?: boolean }) {
  const number = (key: keyof ProcessConfig, label: string, step: number, min: number, max: number) => <label key={key}><span>{label}</span><input type="number" value={config[key] as number} step={step} min={min} max={max} onChange={(event) => onChange({ ...config, [key]: Number(event.target.value) })} /></label>;
  return <div className="config-grid">
    {number("pose_fps", "Pose sample rate (fps)", 1, 2, 30)}
    {!poseOnly && number("lightweight_fps", "Tracking sample rate (fps)", 1, 2, 15)}
    {number("pre_rally_buffer", "Pre-rally pose buffer (s)", 0.25, 0, 10)}
    {number("post_rally_buffer", "Post-rally pose buffer (s)", 0.25, 0, 10)}
    {!poseOnly && number("person_confidence", "Person detection threshold", 0.05, 0.05, 0.9)}
    {number("keypoint_confidence", "Joint confidence threshold", 0.05, 0.05, 0.9)}
    <label><span>Processing device</span><select value={config.device} onChange={(event) => onChange({ ...config, device: event.target.value })}><option value="auto">Automatic (GPU if available)</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option></select></label>
    {!poseOnly && <label><span>Shuttle detector (new analyses)</span><select value={config.shuttle_detector || "motion"} onChange={(event) => onChange({ ...config, shuttle_detector: event.target.value as ShuttleDetector })}><option value="motion">Motion (default)</option><option value="tracknetv3">TrackNetV3 (learned; slower; downloads weights on first use)</option></select></label>}
    {!poseOnly && (config.shuttle_detector || "motion") === "tracknetv3" && <label><span>TrackNetV3 sliding-window ensemble</span><select value={config.tracknet_ensemble ? "yes" : "no"} onChange={(event) => onChange({ ...config, tracknet_ensemble: event.target.value === "yes" })}><option value="no">Off (about eight times faster)</option><option value="yes">On</option></select></label>}
  </div>;
}

export default function App() {
  const [view, setView] = useState<View>("library");
  const [videos, setVideos] = useState<VideoMetadata[]>([]);
  const [video, setVideo] = useState<VideoMetadata | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [rallies, setRallies] = useState<Rally[]>([]);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [poseCache, setPoseCache] = useState<Record<string, PoseFrame[]>>({});
  const [visiblePlayers, setVisiblePlayers] = useState<number[]>([]);
  const [activeRally, setActiveRally] = useState<Rally | null>(null);
  const [selectedRally, setSelectedRally] = useState(0);
  const [rallyEdit, setRallyEdit] = useState({ start: 0, end: 0 });
  const [summary, setSummary] = useState<Awaited<ReturnType<typeof api.summary>> | null>(null);
  const [config, setConfig] = useState<ProcessConfig>(defaultConfig);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [notice, setNotice] = useState("");
  const [pair, setPair] = useState<PairState>({ needed: false, code: "", error: "", busy: false });
  const [engineOnline, setEngineOnline] = useState<boolean | null>(null);
  const [dragging, setDragging] = useState(false);
  const [editingSettings, setEditingSettings] = useState(false);
  const [exports, setExports] = useState<ExportRecord[]>([]);
  const [exportMode, setExportMode] = useState<ExportMode>("merged");
  const [exportQuality, setExportQuality] = useState<ExportQuality>("accurate");
  const [exportBusy, setExportBusy] = useState(false);
  const [includeBusy, setIncludeBusy] = useState<string | null>(null);
  const [previewRequest, setPreviewRequest] = useState<PreviewRequest | null>(null);
  const [calibration, setCalibration] = useState<CourtCalibration | null>(null);
  const [references, setReferences] = useState<CourtReference[]>([]);
  const [movement, setMovement] = useState<MovementReport | null>(null);
  const [calibrating, setCalibrating] = useState(false);
  const [calibPoints, setCalibPoints] = useState<Record<string, CalibrationPick>>({});
  const [activeRef, setActiveRef] = useState<string | null>(null);
  const [calibFrame, setCalibFrame] = useState(1);
  const [calibBusy, setCalibBusy] = useState(false);
  const [seekRequest, setSeekRequest] = useState<{ time: number; token: number } | null>(null);
  const [shuttle, setShuttle] = useState<ShuttleReport | null>(null);

  const showError = (error: unknown) => {
    if (error instanceof PairingRequiredError) {
      setPair((value) => ({ ...value, needed: true }));
      setNotice("Enter the pairing code printed by your local engine.");
    } else setNotice(error instanceof Error ? error.message : String(error));
  };

  const refreshVideos = async () => {
    try {
      const result = await api.videos();
      setVideos(result.videos);
      setPair((value) => ({ ...value, needed: false }));
      setEngineOnline(true);
    } catch (error) {
      setEngineOnline(false);
      showError(error);
    }
  };

  useEffect(() => { refreshVideos(); }, []);
  useEffect(() => { api.health().then(() => setEngineOnline(true)).catch(() => setEngineOnline(false)); }, []);
  useEffect(() => {
    const rally = rallies[selectedRally];
    if (rally) setRallyEdit({ start: rally.start_ts, end: rally.end_ts });
  }, [selectedRally, rallies.find((rally) => rally.index === selectedRally)?.id]);

  const loadMovement = async (jobId: string) => {
    try { setMovement((await api.movement(jobId)).movement); }
    catch (error) { showError(error); }
  };

  const loadShuttle = async (jobId: string) => {
    try { setShuttle(await api.shuttle(jobId)); }
    catch (error) { showError(error); }
  };

  const trackShuttle = async (detector: ShuttleDetector, ensemble: boolean) => {
    if (!job) return;
    try {
      setJob((await api.trackShuttle(job.id, detector, ensemble)).job);
      setNotice(detector === "tracknetv3"
        ? `Tracking the shuttle with TrackNetV3${ensemble ? " (sliding-window ensemble)" : ""}. The first run downloads its weights (136 MB); existing pose and tracking results are reused.`
        : "Tracking the shuttle at full frame rate with the motion detector. Existing pose and tracking results are reused.");
    } catch (error) { showError(error); }
  };

  const loadOutputs = async (jobId: string, withMovement = false) => {
    try {
      const [trackResult, summaryResult, exportResult] = await Promise.all([api.tracks(jobId), api.summary(jobId), api.exports(jobId)]);
      setTracks(trackResult.tracks);
      setSummary(summaryResult);
      setExports(exportResult.exports);
      setVisiblePlayers([...new Set(trackResult.tracks.map((track) => track.playerId))].sort((a, b) => a - b));
      if (withMovement) await loadMovement(jobId);
      await loadShuttle(jobId);
    } catch (error) { showError(error); }
  };

  const loadCalibration = async (videoId: string) => {
    const result = await api.calibration(videoId);
    setCalibration(result.calibration);
    setReferences(result.reference_points);
    return result.calibration;
  };

  const selectVideo = async (id: string, viewAfter = "studio" as View) => {
    try {
      const result = await api.video(id);
      setVideo(result.video);
      setJob(result.job);
      setRallies([]);
      setTracks([]);
      setPoseCache({});
      setExports([]);
      setMovement(null);
      setShuttle(null);
      setCalibrating(false);
      setActiveRally(null);
      setSelectedRally(0);
      setView(viewAfter);
      const calibrated = await loadCalibration(id);
      if (result.job) {
        setConfig({ ...defaultConfig, ...JSON.parse(result.job.config_json) });
        const details = await api.job(result.job.id);
        setRallies(details.rallies);
        if (details.job.status === "completed") await loadOutputs(details.job.id, Boolean(calibrated));
      }
    } catch (error) { showError(error); }
  };

  const upload = async (file: File) => {
    if (!/\.(mp4|mov)$/i.test(file.name)) {
      setNotice("Choose an MP4 or MOV video.");
      return;
    }
    setUploading(true);
    setNotice("Copying footage into local storage and reading FFmpeg metadata…");
    try {
      const result = await api.upload(file);
      await refreshVideos();
      await selectVideo(result.video.id);
      setNotice("Video imported. Review the metadata, then start local processing.");
    } catch (error) { showError(error); }
    finally { setUploading(false); }
  };

  const start = async (reprocess = false) => {
    if (!video || !job && reprocess) return;
    setBusy(true);
    setNotice("");
    try {
      if (reprocess && job) await api.reprocess(job.id, config);
      else if (video) {
        const result = await api.start(video.id, config);
        setJob(result.job);
      }
      setPoseCache({});
      setEditingSettings(false);
      await refreshVideos();
    } catch (error) { showError(error); }
    finally { setBusy(false); }
  };

  useEffect(() => {
    if (!job || !["queued", "running"].includes(job.status)) return;
    let disposed = false;
    const poll = async () => {
      try {
        const result = await api.job(job.id);
        if (disposed) return;
        setJob(result.job);
        setRallies(result.rallies);
        if (result.job.status === "completed") {
          await loadOutputs(result.job.id, Boolean(calibration));
          await refreshVideos();
        }
        if (result.job.status === "failed") setNotice(result.job.error || "Processing failed");
      } catch (error) { if (!disposed) showError(error); }
    };
    const interval = window.setInterval(poll, 900);
    poll();
    return () => { disposed = true; window.clearInterval(interval); };
  }, [job?.id, job?.status]);

  const exportsActive = exports.some((item) => item.status === "queued" || item.status === "running");
  useEffect(() => {
    if (!job || !exportsActive) return;
    let disposed = false;
    const poll = async () => {
      try {
        const result = await api.exports(job.id);
        if (!disposed) setExports(result.exports);
      } catch (error) { if (!disposed) showError(error); }
    };
    const interval = window.setInterval(poll, 1000);
    poll();
    return () => { disposed = true; window.clearInterval(interval); };
  }, [job?.id, exportsActive]);

  useEffect(() => {
    if (!job || !activeRally || poseCache[activeRally.id]) return;
    let cancelled = false;
    api.poses(job.id, activeRally.id).then((result) => {
      if (!cancelled) setPoseCache((cache) => ({ ...cache, [activeRally.id]: result.frames }));
    }).catch((error) => { if (!cancelled) showError(error); });
    return () => { cancelled = true; };
  }, [job?.id, activeRally?.id]);

  const cancel = async () => {
    if (!job) return;
    try { setJob((await api.cancel(job.id)).job); setNotice("Cancellation requested. Completed checkpoints are retained."); }
    catch (error) { showError(error); }
  };
  const resume = async () => {
    if (!job) return;
    try { setJob((await api.resume(job.id)).job); setNotice("Resuming from saved checkpoints…"); }
    catch (error) { showError(error); }
  };
  const pairEngine = async () => {
    setPair((value) => ({ ...value, busy: true, error: "" }));
    try {
      const result = await api.pair(pair.code);
      api.setToken(result.token);
      setPair((value) => ({ ...value, needed: false, code: "" }));
      await refreshVideos();
    } catch (error) {
      setPair((value) => ({ ...value, error: error instanceof Error ? error.message : String(error) }));
    } finally { setPair((value) => ({ ...value, busy: false })); }
  };

  const saveRally = async (confirmOnly = false) => {
    if (!job) return;
    const rally = rallies[selectedRally];
    if (!rally) return;
    setBusy(true);
    try {
      const result = await api.updateRally(job.id, rally.id, confirmOnly ? { confirm: true } : { start_ts: rallyEdit.start, end_ts: rallyEdit.end });
      setJob(result.job);
      setRallies((current) => current.map((item) => item.id === rally.id ? result.rally : item));
      setPoseCache({});
      setNotice(confirmOnly ? "Rally boundaries marked as reviewed." : "Boundaries saved. Only the affected pose interval will be refreshed.");
    } catch (error) { showError(error); }
    finally { setBusy(false); }
  };

  const setIncluded = async (rally: Rally, included: boolean) => {
    if (!job) return;
    setIncludeBusy(rally.id);
    try {
      const result = await api.updateRally(job.id, rally.id, { included });
      setRallies((current) => current.map((item) => item.id === rally.id ? result.rally : item));
    } catch (error) { showError(error); }
    finally { setIncludeBusy(null); }
  };

  const preview = (rally: Rally) => {
    setSelectedRally(rally.index);
    setPreviewRequest({ rallyId: rally.id, token: Date.now() });
  };

  const startExport = async () => {
    if (!job) return;
    setExportBusy(true);
    setNotice("");
    try {
      const result = await api.createExport(job.id, { mode: exportMode, quality: exportQuality });
      setExports((current) => [result.export, ...current]);
      setNotice("Export queued. Footage is cut locally from the preserved original.");
    } catch (error) { showError(error); }
    finally { setExportBusy(false); }
  };

  const exportAction = async (item: ExportRecord, action: "cancel" | "resume" | "delete") => {
    try {
      if (action === "delete") {
        await api.deleteExport(item.id);
        setExports((current) => current.filter((entry) => entry.id !== item.id));
      } else {
        const result = action === "cancel" ? await api.cancelExport(item.id) : await api.resumeExport(item.id);
        setExports((current) => current.map((entry) => entry.id === item.id ? result.export : entry));
      }
    } catch (error) { showError(error); }
  };

  const downloadExport = async (item: ExportRecord) => {
    try {
      const url = await api.exportDownloadUrl(item.id);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = item.filename || "export";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
    } catch (error) { showError(error); }
  };

  const nextUnmarked = (points: Record<string, CalibrationPick>, after?: string) => {
    const order = references.map((reference) => reference.id);
    const start = after ? order.indexOf(after) + 1 : 0;
    return order.slice(start).find((id) => !points[id]) || order.find((id) => !points[id]) || null;
  };

  const startCalibrating = () => {
    if (!video) return;
    const points: Record<string, CalibrationPick> = {};
    for (const point of calibration?.points || []) points[point.ref] = { x: point.x, y: point.y };
    setCalibPoints(points);
    setActiveRef(nextUnmarked(points));
    const frame = calibration?.frame_ts ?? Math.min(1, video.duration / 2);
    setCalibFrame(frame);
    setSeekRequest({ time: frame, token: Date.now() });
    setCalibrating(true);
  };

  const pickCourtPoint = (x: number, y: number) => {
    if (!activeRef) return;
    setCalibPoints((current) => {
      const updated = { ...current, [activeRef]: { x, y } };
      setActiveRef(nextUnmarked(updated, activeRef));
      return updated;
    });
  };

  const saveCalibration = async () => {
    if (!video || !job) return;
    setCalibBusy(true);
    setNotice("");
    try {
      const result = await api.saveCalibration(video.id, calibFrame, Object.entries(calibPoints).map(([ref, point]) => ({ ref, x: point.x, y: point.y })));
      setCalibration(result.calibration);
      setCalibrating(false);
      setNotice(`Court calibrated: fit error ${(result.calibration.rms_residual_m * 100).toFixed(1)} cm over ${result.calibration.point_count} points.`);
      if (job.status === "completed") await loadMovement(job.id);
    } catch (error) { showError(error); }
    finally { setCalibBusy(false); }
  };

  const removeCalibration = async () => {
    if (!video) return;
    setCalibBusy(true);
    try {
      await api.deleteCalibration(video.id);
      setCalibration(null);
      setMovement(null);
      setCalibrating(false);
      setNotice("Court calibration removed. Movement statistics are hidden until the court is calibrated again.");
    } catch (error) { showError(error); }
    finally { setCalibBusy(false); }
  };

  if (view === "studio" && video && job) {
    const activePoses = activeRally ? poseCache[activeRally.id] || [] : [];
    const completed = job.status === "completed";
    const selected = rallies[selectedRally];
    const includedRallies = rallies.filter((rally) => rally.included !== false);
    const includedDuration = includedRallies.reduce((sum, rally) => sum + rally.end_ts - rally.start_ts, 0);
    const removedBetween = includedRallies.length
      ? Math.max(...includedRallies.map((rally) => rally.end_ts)) - Math.min(...includedRallies.map((rally) => rally.start_ts)) - includedDuration
      : 0;
    const exportActive = exports.some((item) => item.status === "queued" || item.status === "running");
    const calibrationMarkers = references.filter((reference) => calibPoints[reference.id]).map((reference) => ({ ...calibPoints[reference.id], label: SHORT_LABELS[reference.id] || reference.label }));
    const shuttleIndex = activeRally ? activeRally.index : selectedRally;
    const shuttleFlights = shuttle?.rallies.find((item) => item.index === shuttleIndex)?.flights || null;
    return <div className="app studio-app">
      <header className="topbar">
        <button className="brand" onClick={() => { setView("library"); refreshVideos(); }}><span className="brand-mark">S</span><span>ShuttleStance</span></button>
        <div className="studio-breadcrumb"><span>Library</span><span>/</span><b>{video.original_name}</b></div>
        <div className="engine-status"><span className={`status-dot ${engineOnline ? "online" : ""}`} />{engineOnline ? "Local engine" : "Engine offline"}</div>
      </header>
      <main className="studio-main">
        <div className="studio-heading">
          <div><div className="eyebrow">LOCAL ANALYSIS</div><h1>{video.original_name}</h1><p>{video.width}×{video.height} · {video.codec.toUpperCase()} · {video.duration < 60 ? `${video.duration.toFixed(2)} seconds` : formatTime(video.duration)}</p></div>
          <div className="heading-actions">
            {["running", "queued"].includes(job.status) && <button className="button secondary" onClick={cancel}>Cancel</button>}
            {(job.status === "failed" || job.status === "cancelled") && <button className="button secondary" onClick={resume}>Resume checkpoints</button>}
            {completed && <button className="button secondary" onClick={() => start(true)} disabled={busy}>Reprocess pose</button>}
            {(!job || job.status === "failed" || job.status === "cancelled") && <button className="button primary" onClick={() => start()} disabled={busy}>Start processing</button>}
          </div>
        </div>
        {notice && <div className={`notice ${job.status === "failed" ? "error" : ""}`}><span>ℹ</span>{notice}<button onClick={() => setNotice("")} aria-label="Dismiss">×</button></div>}
        {job.status !== "completed" && <div className="progress-panel panel">
          <div className="progress-heading"><div><b>{job.stage === "queued" ? "Queued locally" : job.stage.replaceAll("_", " ")}</b><span>{job.message}</span></div><strong>{Math.round(job.progress * 100)}%</strong></div>
          <div className="progress-track"><span style={{ width: `${job.progress * 100}%` }} /></div>
          {job.error && <pre className="error-details">{job.error}</pre>}
          <p className="small muted">Models and footage are processed on this computer. No video is uploaded to Neon or cloud object storage.</p>
        </div>}
        <div className="analysis-layout">
          <div className="stage-column">
            <VideoStage video={video} job={job} rallies={rallies} tracks={tracks} poses={activePoses} visiblePlayers={visiblePlayers} onVisiblePlayers={setVisiblePlayers} onActiveRally={setActiveRally} onTime={() => undefined} previewRequest={previewRequest} seekRequest={seekRequest} courtLines={calibration?.overlay} markers={calibrating ? calibrationMarkers : undefined} pickMode={calibrating} onPick={pickCourtPoint} shuttle={shuttleFlights} />
            {completed && (movement ? <MovementPanel report={movement} rallies={rallies} calibration={calibration} /> : <section className="panel movement-panel placeholder"><div className="eyebrow">MOVEMENT</div><p className="small muted">Distance, speed and court position need the court mapped to metres. Use <b>Court calibration</b> to mark the line intersections on a frame.</p></section>)}
          </div>
          <aside className="analysis-sidebar">
            <CourtCalibrator calibration={calibration} references={references} points={calibPoints} activeRef={activeRef} editing={calibrating} frameTs={calibFrame} videoDuration={video.duration} busy={calibBusy}
              onStartEditing={startCalibrating} onCancel={() => setCalibrating(false)} onSave={saveCalibration} onRemove={removeCalibration}
              onSetActive={setActiveRef} onClearPoint={(ref) => { setCalibPoints((current) => { const updated = { ...current }; delete updated[ref]; return updated; }); setActiveRef(ref); }}
              onFrameTs={setCalibFrame} onShowFrame={() => setSeekRequest({ time: calibFrame, token: Date.now() })} />
            {completed && <ShuttlePanel report={shuttle} rallies={rallies} activeIndex={shuttleIndex} jobActive={busy || ["running", "queued"].includes(job.status)} onSeek={(time) => setSeekRequest({ time, token: Date.now() })} onTrack={trackShuttle} />}
            <section className="panel">
              <div className="panel-title"><div><div className="eyebrow">RALLY CANDIDATES</div><h3>{rallies.length || "—"}</h3></div><span className="subtle-badge">Review required</span></div>
              <p className="small muted">Activity-based intervals, not shuttle/contact detection. Correct or confirm boundaries before relying on them.</p>
              <div className="rally-list">
                {rallies.map((rally) => <div key={rally.id} className={`rally-item ${selectedRally === rally.index ? "selected" : ""} ${rally.included === false ? "excluded" : ""}`}>
                  <button className="rally-card" onClick={() => setSelectedRally(rally.index)}>
                    <span className="rally-number">{String(rally.index + 1).padStart(2, "0")}</span>
                    <span><b>{rally.start_ts.toFixed(2)}–{rally.end_ts.toFixed(2)}s</b><small>{(rally.end_ts - rally.start_ts).toFixed(1)}s · {rally.review_status || "candidate"} · pose {rally.pose_status}</small></span>
                    <span className="confidence-mini"><i style={{ width: `${rally.confidence * 100}%` }} /></span>
                  </button>
                  {completed && <div className="rally-item-actions">
                    <label className="include-toggle" title={rally.included === false ? "Excluded from export" : "Included in export"}><input type="checkbox" aria-label={`Include rally ${rally.index + 1} in export`} checked={rally.included !== false} disabled={includeBusy === rally.id} onChange={(event) => setIncluded(rally, event.target.checked)} /><span>Export</span></label>
                    <button className="text-button" onClick={() => preview(rally)}>Preview</button>
                  </div>}
                </div>)}
                {!rallies.length && <p className="small muted">{job.status === "completed" ? "No candidate intervals stored." : "Candidates will appear after full-video tracking."}</p>}
              </div>
              {selected && completed && <div className="rally-editor">
                <div className="eyebrow">BOUNDARY REVIEW</div>
                <label>Start (seconds)<input aria-label="Rally start seconds" type="number" min={0} max={video.duration} step={0.033} value={rallyEdit.start} onChange={(event) => setRallyEdit({ ...rallyEdit, start: Number(event.target.value) })} /></label>
                <label>End (seconds)<input aria-label="Rally end seconds" type="number" min={0} max={video.duration} step={0.033} value={rallyEdit.end} onChange={(event) => setRallyEdit({ ...rallyEdit, end: Number(event.target.value) })} /></label>
                <div className="rally-editor-actions"><button className="button secondary" onClick={() => saveRally(true)} disabled={busy}>Confirm as reviewed</button><button className="button primary" onClick={() => saveRally()} disabled={busy}>Save & refresh pose</button></div>
                {selected.original_start_ts != null && <p className="small muted">Original detection: {selected.original_start_ts.toFixed(2)}–{selected.original_end_ts?.toFixed(2)}s</p>}
              </div>}
            </section>
            {completed && <section className="panel export-panel">
              <div className="panel-title"><div><div className="eyebrow">RALLY EXPORT</div><h3>{includedRallies.length} of {rallies.length} included</h3></div><span className="subtle-badge">{exportQuality === "accurate" ? "Exact cuts" : "Keyframe cuts"}</span></div>
              <p className="small muted export-summary">{includedRallies.length ? <><b>{includedDuration.toFixed(1)} s</b> of play{includedRallies.length > 1 ? <> · <b>{removedBetween.toFixed(1)} s</b> between rallies removed</> : null}. </> : "Tick at least one rally to export. "}Clips are cut locally from the preserved original.</p>
              <div className="export-controls">
                <label><span>Output</span><select aria-label="Export output" value={exportMode} onChange={(event) => setExportMode(event.target.value as ExportMode)}><option value="merged">One merged clip (MP4)</option><option value="individual">One file per rally (ZIP + manifest)</option></select></label>
                <label><span>Quality</span><select aria-label="Export quality" value={exportQuality} onChange={(event) => setExportQuality(event.target.value as ExportQuality)}><option value="accurate">Accurate — re-encoded, exact boundaries</option><option value="fast">Fast — stream copy, starts on keyframes</option></select></label>
                <button className="button primary" onClick={startExport} disabled={exportBusy || exportActive || !includedRallies.length}>{exportBusy ? "Queueing…" : "Export rallies"}</button>
              </div>
              {exports.length > 0 && <div className="export-list">
                {exports.map((item) => <div key={item.id} className={`export-item ${item.status}`}>
                  <div className="export-row">
                    <div className="export-info">
                      <b>{item.filename || `${item.mode === "merged" ? "Merged clip" : "Per-rally ZIP"} · ${item.quality}`}</b>
                      <small>{item.status === "completed" ? `${formatBytes(item.output_size)} · ${item.output_duration?.toFixed(2)} s` : item.message || item.status}</small>
                      {item.status === "completed" && item.intervals && (() => {
                        const expansion = item.intervals.reduce((sum, segment) => sum + (segment.exported_end_ts - segment.exported_start_ts) - (segment.requested_end_ts - segment.requested_start_ts), 0);
                        return expansion > 0.05 ? <small className="warning-text">Includes {expansion.toFixed(1)} s outside the rally boundaries (stream copy can only start on a keyframe).</small> : null;
                      })()}
                      {item.stale && <small className="warning-text">Rally boundaries changed after this export was created.</small>}
                      {item.error && <small className="error-details">{item.error}</small>}
                    </div>
                    <div className="export-actions">
                      {item.status === "completed" && <button className="button secondary" onClick={() => downloadExport(item)}>Download</button>}
                      {(item.status === "queued" || item.status === "running") && <button className="button secondary" onClick={() => exportAction(item, "cancel")}>Cancel</button>}
                      {(item.status === "failed" || item.status === "cancelled") && <button className="button secondary" onClick={() => exportAction(item, "resume")}>Retry</button>}
                      {!(item.status === "queued" || item.status === "running") && <button className="text-button" onClick={() => exportAction(item, "delete")}>Delete</button>}
                    </div>
                  </div>
                  {(item.status === "queued" || item.status === "running") && <div className="progress-track"><span style={{ width: `${item.progress * 100}%` }} /></div>}
                  {item.status === "completed" && item.intervals && <details className="export-intervals"><summary>Exported intervals ({item.intervals.length})</summary>{item.intervals.map((segment) => <p key={segment.rally_id} className="small muted">Rally {segment.index + 1}: requested {segment.requested_start_ts.toFixed(2)}–{segment.requested_end_ts.toFixed(2)} s · exported {segment.exported_start_ts.toFixed(2)}–{segment.exported_end_ts.toFixed(2)} s{segment.file ? ` · ${segment.file}` : ""}</p>)}</details>}
                </div>)}
              </div>}
            </section>}
            <section className="panel processing-panel">
              <div className="panel-title"><div><div className="eyebrow">PROCESSING</div><h3>Run settings</h3></div><span className={`run-state ${job.status}`}>{job.status}</span></div>
              {!completed && !["running", "queued"].includes(job.status) && <ConfigFields config={config} onChange={(value) => { setConfig(value); setNotice("Settings saved for the next processing run."); }} />}
              {completed && !editingSettings && <div className="completed-settings"><p>Pose {JSON.parse(job.config_json).pose_fps} fps · tracking {JSON.parse(job.config_json).lightweight_fps} fps</p><p>Buffers +{JSON.parse(job.config_json).pre_rally_buffer}s / +{JSON.parse(job.config_json).post_rally_buffer}s</p><button className="text-button" onClick={() => { setConfig({ ...defaultConfig, ...JSON.parse(job.config_json) }); setEditingSettings(true); }}>Change pose settings</button></div>}
              {completed && editingSettings && <><ConfigFields config={config} onChange={setConfig} poseOnly /><div className="settings-actions"><button className="button secondary" onClick={() => setEditingSettings(false)}>Cancel</button><button className="button primary" onClick={() => start(true)} disabled={busy}>Apply & reprocess</button></div></>}
              <div className="run-details"><span>Model</span><b>{job.model_name || "YOLOv8n + YOLOv8n-pose"}</b><span>Device</span><b>{job.device || "Selected at runtime"}</b><span>Pipeline</span><b>{job.pipeline_version || "1.0.0"}</b><span>Attempt</span><b>{job.attempt}</b></div>
            </section>
            {summary?.pose && <section className="panel"><div className="eyebrow">POSE COVERAGE</div><div className="coverage-grid"><div><b>{summary.pose.rallies.reduce((sum, rally) => sum + rally.frames, 0)}</b><span>player frames</span></div><div><b>{Math.round((summary.pose.rallies.reduce((sum, rally) => sum + rally.measured_fraction, 0) / Math.max(summary.pose.rallies.length, 1)) * 100)}%</b><span>mean measured</span></div><div><b>{Math.round((summary.pose.rallies.reduce((sum, rally) => sum + rally.missing_fraction, 0) / Math.max(summary.pose.rallies.length, 1)) * 100)}%</b><span>mean missing</span></div></div><p className="small muted">Missing display coordinates are null; raw model values and states remain in the local checkpoint.</p></section>}
            <details className="panel metadata-panel"><summary>Video & run metadata</summary><dl><div><dt>Video ID</dt><dd>{video.id}</dd></div><div><dt>SHA-256</dt><dd className="hash">{video.sha256}</dd></div><div><dt>Frame rate</dt><dd>{video.r_frame_rate} avg {video.average_fps.toFixed(3)}</dd></div><div><dt>Pixel format</dt><dd>{video.pixel_format}</dd></div><div><dt>Frames</dt><dd>{video.frame_count ?? "Not reported"}</dd></div><div><dt>Job ID</dt><dd>{job.id}</dd></div><div><dt>Model hash</dt><dd className="hash">{job.model_sha256 || "Pending"}</dd></div></dl></details>
          </aside>
        </div>
      </main>
    </div>;
  }

  return <div className="app">
    <header className="topbar"><button className="brand" onClick={() => setView("library")}><span className="brand-mark">S</span><span>ShuttleStance</span></button><div className="topbar-right"><span className="local-badge">LOCAL-FIRST</span><div className="engine-status"><span className={`status-dot ${engineOnline ? "online" : ""}`} />{engineOnline ? "Local engine connected" : "Checking engine"}</div></div></header>
    <main className="library-main">
      <section className="library-hero"><div><div className="eyebrow">BADMINTON VIDEO ANALYSIS · MILESTONE 1</div><h1>Your footage.<br /><em>On your computer.</em></h1><p>Import a match, track both players and inspect timestamped 2D pose sequences — without sending your video to the cloud.</p></div><div className="hero-privacy"><span>◉</span><div><b>Local processing</b><p>Original footage, tracks and poses stay on your device.</p></div></div></section>
      {notice && <div className="notice"><span>ℹ</span>{notice}<button onClick={() => setNotice("")} aria-label="Dismiss">×</button></div>}
      {pair.needed && <section className="panel pairing-panel"><div><div className="eyebrow">BROWSER PAIRING</div><h2>Connect to your local engine</h2><p>Start the engine with <code>npm run engine</code>, then enter the pairing code shown in its terminal.</p></div><div className="pairing-form"><input aria-label="Pairing code" placeholder="PAIRING CODE" value={pair.code} onChange={(event) => setPair({ ...pair, code: event.target.value })} onKeyDown={(event) => { if (event.key === "Enter") pairEngine(); }} /><button className="button primary" onClick={pairEngine} disabled={pair.busy}>{pair.busy ? "Pairing…" : "Pair"}</button>{pair.error && <span className="field-error">{pair.error}</span>}</div></section>}
      <section className={`import-zone ${dragging ? "dragging" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event) => { event.preventDefault(); setDragging(false); const file = event.dataTransfer.files[0]; if (file) upload(file); }} onClick={() => document.getElementById("file-input")?.click()} role="button" tabIndex={0} onKeyDown={(event) => { if (event.key === "Enter") document.getElementById("file-input")?.click(); }}>
        <input id="file-input" type="file" accept=".mp4,.mov,video/mp4,video/quicktime" onChange={(event) => { const file = event.target.files?.[0]; if (file) upload(file); event.target.value = ""; }} hidden />
        <div className="upload-symbol">{uploading ? <span className="spinner" /> : "↑"}</div><h2>{uploading ? "Importing footage…" : "Import a match video"}</h2><p>Drop an MP4 or MOV file here, or <b>browse your device</b></p><span>Original footage is copied locally and never modified</span>
      </section>
      <section className="library-matches"><div className="section-heading"><div><div className="eyebrow">YOUR LIBRARY</div><h2>Imported matches</h2></div><span>{videos.length} {videos.length === 1 ? "video" : "videos"}</span></div>
        {videos.length ? <div className="video-list">{videos.map((item) => <button key={item.id} className="video-row" onClick={() => selectVideo(item.id)}><div className="video-thumb"><span>▶</span><small>{item.codec.toUpperCase()}</small></div><div className="video-row-info"><b>{item.original_name}</b><span>{item.width}×{item.height} · {formatTime(item.duration)} · {new Date(item.created_at * 1000).toLocaleDateString()}</span></div><span className={`video-state ${item.latest_status || "imported"}`}>{item.latest_status === "completed" ? "Analyzed" : item.latest_status || "Ready"}</span><span className="open-arrow">→</span></button>)}</div> : <div className="empty-library"><div className="court-lines"><i /><i /><i /></div><h3>No local matches yet</h3><p>Your imported videos and completed analyses will appear here.</p></div>}
      </section>
      <section className="principles"><div><b>01</b><span><strong>Detect & track</strong>YOLO person detection with ByteTrack across the full video.</span></div><div><b>02</b><span><strong>Estimate pose</strong>17 COCO joints with confidence and measured/interpolated states.</span></div><div><b>03</b><span><strong>Inspect honestly</strong>Candidate rally boundaries are review items, not ground truth.</span></div></section>
    </main>
  </div>;
}
