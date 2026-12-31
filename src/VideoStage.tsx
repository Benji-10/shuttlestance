import { useEffect, useRef, useState } from "react";
import { api, keypointNames, skeletonEdges, type Job, type PoseFrame, type Rally, type ShuttleFlight, type Track, type VideoMetadata } from "./types";

const palette = ["#c9f75a", "#54c8ff", "#ff9e64", "#ff78c6", "#b5a2ff"];

type Props = {
  video: VideoMetadata;
  job: Job;
  rallies: Rally[];
  tracks: Track[];
  poses: PoseFrame[];
  visiblePlayers: number[];
  onVisiblePlayers: (ids: number[]) => void;
  onActiveRally: (rally: Rally | null) => void;
  onTime: (time: number) => void;
  /** Ask the stage to jump to a rally's start (with a short lead-in) and play it. */
  previewRequest?: { rallyId: string; token: number } | null;
  /** Ask the stage to show a specific time and stay paused (used for court calibration). */
  seekRequest?: { time: number; token: number } | null;
  /** Court lines in normalised image coordinates (the last polyline is the net). */
  courtLines?: number[][][];
  /** Calibration markers in normalised image coordinates. */
  markers?: { x: number; y: number; label: string }[];
  /** When true, canvas clicks report positions for court calibration instead of selecting joints. */
  pickMode?: boolean;
  onPick?: (x: number, y: number) => void;
  /** Tracked shuttle flights of the interval being shown (normalised coordinates). */
  shuttle?: ShuttleFlight[] | null;
};

function playerColor(id: number, ids: number[]) {
  const index = ids.indexOf(id);
  return palette[index >= 0 ? index % palette.length : id % palette.length];
}

export default function VideoStage({ video, job, rallies, tracks, poses, visiblePlayers, onVisiblePlayers, onActiveRally, onTime, previewRequest, seekRequest, courtLines, markers, pickMode, onPick, shuttle }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showCourt, setShowCourt] = useState(true);
  const [showShuttle, setShowShuttle] = useState(true);
  const [selectedPlayer, setSelectedPlayer] = useState<number | null>(null);
  const [selectedJoint, setSelectedJoint] = useState<number | null>(null);
  const [mediaError, setMediaError] = useState("");
  const [mediaUrl, setMediaUrl] = useState("");
  const [aspect, setAspect] = useState(video.width / Math.max(video.height, 1));
  const timeRef = useRef(0);
  const activeRallyRef = useRef<string | null>(null);
  const config = JSON.parse(job.config_json) as { pose_fps: number };

  useEffect(() => {
    let cancelled = false;
    api.mediaUrl(video.id).then((url) => { if (!cancelled) setMediaUrl(url); }).catch((error) => setMediaError(error.message));
    return () => { cancelled = true; };
  }, [video.id]);

  useEffect(() => {
    const element = videoRef.current;
    if (!element) return;
    const metadata = () => setAspect(element.videoWidth / Math.max(element.videoHeight, 1));
    element.addEventListener("loadedmetadata", metadata);
    return () => element.removeEventListener("loadedmetadata", metadata);
  }, [mediaUrl]);

  useEffect(() => {
    let animation = 0;
    const draw = () => {
      const canvas = canvasRef.current;
      const element = videoRef.current;
      if (canvas && element) {
        const rect = canvas.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
          canvas.width = Math.round(rect.width * dpr);
          canvas.height = Math.round(rect.height * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, rect.width, rect.height);
          const timestamp = timeRef.current;
          const ids = [...new Set(tracks.map((track) => track.playerId))].sort((a, b) => a - b);
          const nearest = new Map<number, Track>();
          for (const track of tracks) {
            if (!visiblePlayers.includes(track.playerId)) continue;
            const delta = Math.abs(track.t - timestamp);
            const current = nearest.get(track.playerId);
            if (delta <= 0.28 && (!current || delta < Math.abs(current.t - timestamp))) nearest.set(track.playerId, track);
          }
          if (showBoxes) {
            for (const [id, track] of nearest) {
              const color = playerColor(id, ids);
              ctx.strokeStyle = color;
              ctx.globalAlpha = 0.82;
              ctx.lineWidth = 1.5;
              ctx.strokeRect(track.box[0] * rect.width, track.box[1] * rect.height, (track.box[2] - track.box[0]) * rect.width, (track.box[3] - track.box[1]) * rect.height);
              ctx.globalAlpha = 1;
              ctx.font = "600 11px Inter, system-ui, sans-serif";
              ctx.fillStyle = color;
              ctx.fillText(`PLAYER ${id}  ${Math.round(track.confidence * 100)}%`, track.box[0] * rect.width + 4, Math.max(14, track.box[1] * rect.height - 5));
            }
          }
          if (showSkeleton) {
            const poseIds = [...new Set(poses.map((pose) => pose.playerId))].sort((a, b) => a - b);
            const allIds = [...new Set([...ids, ...poseIds])].sort((a, b) => a - b);
            const framePlayers = new Map<number, PoseFrame>();
            for (const pose of poses) {
              if (!visiblePlayers.includes(pose.playerId)) continue;
              const delta = Math.abs(pose.timestamp - timestamp);
              const current = framePlayers.get(pose.playerId);
              const tolerance = Math.max(0.11, 0.55 / config.pose_fps);
              if (delta <= tolerance && (!current || delta < Math.abs(current.timestamp - timestamp))) framePlayers.set(pose.playerId, pose);
            }
            for (const [id, pose] of framePlayers) {
              const color = playerColor(id, allIds);
              ctx.lineWidth = id === selectedPlayer ? 3.5 : 2.4;
              ctx.lineCap = "round";
              ctx.globalAlpha = 0.92;
              for (const [a, b] of skeletonEdges) {
                const first = pose.keypoints[a];
                const second = pose.keypoints[b];
                if (first.x == null || first.y == null || second.x == null || second.y == null) continue;
                const interpolated = first.state === 1 || second.state === 1;
                ctx.setLineDash(interpolated ? [5, 4] : []);
                ctx.strokeStyle = color;
                ctx.beginPath();
                ctx.moveTo(first.x * rect.width, first.y * rect.height);
                ctx.lineTo(second.x * rect.width, second.y * rect.height);
                ctx.stroke();
              }
              ctx.setLineDash([]);
              pose.keypoints.forEach((joint, index) => {
                if (joint.x == null || joint.y == null) return;
                const selected = id === selectedPlayer && index === selectedJoint;
                ctx.fillStyle = joint.state === 1 ? "#f6c85f" : joint.confidence >= 0.5 ? color : "#ff9e64";
                ctx.beginPath();
                ctx.arc(joint.x * rect.width, joint.y * rect.height, selected ? 6 : joint.confidence >= 0.5 ? 3.5 : 4.5, 0, Math.PI * 2);
                ctx.fill();
                if (selected) {
                  ctx.strokeStyle = "#fff";
                  ctx.lineWidth = 2;
                  ctx.stroke();
                }
              });
              ctx.globalAlpha = 1;
            }
          }
          if (showCourt && courtLines) {
            ctx.lineWidth = 2;
            ctx.strokeStyle = "rgba(201, 247, 90, 0.95)";
            ctx.shadowColor = "rgba(0, 0, 0, 0.8)";
            ctx.shadowBlur = 3;
            courtLines.forEach((line, index) => {
              if (line.length < 2) return;
              ctx.setLineDash(index === courtLines.length - 1 ? [6, 6] : []);
              ctx.beginPath();
              ctx.moveTo(line[0][0] * rect.width, line[0][1] * rect.height);
              for (const [x, y] of line.slice(1)) ctx.lineTo(x * rect.width, y * rect.height);
              ctx.stroke();
            });
            ctx.setLineDash([]);
            ctx.shadowBlur = 0;
          }
          if (showShuttle && shuttle?.length) {
            const timestampNow = timeRef.current;
            for (const flight of shuttle) {
              if (flight.points.length < 2) continue;
              ctx.setLineDash([]);
              ctx.shadowBlur = 0;
              ctx.lineWidth = 1.2;
              ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
              ctx.beginPath();
              ctx.moveTo(flight.points[0][1] * rect.width, flight.points[0][2] * rect.height);
              for (const [, px, py] of flight.points.slice(1)) ctx.lineTo(px * rect.width, py * rect.height);
              ctx.stroke();
              // The recent part of the flight is drawn brighter; the point nearest the current time gets a marker.
              const recent = flight.points.filter(([t]) => t <= timestampNow + 0.017 && t >= timestampNow - 0.35);
              if (recent.length >= 2) {
                ctx.lineWidth = 2.5;
                ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
                ctx.beginPath();
                ctx.moveTo(recent[0][1] * rect.width, recent[0][2] * rect.height);
                for (const [, px, py] of recent.slice(1)) ctx.lineTo(px * rect.width, py * rect.height);
                ctx.stroke();
              }
              const inFlight = timestampNow >= flight.start_ts - 0.017 && timestampNow <= flight.end_ts + 0.017;
              if (inFlight && recent.length) {
                const [, px, py] = recent[recent.length - 1];
                ctx.beginPath();
                ctx.arc(px * rect.width, py * rect.height, 6, 0, Math.PI * 2);
                ctx.fillStyle = "#ffffff";
                ctx.fill();
                ctx.lineWidth = 2;
                ctx.strokeStyle = "#0b1213";
                ctx.stroke();
              }
            }
          }
          if (showCourt) {
            for (const marker of markers || []) {
              ctx.beginPath();
              ctx.arc(marker.x * rect.width, marker.y * rect.height, 5, 0, Math.PI * 2);
              ctx.fillStyle = "#ffffff";
              ctx.fill();
              ctx.lineWidth = 2;
              ctx.strokeStyle = "#0b1213";
              ctx.stroke();
              ctx.font = "600 10px Inter, system-ui, sans-serif";
              const label = marker.label;
              const textWidth = ctx.measureText(label).width;
              const left = Math.min(Math.max(marker.x * rect.width + 8, 2), rect.width - textWidth - 4);
              ctx.fillStyle = "rgba(11, 18, 19, 0.85)";
              ctx.fillRect(left - 3, marker.y * rect.height - 16, textWidth + 6, 14);
              ctx.fillStyle = "#edf3ed";
              ctx.fillText(label, left, marker.y * rect.height - 5);
            }
          }
        }
      }
      animation = requestAnimationFrame(draw);
    };
    animation = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animation);
  }, [tracks, poses, visiblePlayers, showSkeleton, showBoxes, showCourt, showShuttle, courtLines, markers, shuttle, selectedPlayer, selectedJoint, config.pose_fps]);

  const rallyAt = (timestamp: number) => rallies.find((rally) => timestamp >= rally.pose_start_ts && timestamp <= rally.pose_end_ts) || null;

  const updateRally = (timestamp: number) => {
    const rally = rallyAt(timestamp);
    if (rally?.id !== activeRallyRef.current) {
      activeRallyRef.current = rally?.id || null;
      onActiveRally(rally);
    }
  };

  const seek = (timestamp: number) => {
    const element = videoRef.current;
    if (!element) return;
    element.currentTime = Math.max(0, Math.min(video.duration - 0.001, timestamp));
    timeRef.current = element.currentTime;
    setTime(element.currentTime);
    onTime(element.currentTime);
    updateRally(element.currentTime);
  };

  const toggle = async () => {
    const element = videoRef.current;
    if (!element) return;
    if (element.paused) {
      try { await element.play(); } catch (error) { setMediaError(`Playback failed: ${error instanceof Error ? error.message : "unknown error"}`); }
    } else element.pause();
  };

  useEffect(() => {
    if (!previewRequest) return;
    const rally = rallies.find((item) => item.id === previewRequest.rallyId);
    const element = videoRef.current;
    if (!rally || !element) return;
    element.pause();
    seek(Math.max(0, rally.start_ts - 0.5));
    // Call play() directly: readyState dips during a seek and `loadeddata` does not fire again
    // for already-loaded media. The browser starts playback once the seek completes.
    element.play().catch((error) => {
      console.warn("Preview playback failed", error);
      if (!(error instanceof DOMException && error.name === "AbortError")) setMediaError(`Preview playback failed: ${error instanceof Error ? error.message : "unknown error"}`);
    });
  }, [previewRequest?.token]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!seekRequest) return;
    const element = videoRef.current;
    if (!element) return;
    element.pause();
    seek(seekRequest.time);
  }, [seekRequest?.token]); // eslint-disable-line react-hooks/exhaustive-deps

  const clickCanvas = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    if (pickMode) {
      if (x >= 0 && x <= 1 && y >= 0 && y <= 1) onPick?.(x, y);
      return;
    }
    let best: { player: number; joint: number; distance: number } = { player: -1, joint: -1, distance: Number.POSITIVE_INFINITY };
    for (const pose of poses) {
      if (Math.abs(pose.timestamp - timeRef.current) > 0.12) continue;
      pose.keypoints.forEach((joint, index) => {
        if (joint.x == null || joint.y == null) return;
        const distance = Math.hypot((joint.x - x) * rect.width, (joint.y - y) * rect.height);
        if (distance < 18 && (!best || distance < best.distance)) best = { player: pose.playerId, joint: index, distance };
      });
    }
    if (best.distance < 18) {
      setSelectedPlayer(best.player);
      setSelectedJoint(best.joint);
    }
  };

  const visibleAtTime = poses.filter((pose) => Math.abs(pose.timestamp - timeRef.current) <= 0.12 && visiblePlayers.includes(pose.playerId));
  const inspectedPlayer = selectedPlayer ?? visibleAtTime[0]?.playerId ?? null;
  const inspectedPose = visibleAtTime.find((pose) => pose.playerId === inspectedPlayer);
  const inspectedJoint = selectedJoint == null ? null : inspectedPose?.keypoints[selectedJoint];
  const activeRally = rallyAt(time);
  const playerIds = [...new Set(tracks.map((track) => track.playerId))].sort((a, b) => a - b);

  return (
    <section className="video-workspace">
      <div className="video-shell">
        <div className="video-stage" style={{ aspectRatio: Math.abs(video.rotation) === 90 ? 1 / aspect : aspect }}>
          {mediaUrl ? <video ref={videoRef} src={mediaUrl} playsInline preload="metadata" onClick={toggle}
            onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
            onTimeUpdate={(event) => {
              const value = event.currentTarget.currentTime;
              timeRef.current = value; setTime(value); onTime(value); updateRally(value);
            }}
            onSeeked={(event) => {
              const value = event.currentTarget.currentTime;
              timeRef.current = value; setTime(value); onTime(value); updateRally(value);
            }}
            onError={() => setMediaError("This browser cannot decode the original footage. The original is preserved; use an MP4/H.264 copy for playback.")} /> : <div className="video-placeholder">{mediaError || "Preparing local video…"}</div>}
          <canvas ref={canvasRef} onClick={clickCanvas} aria-label="Synchronised player and skeleton overlay" />
          {mediaError && <div className="media-error">{mediaError}</div>}
          {!playing && mediaUrl && !mediaError && <button className="center-play" onClick={toggle} aria-label="Play video">▶</button>}
        </div>
        <div className="transport">
          <div className="transport-buttons">
            <button className="icon-button" onClick={() => seek(time - 1 / Math.max(video.average_fps, 1))} title="Previous approximate frame">−1f</button>
            <button className="play-button" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>{playing ? "Ⅱ" : "▶"}</button>
            <button className="icon-button" onClick={() => seek(time + 1 / Math.max(video.average_fps, 1))} title="Next approximate frame">+1f</button>
            <span className="timecode">{time.toFixed(3)}s <span>/ {video.duration.toFixed(3)}s</span></span>
          </div>
          <input className="scrubber" aria-label="Video timeline" type="range" min={0} max={Math.max(video.duration - 0.001, 0.001)} step={0.001} value={time} onChange={(event) => seek(Number(event.target.value))} />
          <div className="rally-strip">
            {rallies.map((rally) => <button key={rally.id} className={`rally-segment ${activeRally?.id === rally.id ? "active" : ""} ${rally.included === false ? "excluded" : ""}`} style={{ left: `${rally.start_ts / video.duration * 100}%`, width: `${Math.max((rally.end_ts - rally.start_ts) / video.duration * 100, 0.5)}%` }} onClick={() => seek(rally.start_ts)} title={`Candidate ${rally.index + 1}: ${rally.start_ts.toFixed(2)}–${rally.end_ts.toFixed(2)}s${rally.included === false ? " (excluded from export)" : ""}`} />)}
          </div>
        </div>
      </div>
      <div className="overlay-controls">
        <label className="check-chip"><input type="checkbox" checked={showSkeleton} onChange={(event) => setShowSkeleton(event.target.checked)} /> Skeleton</label>
        <label className="check-chip"><input type="checkbox" checked={showBoxes} onChange={(event) => setShowBoxes(event.target.checked)} /> Player boxes</label>
        {(courtLines || markers?.length) ? <label className="check-chip"><input type="checkbox" checked={showCourt} onChange={(event) => setShowCourt(event.target.checked)} /> Court</label> : null}
        {shuttle?.length ? <label className="check-chip"><input type="checkbox" checked={showShuttle} onChange={(event) => setShowShuttle(event.target.checked)} /> Shuttle</label> : null}
        <span className="control-divider" />
        <span className="tiny-label">Show</span>
        {playerIds.map((id) => <label className="player-check" key={id} style={{ "--player": playerColor(id, playerIds) } as React.CSSProperties}><input type="checkbox" checked={visiblePlayers.includes(id)} onChange={(event) => onVisiblePlayers(event.target.checked ? [...visiblePlayers, id] : visiblePlayers.filter((value) => value !== id))} /><span>P{id}</span></label>)}
        {!playerIds.length && <span className="muted small">No tracked players</span>}
      </div>
      <div className="under-video-grid">
        <div className="panel current-context">
          <div className="eyebrow">CURRENT INTERVAL</div>
          {activeRally ? <>
            <h3>Candidate {activeRally.index + 1} <span className={`status-dot ${activeRally.pose_status}`} /></h3>
            <p>{activeRally.start_ts.toFixed(2)}–{activeRally.end_ts.toFixed(2)}s · pose buffer {activeRally.pose_start_ts.toFixed(2)}–{activeRally.pose_end_ts.toFixed(2)}s</p>
            <span className="warning-text">Motion-based candidate — boundary not confirmed</span>
          </> : <><h3>Outside pose interval</h3><p className="muted">Player tracking remains available. Pose runs only inside buffered candidate intervals.</p></>}
        </div>
        <div className="panel joint-inspector">
          <div className="panel-title"><div><div className="eyebrow">POSE INSPECTOR</div><h3>{inspectedJoint ? keypointNames[selectedJoint!] : "Select a joint"}</h3></div><select value={inspectedPlayer ?? ""} onChange={(event) => { setSelectedPlayer(Number(event.target.value)); setSelectedJoint(null); }}><option value="" disabled>Player</option>{playerIds.map((id) => <option key={id} value={id}>Player {id}</option>)}</select></div>
          {inspectedJoint ? <div className="joint-values"><span>x <b>{inspectedJoint.x?.toFixed(4)}</b></span><span>y <b>{inspectedJoint.y?.toFixed(4)}</b></span><span>confidence <b>{Math.round(inspectedJoint.confidence * 100)}%</b></span><span className={`state state-${inspectedJoint.state}`}>{inspectedJoint.state === 1 ? "Interpolated" : inspectedJoint.state === 2 ? "Temporally filtered" : inspectedJoint.state === 255 ? "Missing" : "Measured"}</span></div> : <p className="muted small">Click a visible joint, or choose a player to inspect. Coordinates are normalised to the decoded frame.</p>}
          {inspectedPose && <div className="joint-grid">{inspectedPose.keypoints.map((joint, index) => <button key={index} className={selectedJoint === index ? "selected" : ""} onClick={() => { setSelectedJoint(index); setSelectedPlayer(inspectedPose.playerId); }}><span>{keypointNames[index]}</span><b className={joint.state === 255 ? "missing" : ""}>{joint.state === 255 ? "—" : `${Math.round(joint.confidence * 100)}%`}</b></button>)}</div>}
        </div>
      </div>
    </section>
  );
}
