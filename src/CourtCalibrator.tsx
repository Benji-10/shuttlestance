import type { CourtCalibration, CourtReference } from "./types";

export type CalibrationPick = { x: number; y: number };

type Props = {
  calibration: CourtCalibration | null;
  references: CourtReference[];
  points: Record<string, CalibrationPick>;
  activeRef: string | null;
  editing: boolean;
  frameTs: number;
  videoDuration: number;
  busy: boolean;
  onStartEditing: () => void;
  onCancel: () => void;
  onSave: () => void;
  onRemove: () => void;
  onSetActive: (ref: string) => void;
  onClearPoint: (ref: string) => void;
  onFrameTs: (value: number) => void;
  onShowFrame: () => void;
};

export function fitLabel(rms: number) {
  if (rms < 0.03) return { text: "Good fit", tone: "good" };
  if (rms < 0.1) return { text: "Check the overlay", tone: "warn" };
  return { text: "Poor fit — re-mark the points", tone: "bad" };
}

export const SHORT_LABELS: Record<string, string> = {
  back_left_a: "Back L (A)", back_right_a: "Back R (A)", back_left_b: "Back L (B)", back_right_b: "Back R (B)",
  short_left_a: "Short L (A)", short_centre_a: "Short C (A)", short_right_a: "Short R (A)",
  short_left_b: "Short L (B)", short_centre_b: "Short C (B)", short_right_b: "Short R (B)",
  long_left_a: "Long L (A)", long_centre_a: "Long C (A)", long_right_a: "Long R (A)",
  long_left_b: "Long L (B)", long_centre_b: "Long C (B)", long_right_b: "Long R (B)",
};

export default function CourtCalibrator({ calibration, references, points, activeRef, editing, frameTs, videoDuration, busy,
  onStartEditing, onCancel, onSave, onRemove, onSetActive, onClearPoint, onFrameTs, onShowFrame }: Props) {
  const marked = Object.keys(points).length;
  if (!editing) {
    const fit = calibration ? fitLabel(calibration.rms_residual_m) : null;
    return <section className="panel calibration-panel">
      <div className="panel-title"><div><div className="eyebrow">COURT CALIBRATION</div><h3>{calibration ? `${(calibration.rms_residual_m * 100).toFixed(1)} cm fit error` : "Not calibrated"}</h3></div>{fit && <span className={`subtle-badge fit-${fit.tone}`}>{fit.text}</span>}</div>
      {calibration ? <>
        <p className="small muted">{calibration.point_count} reference points on the frame at {calibration.frame_ts.toFixed(2)} s. Largest single-point error {(calibration.max_residual_m * 100).toFixed(1)} cm. The projected court lines are drawn over the video.</p>
        <ul className="calibration-points">{calibration.points.map((point) => <li key={point.ref}><span>{SHORT_LABELS[point.ref] || point.ref}</span><b className={point.error_m > 0.1 ? "poor" : ""}>{(point.error_m * 100).toFixed(1)} cm</b></li>)}</ul>
        <div className="settings-actions"><button className="button secondary" onClick={onRemove} disabled={busy}>Remove</button><button className="button primary" onClick={onStartEditing} disabled={busy}>Adjust points</button></div>
      </> : <>
        <p className="small muted">Mark court line intersections on a frame to map pixels to metres. Movement statistics need this step; nothing is uploaded.</p>
        <div className="settings-actions"><button className="button primary" onClick={onStartEditing} disabled={busy}>Calibrate court</button></div>
      </>}
    </section>;
  }
  const groups = [
    { title: "Side A", refs: references.filter((reference) => reference.id.endsWith("_a")) },
    { title: "Side B", refs: references.filter((reference) => reference.id.endsWith("_b")) },
  ];
  return <section className="panel calibration-panel editing">
    <div className="panel-title"><div><div className="eyebrow">COURT CALIBRATION</div><h3>{marked} of {references.length} marked</h3></div><span className="subtle-badge">{marked < 4 ? `${4 - marked} more needed` : "Ready to fit"}</span></div>
    <p className="small muted">Pick a line intersection below, then click where it appears in the video. Side A is the half nearer the camera and side B the far half. The four back-line corners are the minimum; adding service-line points shows how well the fit matches the court.</p>
    <div className="frame-picker">
      <label>Frame (seconds)<input aria-label="Calibration frame seconds" type="number" min={0} max={videoDuration} step={0.033} value={frameTs} onChange={(event) => onFrameTs(Number(event.target.value))} /></label>
      <button className="button secondary" onClick={onShowFrame}>Show frame</button>
    </div>
    {groups.map((group) => <div key={group.title} className="reference-group">
      <div className="tiny-label">{group.title}</div>
      {group.refs.map((reference) => {
        const pick = points[reference.id];
        const active = activeRef === reference.id;
        return <div key={reference.id} className={`reference-row ${active ? "active" : ""} ${pick ? "marked" : ""}`}>
          <button className="reference-select" onClick={() => onSetActive(reference.id)} title={reference.label}>
            <span className="reference-dot" />
            <span>{SHORT_LABELS[reference.id] || reference.label}</span>
            <small>{pick ? `${pick.x.toFixed(3)}, ${pick.y.toFixed(3)}` : active ? "click on video" : "not marked"}</small>
          </button>
          {pick && <button className="text-button" onClick={() => onClearPoint(reference.id)} aria-label={`Clear ${SHORT_LABELS[reference.id]}`}>×</button>}
        </div>;
      })}
    </div>)}
    <div className="settings-actions">
      <button className="button secondary" onClick={onCancel} disabled={busy}>Cancel</button>
      <button className="button primary" onClick={onSave} disabled={busy || marked < 4}>{busy ? "Fitting…" : "Fit court"}</button>
    </div>
  </section>;
}
