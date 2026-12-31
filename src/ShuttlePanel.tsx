import { useState } from "react";
import type { Rally, ShuttleDetector, ShuttleRally, ShuttleReport } from "./types";

const shapeLabels: Record<string, string> = {
  "high arc": "High arc", "descending": "Descending", "flat and fast": "Flat and fast", "mixed": "Mixed",
};

type Props = {
  report: ShuttleReport | null;
  rallies: Rally[];
  activeIndex: number;
  jobActive: boolean;
  onSeek: (time: number) => void;
  onTrack: (detector: ShuttleDetector, ensemble: boolean) => void;
};

const detectorLabels: Record<ShuttleDetector, string> = {
  motion: "Motion detector",
  tracknetv3: "TrackNetV3 (learned)",
};

export default function ShuttlePanel({ report, rallies, activeIndex, jobActive, onSeek, onTrack }: Props) {
  // The choice starts from the detector that produced the interval's report, if there is one.
  const [choice, setChoice] = useState<{ detector: ShuttleDetector; ensemble: boolean } | null>(null);
  const rally = report?.rallies.find((item) => item.index === activeIndex) || null;
  const interval = rally?.interval || (rallies[activeIndex] ? [rallies[activeIndex].pose_start_ts, rallies[activeIndex].pose_end_ts] : null);
  const tracked = (rally?.flights || []).reduce((sum, flight) => sum + flight.duration_s, 0);
  const span = interval ? Math.max(interval[1] - interval[0], 0) : 0;
  const coverage = span > 0 ? Math.min(100, Math.round(tracked / span * 100)) : 0;
  const usedDetector: ShuttleDetector = rally?.detector || "motion";
  const detector = choice?.detector ?? usedDetector;
  const ensemble = choice?.ensemble ?? Boolean(rally?.ensemble);
  const positions = rally?.positions || [];
  const visibleShare = positions.length ? Math.round(positions.filter((position) => position.visible).length / positions.length * 100) : null;
  return <section className="panel shuttle-panel">
    <div className="panel-title">
      <div><div className="eyebrow">SHUTTLE &amp; SHOTS</div><h3>{rally?.flights.length ? `${rally.flights.length} flight${rally.flights.length === 1 ? "" : "s"} · ${rally.contacts.length} contact${rally.contacts.length === 1 ? "" : "s"}` : "No flights tracked"}</h3></div>
      {rally && <span className={`run-state ${rally.status}`}>{rally.status}</span>}
    </div>
    <div className="shuttle-detector">
      <label><span>Shuttle detector</span>
        <select value={detector} onChange={(event) => setChoice({ detector: event.target.value as ShuttleDetector, ensemble })}>
          <option value="motion">Motion (default: bright moving object outside player boxes)</option>
          <option value="tracknetv3">TrackNetV3 (learned; slower; finds blurred fast shots; downloads 136 MB of weights on first use)</option>
        </select>
      </label>
      {detector === "tracknetv3" && <label className="check-chip"><input type="checkbox" checked={ensemble} onChange={(event) => setChoice({ detector, ensemble: event.target.checked })} /> Sliding-window ensemble (about eight times slower)</label>}
      <button className="button primary" onClick={() => onTrack(detector, ensemble)} disabled={jobActive}>{jobActive ? "Working…" : "Track shuttle"}</button>
    </div>
    {(!rally || rally.status !== "completed") && <>
      <p className="small muted">{rally?.status === "skipped" ? "Shuttle tracking was switched off for this run." : "The shuttle has not been tracked for this interval yet."} {detector === "tracknetv3" ? "TrackNetV3 is a network trained on badminton footage; it reads eight frames at a time and works best with a fixed camera." : "The motion detector runs at the full frame rate and only looks at bright moving objects outside the player boxes."}</p>
    </>}
    {rally?.status === "completed" && <>
      <p className="small muted">Tracked with {detectorLabels[usedDetector]}{usedDetector === "tracknetv3" && rally.ensemble ? " (sliding-window ensemble)" : ""}. Flights were tracked for {tracked.toFixed(1)} s of this {span.toFixed(1)} s interval ({coverage}%){visibleShare !== null ? `; the detector found the shuttle in ${visibleShare}% of the interval's frames` : ""}. {usedDetector === "motion" ? "Fast shots can cross the court between two frames and leave nothing to track, so untracked spans are not evidence that no shot was played." : "Gaps and extra contacts can still occur when the shuttle is hidden or when a racket is mistaken for it, so review contacts before relying on them."}</p>
      {rally.contacts.length > 0 && <ul className="shot-list">
        {rally.contacts.map((contact, index) => <li key={`${contact.ts}-${index}`}>
          <button className="shot-row" onClick={() => onSeek(contact.ts)} title="Show this moment">
            <b>{contact.ts.toFixed(2)}s</b>
            <span>Player {contact.player_id}</span>
            <small>{contact.basis === "position" ? "near the player" : "by alternation"} · next flight {shapeLabels[contact.outgoing_shape].toLowerCase()}</small>
          </button>
        </li>)}
      </ul>}
      <ul className="flight-list">
        {rally.flights.map((flight) => <li key={flight.start_ts}>
          <button className="shot-row" onClick={() => onSeek(flight.start_ts)} title="Show this flight">
            <b>{flight.start_ts.toFixed(2)}–{flight.end_ts.toFixed(2)}s</b>
            <span>{shapeLabels[flight.shape]}</span>
            <small>{flight.duration_s.toFixed(2)} s · {flight.hits} frames · {Math.round(flight.coverage * 100)}% of frames</small>
          </button>
        </li>)}
      </ul>
      <details className="export-intervals"><summary>How this is measured</summary><p className="small muted">{rally.method || report?.method}</p></details>
    </>}
  </section>;
}
