import { useState } from "react";
import type { CourtCalibration, MovementPlayer, MovementReport, MovementStats, Rally } from "./types";

const palette = ["#c9f75a", "#54c8ff", "#ff9e64", "#ff78c6", "#b5a2ff"];
const COURT_LENGTH = 13.4;
const COURT_WIDTH = 6.1;
const HALF = COURT_LENGTH / 2;
const SHORT_SERVICE = HALF - 1.98; // measured from the back line

function playerColor(id: number) {
  return palette[(id - 1) % palette.length];
}

function StatsTable({ stats }: { stats: MovementStats }) {
  const zones: { key: keyof MovementStats["zone_fraction"]; label: string; color: string }[] = [
    { key: "front", label: "Front", color: "#c9f75a" },
    { key: "mid", label: "Mid", color: "#54c8ff" },
    { key: "rear", label: "Rear", color: "#ff9e64" },
    { key: "outside", label: "Off court", color: "#6f7c79" },
  ];
  return <div className="movement-stats">
    <div className="movement-figures">
      <div><b>{stats.distance_m.toFixed(1)} m</b><span>distance</span></div>
      <div><b>{stats.mean_speed_mps == null ? "—" : `${stats.mean_speed_mps.toFixed(2)} m/s`}</b><span>mean speed</span></div>
      <div><b>{stats.peak_speed_mps.toFixed(2)} m/s</b><span>peak speed</span></div>
      <div><b>{stats.mean_base_distance_m == null ? "—" : `${stats.mean_base_distance_m.toFixed(1)} m`}</b><span>mean distance from base</span></div>
    </div>
    <div className="zone-bar" aria-label="Time by court area">{zones.map((zone) => <i key={zone.key} style={{ width: `${stats.zone_fraction[zone.key] * 100}%`, background: zone.color }} />)}</div>
    <div className="zone-legend">{zones.map((zone) => <span key={zone.key}><i style={{ background: zone.color }} />{zone.label} {Math.round(stats.zone_fraction[zone.key] * 100)}%</span>)}</div>
    <p className="small muted">Observed {stats.observed_s.toFixed(1)} s{stats.unobserved_s > 0.05 ? <> · unobserved (tracking gaps) {stats.unobserved_s.toFixed(1)} s</> : null}.{stats.mean_speed_mps == null ? " No continuous tracking in this span." : ""}</p>
  </div>;
}

export default function MovementPanel({ report, rallies, calibration }: { report: MovementReport; rallies: Rally[]; calibration: CourtCalibration | null }) {
  const [scope, setScope] = useState(-1);
  const players = report.players;
  const inScope = (position: { t: number }) => scope < 0 || (position.t >= rallies[scope].start_ts && position.t <= rallies[scope].end_ts);
  return <section className="panel movement-panel">
    <div className="panel-title">
      <div><div className="eyebrow">MOVEMENT</div><h3>{scope < 0 ? "Whole tracked span" : `Rally ${rallies[scope].index + 1}`}</h3></div>
      <select aria-label="Movement span" className="movement-scope" value={scope} onChange={(event) => setScope(Number(event.target.value))}>
        <option value={-1}>Whole tracked span</option>
        {rallies.map((rally, index) => <option key={rally.id} value={index}>Rally {rally.index + 1} ({rally.start_ts.toFixed(1)}–{rally.end_ts.toFixed(1)} s)</option>)}
      </select>
    </div>
    <div className="movement-layout">
      <svg className="court-map" viewBox={`-0.45 -0.45 ${COURT_WIDTH + 0.9} ${COURT_LENGTH + 0.9}`} aria-label="Top-down court with player paths">
        <rect x={0} y={0} width={COURT_WIDTH} height={COURT_LENGTH} fill="#183c32" stroke="#cfe3d6" strokeWidth={0.05} />
        {[0.46, COURT_WIDTH - 0.46].map((x) => <line key={x} x1={x} y1={0} x2={x} y2={COURT_LENGTH} stroke="#cfe3d6" strokeWidth={0.03} opacity={0.8} />)}
        {[SHORT_SERVICE, COURT_LENGTH - SHORT_SERVICE, 0.76, COURT_LENGTH - 0.76].map((y) => <line key={y} x1={0} y1={y} x2={COURT_WIDTH} y2={y} stroke="#cfe3d6" strokeWidth={0.03} opacity={0.8} />)}
        <line x1={COURT_WIDTH / 2} y1={0} x2={COURT_WIDTH / 2} y2={SHORT_SERVICE} stroke="#cfe3d6" strokeWidth={0.03} opacity={0.8} />
        <line x1={COURT_WIDTH / 2} y1={COURT_LENGTH - SHORT_SERVICE} x2={COURT_WIDTH / 2} y2={COURT_LENGTH} stroke="#cfe3d6" strokeWidth={0.03} opacity={0.8} />
        <line x1={-0.2} y1={HALF} x2={COURT_WIDTH + 0.2} y2={HALF} stroke="#edf3ed" strokeWidth={0.04} strokeDasharray="0.18 0.14" />
        <text x={COURT_WIDTH / 2} y={-0.12} fontSize={0.32} fill="#8c9c98" textAnchor="middle">Side A</text>
        <text x={COURT_WIDTH / 2} y={COURT_LENGTH + 0.36} fontSize={0.32} fill="#8c9c98" textAnchor="middle">Side B</text>
        {players.map((player) => {
          const shown = player.positions.filter(inScope);
          const path = shown.map((position) => `${position.x},${position.y}`).join(" ");
          const last = shown[shown.length - 1];
          const color = playerColor(player.player_id);
          return <g key={player.player_id}>
            {path && <polyline points={path} fill="none" stroke={color} strokeWidth={0.06} strokeOpacity={0.9} strokeLinejoin="round" strokeLinecap="round" />}
            {last && <circle cx={last.x} cy={last.y} r={0.14} fill={color} stroke="#0b1213" strokeWidth={0.03} />}
          </g>;
        })}
      </svg>
      <div className="movement-cards">
        {players.map((player: MovementPlayer) => {
          const stats = scope < 0 ? player.total : player.rallies.find((rally) => rally.index === rallies[scope].index)?.stats || player.total;
          return <div key={player.player_id} className="movement-card" style={{ borderColor: playerColor(player.player_id) }}>
            <div className="movement-card-title"><span className="player-dot" style={{ background: playerColor(player.player_id) }} />Player {player.player_id}</div>
            <StatsTable stats={stats} />
          </div>;
        })}
      </div>
    </div>
    <p className="small muted movement-note">Court fit error {(report.calibration_rms_m * 100).toFixed(1)} cm RMS{calibration ? ` over ${calibration.point_count} points` : ""}. {report.method} Footwork (steps, landings) is not measured; positions are the player's tracked ground point.</p>
  </section>;
}
