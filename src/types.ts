export type VideoMetadata = {
  id: string;
  original_name: string;
  duration: number;
  width: number;
  height: number;
  codec: string;
  pixel_format: string;
  average_fps: number;
  r_frame_rate: string;
  rotation: number;
  frame_count: number | null;
  sha256: string;
  created_at: number;
  latest_status?: string;
  latest_progress?: number;
  latest_stage?: string;
};

export type Rally = {
  id: string;
  index: number;
  start_ts: number;
  end_ts: number;
  pose_start_ts: number;
  pose_end_ts: number;
  confidence: number;
  boundary_confidence: number;
  evidence: Record<string, unknown>;
  pose_status: string;
  review_status?: "candidate" | "confirmed" | "corrected";
  original_start_ts?: number | null;
  original_end_ts?: number | null;
  included?: boolean;
};

export type ExportSegment = {
  rally_id: string;
  index: number;
  review_status: string;
  confidence: number;
  boundary_confidence: number;
  requested_start_ts: number;
  requested_end_ts: number;
  exported_start_ts: number;
  exported_end_ts: number;
  file: string | null;
};

export type ExportMode = "merged" | "individual";
export type ExportQuality = "accurate" | "fast";

export type CourtReference = { id: string; label: string; court: [number, number] };
export type CalibrationPoint = { ref: string; x: number; y: number; error_m: number };
export type CourtCalibration = {
  video_id: string;
  frame_ts: number;
  homography: number[][];
  inverse: number[][];
  points: CalibrationPoint[];
  rms_residual_m: number;
  max_residual_m: number;
  point_count: number;
  created_at: number;
  updated_at: number;
  /** Court lines (and the net line last) mapped into normalised image coordinates. */
  overlay: number[][][];
};
export type MovementStats = {
  distance_m: number;
  observed_s: number;
  unobserved_s: number;
  mean_speed_mps: number | null;
  peak_speed_mps: number;
  zone_fraction: { front: number; mid: number; rear: number; outside: number };
  mean_base_distance_m: number | null;
};
export type MovementPlayer = {
  player_id: number;
  positions: { t: number; x: number; y: number }[];
  total: MovementStats;
  rallies: { rally_id: string; index: number; start_ts: number; end_ts: number; stats: MovementStats }[];
};
export type MovementReport = {
  players: MovementPlayer[];
  sample_fps: number;
  calibration_rms_m: number;
  method: string;
};

export type ShuttleFlight = {
  start_ts: number;
  end_ts: number;
  duration_s: number;
  hits: number;
  coverage: number;
  smoothness_px: number;
  start: [number, number];
  end: [number, number];
  apex: [number, number];
  path_px: number;
  mean_speed_px_s: number;
  /** [timestamp, x, y] in normalised image coordinates. */
  points: number[][];
  shape: "high arc" | "descending" | "flat and fast" | "mixed";
};
export type ShuttleContact = {
  ts: number;
  player_id: number;
  basis: "position" | "alternation";
  position: [number, number];
  gap_s: number;
  outgoing_shape: ShuttleFlight["shape"];
};
export type ShuttleDetector = "motion" | "tracknetv3";
export type ShuttlePosition = {
  t: number;
  /** Normalised image coordinates; null when the detector found no shuttle in that frame. */
  x: number | null;
  y: number | null;
  /** Heat map peak (TrackNetV3) or detection strength (motion) for the frame. */
  confidence: number;
  visible: boolean;
};
export type ShuttleRally = {
  rally_id: string;
  index: number;
  status: "pending" | "completed" | "skipped";
  flights: ShuttleFlight[];
  contacts: ShuttleContact[];
  discarded_short: number;
  discarded_near_body: number;
  interval?: [number, number];
  method: string | null;
  detector?: ShuttleDetector | null;
  /** Per-frame detector output inside the interval (TrackNetV3 only). */
  positions?: ShuttlePosition[];
  visible_frames?: number;
  ensemble?: boolean;
};
export type ShuttleReport = { rallies: ShuttleRally[]; method: string };

export type ExportRecord = {
  id: string;
  job_id: string;
  video_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  mode: ExportMode;
  quality: ExportQuality;
  rally_ids: string[];
  intervals: ExportSegment[] | null;
  progress: number;
  message: string | null;
  error: string | null;
  output_path: string | null;
  output_size: number | null;
  output_duration: number | null;
  filename: string | null;
  sha256: string | null;
  created_at: number;
  updated_at: number;
  completed_at: number | null;
  stale: boolean;
};

export type Job = {
  id: string;
  video_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: string;
  progress: number;
  message: string;
  error: string | null;
  config_json: string;
  attempt: number;
  model_name: string | null;
  model_sha256: string | null;
  pipeline_version: string | null;
  device: string | null;
  created_at: number;
  completed_at: number | null;
};

export type Track = {
  t: number;
  playerId: number;
  box: [number, number, number, number];
  confidence: number;
};

export type Joint = {
  x: number | null;
  y: number | null;
  confidence: number;
  state: number; // 0 measured, 1 interpolated, 2 temporally filtered, 255 missing
};

export type PoseFrame = {
  timestamp: number;
  playerId: number;
  detectionConfidence: number;
  box: [number, number, number, number];
  keypoints: Joint[];
};

export type ProcessConfig = {
  lightweight_fps: number;
  pose_fps: number;
  person_confidence: number;
  keypoint_confidence: number;
  pre_rally_buffer: number;
  post_rally_buffer: number;
  max_interpolation_gap: number;
  rally_min_duration: number;
  rally_merge_gap: number;
  device: string;
  /** "motion" (default) or "tracknetv3", a learned detector whose weights are downloaded on first use. */
  shuttle_detector?: ShuttleDetector;
  /** TrackNetV3 only: average overlapping windows (about eight times slower). */
  tracknet_ensemble?: boolean;
};

export const defaultConfig: ProcessConfig = {
  lightweight_fps: 6,
  pose_fps: 12,
  person_confidence: 0.3,
  keypoint_confidence: 0.25,
  pre_rally_buffer: 1,
  post_rally_buffer: 1,
  max_interpolation_gap: 0.4,
  rally_min_duration: 1.2,
  rally_merge_gap: 1,
  device: "auto",
  shuttle_detector: "motion",
  tracknet_ensemble: false,
};

export class PairingRequiredError extends Error {
  constructor() {
    super("Pairing required");
  }
}

const engineUrl = (import.meta.env.VITE_ENGINE_URL as string | undefined || "").replace(/\/$/, "");

export class EngineClient {
  private token = sessionStorage.getItem("shuttlestance.token") || "";

  paired() {
    return Boolean(this.token);
  }

  setToken(token: string) {
    this.token = token;
    sessionStorage.setItem("shuttlestance.token", token);
  }

  clearToken() {
    this.token = "";
    sessionStorage.removeItem("shuttlestance.token");
  }

  health() {
    return this.request<{ status: string }>("/api/health");
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    if (this.token) headers.set("Authorization", `Bearer ${this.token}`);
    let response: Response;
    try {
      response = await fetch(`${engineUrl}${path}`, { ...init, headers });
    } catch {
      throw new Error("Local engine unreachable — start it with \"npm run engine\", then pair this browser.");
    }
    if (!response.ok) {
      if (response.status === 401 && engineUrl) throw new PairingRequiredError();
      let detail = `Request failed (${response.status})`;
      try {
        const body = await response.json();
        if (body.detail) detail = body.detail;
      } catch { /* retain status message */ }
      throw new Error(detail);
    }
    if (response.status === 204) return undefined as T;
    return response.json() as Promise<T>;
  }

  pair(code: string) {
    return this.request<{ token: string }>("/api/pair", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code }),
    });
  }

  videos() {
    return this.request<{ videos: VideoMetadata[] }>("/api/videos");
  }

  video(id: string) {
    return this.request<{ video: VideoMetadata; job: Job | null }>(`/api/videos/${id}`);
  }

  upload(file: File) {
    const body = new FormData();
    body.append("file", file);
    return this.request<{ video: VideoMetadata }>("/api/videos", { method: "POST", body });
  }

  start(id: string, config: ProcessConfig) {
    return this.request<{ job: Job }>(`/api/videos/${id}/jobs`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(config),
    });
  }

  job(id: string) {
    return this.request<{ job: Job; rallies: Rally[] }>(`/api/jobs/${id}`);
  }

  updateRally(jobId: string, rallyId: string, change: { start_ts?: number; end_ts?: number; confirm?: boolean; included?: boolean }) {
    return this.request<{ job: Job; rally: Rally }>(`/api/jobs/${jobId}/rallies/${rallyId}`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(change),
    });
  }

  createExport(jobId: string, body: { mode: ExportMode; quality: ExportQuality; rally_ids?: string[] }) {
    return this.request<{ export: ExportRecord }>(`/api/jobs/${jobId}/exports`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  }

  exports(jobId: string) {
    return this.request<{ exports: ExportRecord[] }>(`/api/jobs/${jobId}/exports`);
  }

  cancelExport(id: string) {
    return this.request<{ export: ExportRecord }>(`/api/exports/${id}/cancel`, { method: "POST" });
  }

  resumeExport(id: string) {
    return this.request<{ export: ExportRecord }>(`/api/exports/${id}/resume`, { method: "POST" });
  }

  deleteExport(id: string) {
    return this.request<{ deleted: string }>(`/api/exports/${id}`, { method: "DELETE" });
  }

  async exportDownloadUrl(id: string) {
    if (!engineUrl) return `/api/exports/${id}/download`;
    const { ticket } = await this.request<{ ticket: string }>(`/api/exports/${id}/ticket`, { method: "POST" });
    return `${engineUrl}/api/exports/${id}/download?ticket=${encodeURIComponent(ticket)}`;
  }

  calibration(videoId: string) {
    return this.request<{ calibration: CourtCalibration | null; reference_points: CourtReference[] }>(`/api/videos/${videoId}/calibration`);
  }

  saveCalibration(videoId: string, frameTs: number, points: { ref: string; x: number; y: number }[]) {
    return this.request<{ calibration: CourtCalibration }>(`/api/videos/${videoId}/calibration`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ frame_ts: frameTs, points }),
    });
  }

  deleteCalibration(videoId: string) {
    return this.request<{ deleted: string }>(`/api/videos/${videoId}/calibration`, { method: "DELETE" });
  }

  movement(jobId: string) {
    return this.request<{ movement: MovementReport }>(`/api/jobs/${jobId}/movement`);
  }

  shuttle(jobId: string) {
    return this.request<ShuttleReport>(`/api/jobs/${jobId}/shuttle`);
  }

  trackShuttle(jobId: string, detector?: ShuttleDetector, ensemble?: boolean) {
    const body = detector || ensemble !== undefined ? JSON.stringify({ detector, ensemble }) : undefined;
    return this.request<{ job: Job }>(`/api/jobs/${jobId}/shuttle`, { method: "POST", body, headers: body ? { "Content-Type": "application/json" } : undefined });
  }

  cancel(id: string) {
    return this.request<{ job: Job }>(`/api/jobs/${id}/cancel`, { method: "POST" });
  }

  resume(id: string) {
    return this.request<{ job: Job }>(`/api/jobs/${id}/resume`, { method: "POST" });
  }

  reprocess(id: string, config: ProcessConfig) {
    return this.request<{ job: Job }>(`/api/jobs/${id}/reprocess-pose`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(config),
    });
  }

  tracks(id: string) {
    return this.request<{ tracks: Track[] }>(`/api/jobs/${id}/tracks`);
  }

  poses(id: string, rallyId: string) {
    return this.request<{ frames: PoseFrame[]; keypoint_names: string[] }>(`/api/jobs/${id}/poses/${rallyId}`);
  }

  summary(id: string) {
    return this.request<{ tracking: { track_ids: number[]; detection_count: number } | null; pose: { rallies: { rally_index: number; frames: number; measured_fraction: number; interpolated_fraction: number; missing_fraction: number }[] } | null }>(`/api/jobs/${id}/summary`);
  }

  async mediaUrl(id: string) {
    if (!engineUrl) return `/api/videos/${id}/media`;
    const { ticket } = await this.request<{ ticket: string }>(`/api/videos/${id}/media-ticket`, { method: "POST" });
    return `${engineUrl}/api/videos/${id}/media?ticket=${encodeURIComponent(ticket)}`;
  }
}

export const api = new EngineClient();
export const keypointNames = [
  "nose", "left eye", "right eye", "left ear", "right ear", "left shoulder", "right shoulder",
  "left elbow", "right elbow", "left wrist", "right wrist", "left hip", "right hip",
  "left knee", "right knee", "left ankle", "right ankle",
];
export const skeletonEdges = [
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12],
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];
