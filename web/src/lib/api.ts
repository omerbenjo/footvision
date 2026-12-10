// Typed client for the FootVision API (footvision/api/routes.py).

export const API_BASE = import.meta.env.VITE_API_BASE ?? "/api";
const TOKEN_KEY = "footvision.token";

export const token = {
  get: (): string | null => localStorage.getItem(TOKEN_KEY),
  set: (t: string) => localStorage.setItem(TOKEN_KEY, t),
  clear: () => localStorage.removeItem(TOKEN_KEY),
};

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function errorMessage(r: Response): Promise<string> {
  try {
    const body = await r.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d: { msg: string }) => d.msg).join("; ");
    return JSON.stringify(body);
  } catch {
    return r.statusText;
  }
}

export async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = {};
  const t = token.get();
  if (t) headers.Authorization = `Bearer ${t}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const r = await fetch(API_BASE + path, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) throw new ApiError(r.status, await errorMessage(r));
  if (r.status === 204) return undefined as T;
  return (await r.json()) as T;
}

export async function requestBlob(path: string): Promise<Blob> {
  const t = token.get();
  const r = await fetch(API_BASE + path, { headers: t ? { Authorization: `Bearer ${t}` } : {} });
  if (!r.ok) throw new ApiError(r.status, await errorMessage(r));
  return r.blob();
}

// ---------------------------------------------------------------- types
export type Slot = "A1" | "A2" | "B1" | "B2";
export const SLOTS: Slot[] = ["A1", "A2", "B1", "B2"];
export type Point = [number, number];

export interface PlayerConsent {
  slot: Slot;
  name: string;
  consent: boolean;
  adult: boolean;
  guardian_name?: string;
  guardian_consent?: boolean;
  training_consent: boolean;
}

export interface UploadPart {
  part_number: number;
  url: string;
}

export interface CreatedMatch {
  match_id: string;
  upload: { upload_id: string; part_size: number; parts: UploadPart[] };
}

export interface MatchSummary {
  id: string;
  recorded_at: string | null;
  location: string | null;
  status: string;
}

export interface NetCheck {
  ok: boolean;
  max_error_m: number;
  threshold_m: number;
  method: string;
}

export interface CalibrationResult {
  net_check: NetCheck;
  saved: boolean;
  overlay_png_base64?: string | null;
  job_id?: string;
}

export interface PlayersPreview {
  slots: Record<string, { team: string; track_ids: number[]; frames: number; image_url: string | null }>;
  names: Record<string, string>;
  low_reliability: boolean;
  reasons: string[];
  needs_recalibration_from: number | null;
}

export interface StageProgress {
  state: "running" | "cached" | "done" | "failed";
  elapsed_s: number;
}

export interface MatchStatus {
  status: string;
  progress: Record<string, StageProgress>;
  error: string | null;
  degraded: string | null;
  low_reliability: boolean;
  pipeline_version: string | null;
  video_deleted: boolean;
  needs_recalibration_from: number | null;
}

export interface TouchItem {
  id: string;
  frame: number;
  player: Slot;
  body_part: string;
  type: string;
  court_xy: Point | null;
  confidence: number | null;
  corrected: boolean;
  body_part_low_confidence: boolean;
}

export interface RallyItem {
  id: string;
  index: number;
  start_frame: number;
  end_frame: number;
  serving_team: string | null;
  winner_team: string | null;
  end_reason: string | null;
  landing_xy: Point | null;
  uncertain: boolean;
  fault: string | null;
  touches: TouchItem[];
}

export interface Events {
  fps: number | null;
  rallies: RallyItem[];
}

export interface ReportInsight {
  id: string;
  title: string;
  text: string;
  rule_id: string;
  subject: string;
  clips: { rally_id: number; path: string; url?: string }[];
}

export interface ReportPlayer {
  name: string;
  distance_in_play_m: number;
  touches: number;
  touches_by_body_part: Record<string, number>;
  serve_win_pct: number | null;
  reception_win_pct: number | null;
  shark_attacks: number;
  serve_landing: Point[];
  attack_landing: Point[];
  heatmap: Heatmap;
}

export interface Heatmap {
  cell_m: number;
  origin: Point; // court metres of cell [0][0]'s corner
  shape: [number, number]; // cells across (x), along (y)
  seconds: number[][]; // [x][y]
}

export interface HistoryRow {
  match_id: string;
  recorded_at: string;
  location: string | null;
  distance_in_play_m: number | null;
  touches: number | null;
  serve_win_pct: number | null;
  reception_win_pct: number | null;
}

export interface Report {
  names: Record<string, string>;
  court_size_m: number | null;
  low_reliability: boolean;
  summary: {
    points: Record<string, number>;
    rallies: number;
    decided_rallies: number;
    excluded_uncertain: number;
  };
  insights: ReportInsight[];
  players: Record<string, ReportPlayer>;
  history: Record<string, { player_id: string; matches: HistoryRow[] }>;
  html_url: string;
  degraded: string | null;
}

// ---------------------------------------------------------------- endpoints
export const api = {
  me: () => request<{ id: string; email: string; role: string }>("GET", "/me"),
  matches: () => request<MatchSummary[]>("GET", "/matches"),
  createMatch: (body: {
    filename: string;
    size_bytes: number;
    recorded_at?: string;
    location?: string;
    players: PlayerConsent[];
  }) => request<CreatedMatch>("POST", "/matches", body),
  completeUpload: (id: string, parts: { part_number: number; etag: string }[]) =>
    request<{ status: string }>("POST", `/matches/${id}/upload/complete`, { parts }),
  frame: (id: string, index = 0) => requestBlob(`/matches/${id}/frame?index=${index}`),
  calibrate: (
    id: string,
    body: {
      corners_px: Point[];
      net_top_px: Point[];
      size_m: number;
      image_size: [number, number];
      frame_index: number;
      confirm: boolean;
    },
  ) => request<CalibrationResult>("POST", `/matches/${id}/calibration`, body),
  playersPreview: (id: string) => request<PlayersPreview>("GET", `/matches/${id}/players/preview`),
  assignPlayers: (id: string, slots: Record<string, { name: string; slot: Slot }>) =>
    request<{ status: string }>("PUT", `/matches/${id}/players`, { slots }),
  process: (id: string) => request<{ status: string }>("POST", `/matches/${id}/process`),
  status: (id: string) => request<MatchStatus>("GET", `/matches/${id}/status`),
  events: (id: string) => request<Events>("GET", `/matches/${id}/events`),
  correctTouch: (touchId: string, patch: { player?: Slot; body_part?: string; type?: string }) =>
    request<{ touch: TouchItem }>("PATCH", `/touches/${touchId}`, patch),
  report: (id: string) => request<Report>("GET", `/matches/${id}/report`),
  deleteMatch: (id: string) => request<void>("DELETE", `/matches/${id}`),
};
