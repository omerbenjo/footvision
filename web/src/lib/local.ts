// Local analysis results (served by web/localData.ts in `npm run dev`), and pure helpers.
import type { AutoTags, Tags } from "./tags";

export interface LocalPoint {
  set_no: number;
  number: number;
  before: [number, number];
  after: [number, number];
  winner: 0 | 1 | null;
  score_change_s: number;
  rally_start_s: number | null;
  rally_end_s: number | null;
  note: string;
  note_he?: string;
}

export interface LocalAnalysis {
  broadcast: string;
  video?: string;
  teams?: string[];
  digit_reader?: string;
  points: LocalPoint[];
  flagged: number;
}

export interface LocalItem {
  id: string;
  broadcast: string;
  teams: string[];
  points: number;
}

export type Mark = { status?: "ok" | "wrong"; note?: string };
export type Review = Record<string, Mark>;

const BASE = "/local-data";

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}/${path}`);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return (await r.json()) as T;
}

export const local = {
  list: () => get<LocalItem[]>("index.json"),
  analysis: (id: string) => get<LocalAnalysis>(`${id}/points.json`),
  review: (id: string) => get<Review>(`${id}/review`),
  saveReview: async (id: string, review: Review) => {
    const r = await fetch(`${BASE}/${id}/review`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(review),
    });
    if (!r.ok) throw new Error(`${r.status}`);
  },
  videoUrl: (id: string) => `${BASE}/${id}/video`,
  tags: (id: string) => get<Partial<Tags>>(`${id}/tags`),
  autoTags: (id: string) => get<Partial<AutoTags>>(`${id}/tags_auto`),
  saveTags: async (id: string, tags: Tags) => {
    const r = await fetch(`${BASE}/${id}/tags`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(tags),
    });
    if (!r.ok) throw new Error(`${r.status}`);
  },
};

export const pointKey = (p: LocalPoint) => `${p.set_no}-${p.number}`;

/** Team names; the CLI's defaults ("top row" / "bottom row") read as Hebrew labels. */
export function teamNames(a: LocalAnalysis): [string, string] {
  const t = a.teams ?? [];
  const named = t.length === 2 && t[0] !== "top row";
  return named ? [t[0], t[1]] : ["קבוצה בשורה העליונה", "קבוצה בשורה התחתונה"];
}

export function fmtTime(s: number | null): string {
  if (s === null || !Number.isFinite(s)) return "—";
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, "0")}`;
}

export interface SetSummary {
  set_no: number;
  final: [number, number];
  points: LocalPoint[];
  /** Points the scoreboard implies but no point row covers (start missed, jumps). */
  missing: number;
}

export function sets(points: LocalPoint[]): SetSummary[] {
  const by = new Map<number, LocalPoint[]>();
  for (const p of points) by.set(p.set_no, [...(by.get(p.set_no) ?? []), p]);
  return [...by.entries()]
    .sort(([a], [b]) => a - b)
    .map(([set_no, ps]) => {
      const final = ps[ps.length - 1].after;
      let missing = ps[0].before[0] + ps[0].before[1];
      for (const p of ps) {
        missing += Math.max(0, p.after[0] + p.after[1] - (p.before[0] + p.before[1]) - 1);
      }
      return { set_no, final, points: ps, missing };
    });
}

/** Where to play a point: its rally window, or the 25 s before the score changed. */
export function playWindow(p: LocalPoint): [number, number] {
  const end = (p.rally_end_s ?? p.score_change_s) + 2;
  const start = p.rally_start_s ?? Math.max(0, p.score_change_s - 25);
  return [Math.max(0, start - 1), end];
}
