// Attack tags per point (entered in #/local/<id>) and the per-player summary built from them.
// Spec (user, phase 1): 6 zones on the opponent's half, mirrored to the attacker's side;
// outs and net balls counted separately; a dug attack counts where the defender touched it,
// still for the attacker; free balls credited to the player who sent them; shark attacks
// counted separately with their own landing map; serves not counted.
import type { LocalPoint } from "./local";

export const ZONES = ["קטן אחורה", "קטן אמצע", "קרוס", "חזק קו", "חזק אמצע", "חזק קרוס"] as const;

export type Outcome =
  | { kind: "zone"; zone: number } // 1-6
  | { kind: "out" }
  | { kind: "net" }
  | { kind: "free" }
  | { kind: "shark"; zone: number };

export interface Attack {
  player: number; // index into Tags.players
  outcome: Outcome;
  defended: boolean;
}

export interface PointTags {
  attacks: Attack[];
  netFoul?: number | null; // player who touched the net (referee's call)
}

export interface Player {
  name: string;
  team: 0 | 1;
}

export interface Tags {
  players: Player[];
  points: Record<string, PointTags>;
}

/** Automatic tagging (`footvision broadcast attacks`): same shape, plus when and how sure. */
export interface AutoAttack extends Attack {
  t: number; // seconds into the video (the touch, else the net crossing)
  unsure: string[]; // reasons, in Hebrew; empty = confident
}

export interface AutoTags {
  players: Player[];
  points: Record<string, { attacks: AutoAttack[] }>;
  note_he?: string;
}

/** Auto tags as plain tags (for the summary or to copy into the user's own tagging). */
export function plainTags(auto: AutoTags, players: Player[]): Tags {
  const points: Record<string, PointTags> = {};
  for (const [k, v] of Object.entries(auto.points)) {
    points[k] = { attacks: v.attacks.map(({ player, outcome, defended }) => ({ player, outcome, defended })) };
  }
  return { players, points };
}

/** Two players per team from "A e B" style names; the user can rename them. */
export function defaultPlayers(teams: [string, string]): Player[] {
  return teams.flatMap((t, team) => {
    const parts = t.split(/\s+(?:e|and|ו|&)\s+/i).map((s) => s.trim()).filter(Boolean);
    const [a, b] = parts.length === 2 ? parts : [`${t} 1`, `${t} 2`];
    return [
      { name: a, team: team as 0 | 1 },
      { name: b, team: team as 0 | 1 },
    ];
  });
}

export interface PlayerStats {
  zones: { count: number; points: number }[]; // 6
  out: number;
  net: number;
  attacks: number; // zones + out + net (shark and free balls are separate)
  points: number; // attacks that ended the rally won by the attacker's team
  free: number;
  shark: number[]; // 6 landing zones
  sharkPoints: number;
  defended: number;
  netFouls: number;
}

function empty(): PlayerStats {
  return {
    zones: Array.from({ length: 6 }, () => ({ count: 0, points: 0 })),
    out: 0, net: 0, attacks: 0, points: 0, free: 0,
    shark: [0, 0, 0, 0, 0, 0], sharkPoints: 0, defended: 0, netFouls: 0,
  };
}

/**
 * "Ended in a point": the attack is the point's last tagged action and the attacker's team
 * won the point on the scoreboard.
 */
export function summarise(points: LocalPoint[], tags: Tags): PlayerStats[] {
  const stats = tags.players.map(empty);
  for (const p of points) {
    const t = tags.points[`${p.set_no}-${p.number}`];
    if (!t) continue;
    if (t.netFoul !== undefined && t.netFoul !== null && stats[t.netFoul]) stats[t.netFoul].netFouls += 1;
    t.attacks.forEach((a, i) => {
      const s = stats[a.player];
      if (!s) return;
      const last = i === t.attacks.length - 1;
      const won = last && p.winner !== null && p.winner === tags.players[a.player].team;
      if (a.defended) s.defended += 1;
      switch (a.outcome.kind) {
        case "zone":
          s.zones[a.outcome.zone - 1].count += 1;
          s.attacks += 1;
          if (won) {
            s.zones[a.outcome.zone - 1].points += 1;
            s.points += 1;
          }
          break;
        case "out":
          s.out += 1;
          s.attacks += 1;
          break;
        case "net":
          s.net += 1;
          s.attacks += 1;
          break;
        case "free":
          s.free += 1;
          break;
        case "shark":
          s.shark[a.outcome.zone - 1] += 1;
          if (won) s.sharkPoints += 1;
          break;
      }
    });
  }
  return stats;
}

export const pct = (n: number, d: number) => (d ? `${Math.round((100 * n) / d)}%` : "—");

export function outcomeLabel(o: Outcome): string {
  switch (o.kind) {
    case "zone":
      return `${o.zone} · ${ZONES[o.zone - 1]}`;
    case "shark":
      return `Shark → ${o.zone} · ${ZONES[o.zone - 1]}`;
    case "out":
      return "אאוט";
    case "net":
      return "רשת";
    case "free":
      return "Free ball";
  }
}

export const taggedCount = (tags: Tags) =>
  Object.values(tags.points).filter((t) => t.attacks.length > 0 || t.netFoul != null).length;
