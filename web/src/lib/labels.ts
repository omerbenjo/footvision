// Hebrew labels for enums coming from the API.

export const BODY_PARTS: Record<string, string> = {
  foot: "רגל",
  thigh: "ירך",
  chest: "חזה",
  shoulder: "כתף",
  head: "ראש",
};

export const TOUCH_TYPES: Record<string, string> = {
  serve: "הגשה",
  reception: "קבלה",
  set: "הנחה",
  attack: "התקפה",
  defense: "הגנה",
};

export const END_REASONS: Record<string, string> = {
  ball_in: "כדור בפנים",
  ball_out: "כדור בחוץ",
  net: "רשת",
  lost: "לא ידוע",
  too_many_touches: "יותר מדי נגיעות",
  double_touch: "נגיעה כפולה",
};

export const STATUS: Record<string, string> = {
  created: "ממתין להעלאה",
  uploaded: "הועלה, ממתין לכיול",
  queued_preview: "בתור למעקב שחקנים",
  previewing: "מזהה שחקנים",
  awaiting_players: "ממתין לשיוך שחקנים",
  ready: "מוכן לעיבוד",
  queued: "בתור לעיבוד",
  processing: "בעיבוד",
  refreshing: "מעדכן סטטיסטיקות",
  done: "הסתיים",
  failed: "נכשל",
};

export const STAGES: Record<string, string> = {
  probe: "בדיקת סרטון",
  court: "כיול מגרש",
  motion: "תזוזת מצלמה",
  ball: "מעקב כדור",
  players: "מעקב שחקנים",
  bounces: "נחיתות",
  rally: "נקודות",
  candidates: "מועמדי נגיעה",
  pose: "תנוחת גוף",
  touches: "נגיעות",
  stats: "סטטיסטיקות",
  insights: "תובנות ודוח",
};

/** Seconds -> m:ss. */
export function clock(frame: number, fps: number | null): string {
  if (!fps) return `#${frame}`;
  const s = Math.floor(frame / fps);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
