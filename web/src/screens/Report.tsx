// Report (spec user flow step 6): summary, 3-5 insights with clips, court map with landing
// points, per-player stats and comparison with the player's previous matches.

import { useState } from "react";
import { api, type Point, type Slot, SLOTS } from "../lib/api";
import { BODY_PARTS } from "../lib/labels";
import { go } from "../lib/route";
import { useAsync } from "../lib/useAsync";
import { Court } from "./Court";

const pct = (v: number | null | undefined) => (v == null ? "-" : `${v}%`);

export function Report({ id }: { id: string }) {
  const { data, error } = useAsync(() => api.report(id), [id]);
  const [heat, setHeat] = useState<Slot | "">("");
  if (error) return <div className="card"><p className="error">{error}</p></div>;
  if (!data) return <div className="card"><p className="muted">טוען...</p></div>;
  const n = (s: string) => data.names[s] ?? s;
  const points = SLOTS.flatMap((s) => [
    ...(data.players[s]?.serve_landing ?? []).map((p: Point) => ({ slot: s, kind: "serve" as const, p })),
    ...(data.players[s]?.attack_landing ?? []).map((p: Point) => ({ slot: s, kind: "attack" as const, p })),
  ]);
  const size = data.court_size_m ?? 8.5;
  return (
    <div className="report">
      <div className="card">
        <div className="row between">
          <h2>{n("A1")} & {n("A2")} {data.summary.points.A} : {data.summary.points.B} {n("B1")} & {n("B2")}</h2>
          <div className="row">
            <button onClick={() => go(`/m/${id}/review`)}>ביקורת אירועים</button>
            <a className="button" href={data.html_url} target="_blank" rel="noreferrer">דוח מלא</a>
          </div>
        </div>
        <p className="muted">
          {data.summary.rallies} נקודות; {data.summary.excluded_uncertain} עם נחיתה ליד הקו לא נספרו באחוזים.
        </p>
        {data.low_reliability && <p className="warn">הסרטון באיכות נמוכה: התוצאות פחות אמינות.</p>}
        {data.degraded && <p className="warn">זיהוי הנגיעות נכשל ({data.degraded}): מוצגים נקודות ומפות חום בלבד.</p>}
      </div>

      {data.insights.length > 0 && (
        <div className="card">
          <h2>תובנות</h2>
          {data.insights.map((ins) => (
            <div key={ins.id} className="insight">
              <h3>{ins.title}</h3>
              <p>{ins.text}</p>
              <div className="clips">
                {ins.clips.map((c) => c.url && <video key={c.path} src={c.url} controls preload="metadata" />)}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="card row top">
        <div>
          <h2>מפת מגרש</h2>
          <Court size={size} points={points} heatmap={heat ? data.players[heat]?.heatmap : null} />
          <p className="muted">● הגשה ■ התקפה</p>
          <label>
            מפת חום
            <select value={heat} onChange={(e) => setHeat(e.target.value as Slot | "")}>
              <option value="">ללא</option>
              {SLOTS.map((s) => <option key={s} value={s}>{n(s)}</option>)}
            </select>
          </label>
        </div>
        <table>
          <thead>
            <tr><th>שחקן</th><th>ריצה (מ')</th><th>נגיעות</th><th>הגשה</th><th>קבלה</th><th>כרישים</th><th>איברים</th></tr>
          </thead>
          <tbody>
            {SLOTS.map((s) => {
              const p = data.players[s];
              if (!p) return null;
              return (
                <tr key={s}>
                  <td>{p.name}</td>
                  <td>{Math.round(p.distance_in_play_m)}</td>
                  <td>{p.touches}</td>
                  <td>{pct(p.serve_win_pct)}</td>
                  <td>{pct(p.reception_win_pct)}</td>
                  <td>{p.shark_attacks}</td>
                  <td className="muted">
                    {Object.entries(p.touches_by_body_part).map(([k, v]) => `${BODY_PARTS[k] ?? k} ${v}`).join(", ")}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="card">
        <h2>לעומת משחקים קודמים</h2>
        {SLOTS.map((s) => {
          const h = data.history[s];
          if (!h || h.matches.length === 0) return null;
          return (
            <div key={s}>
              <h3>{n(s)}</h3>
              <table>
                <thead><tr><th>תאריך</th><th>ריצה</th><th>נגיעות</th><th>הגשה</th><th>קבלה</th></tr></thead>
                <tbody>
                  {h.matches.map((m) => (
                    <tr key={m.match_id}>
                      <td>{new Date(m.recorded_at).toLocaleDateString("he-IL")}</td>
                      <td>{m.distance_in_play_m != null ? Math.round(m.distance_in_play_m) : "-"}</td>
                      <td>{m.touches ?? "-"}</td>
                      <td>{pct(m.serve_win_pct)}</td>
                      <td>{pct(m.reception_win_pct)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        })}
        {SLOTS.every((s) => !data.history[s]?.matches.length) && <p className="muted">אין עדיין משחקים קודמים.</p>}
      </div>
    </div>
  );
}
