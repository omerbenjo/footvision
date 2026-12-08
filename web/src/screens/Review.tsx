// Review (spec user flow step 5, optional): the event timeline; correct a wrong touch, body
// part or player. Every correction is saved as a training label and the stats are refreshed.

import { useState } from "react";
import { api, type RallyItem, type Slot, SLOTS, type TouchItem } from "../lib/api";
import { BODY_PARTS, clock, END_REASONS, TOUCH_TYPES } from "../lib/labels";
import { go } from "../lib/route";
import { useAsync } from "../lib/useAsync";

function TouchRowEdit({ t, fps, onSaved }: { t: TouchItem; fps: number | null; onSaved: (t: TouchItem) => void }) {
  const [err, setErr] = useState<string | null>(null);
  async function patch(p: { player?: Slot; body_part?: string; type?: string }) {
    try {
      onSaved((await api.correctTouch(t.id, p)).touch);
      setErr(null);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }
  return (
    <tr className={t.corrected ? "corrected" : ""}>
      <td>{clock(t.frame, fps)}</td>
      <td>
        <select value={t.player} onChange={(e) => patch({ player: e.target.value as Slot })}>
          {SLOTS.map((s) => <option key={s}>{s}</option>)}
        </select>
      </td>
      <td>
        <select value={t.body_part} onChange={(e) => patch({ body_part: e.target.value })}>
          {Object.entries(BODY_PARTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        {t.body_part_low_confidence && <span title="ביטחון נמוך"> ?</span>}
      </td>
      <td>
        <select value={t.type} onChange={(e) => patch({ type: e.target.value })}>
          {Object.entries(TOUCH_TYPES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
      </td>
      <td className="muted">{t.confidence != null ? `${Math.round(t.confidence * 100)}%` : ""}</td>
      <td>{err && <span className="error">{err}</span>}{t.corrected && "✎"}</td>
    </tr>
  );
}

export function Review({ id }: { id: string }) {
  const { data, error, setData } = useAsync(() => api.events(id), [id]);
  const [open, setOpen] = useState<string | null>(null);
  if (error) return <div className="card"><p className="error">{error}</p></div>;
  if (!data) return <div className="card"><p className="muted">טוען...</p></div>;

  function saved(r: RallyItem, t: TouchItem) {
    setData((d) => d && {
      ...d,
      rallies: d.rallies.map((x) => x.id !== r.id ? x : { ...x, touches: x.touches.map((y) => (y.id === t.id ? t : y)) }),
    });
  }

  return (
    <div className="card">
      <div className="row between">
        <h2>ביקורת אירועים</h2>
        <button onClick={() => go(`/m/${id}/report`)}>לדוח</button>
      </div>
      <p className="muted">תיקון נשמר כתווית לאימון הבא, והסטטיסטיקות מתעדכנות ברקע.</p>
      {data.rallies.map((r) => (
        <div key={r.id} className="rally">
          <button className="link" onClick={() => setOpen(open === r.id ? null : r.id)}>
            נקודה {r.index + 1} · {clock(r.start_frame, data.fps)} · {r.touches.length} נגיעות ·
            {" "}{END_REASONS[r.end_reason ?? ""] ?? r.end_reason}
            {r.winner_team && ` · ${r.winner_team} זכו`}{r.uncertain && " · נחיתה לא ודאית"}{r.fault && ` · עבירה`}
          </button>
          {open === r.id && (
            <table>
              <thead><tr><th>זמן</th><th>שחקן</th><th>איבר</th><th>סוג</th><th>ביטחון</th><th /></tr></thead>
              <tbody>
                {r.touches.map((t) => <TouchRowEdit key={t.id} t={t} fps={data.fps} onSaved={(nt) => saved(r, nt)} />)}
              </tbody>
            </table>
          )}
        </div>
      ))}
    </div>
  );
}
