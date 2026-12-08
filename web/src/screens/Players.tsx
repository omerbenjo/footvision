// Player assignment (spec user flow step 3): each crop from the first minute gets a name
// and a slot (A1, A2, B1, B2).

import { useEffect, useState } from "react";
import { api, type Slot, SLOTS } from "../lib/api";
import { go } from "../lib/route";
import { useAsync } from "../lib/useAsync";

export function assignmentProblems(rows: Record<string, { name: string; slot: Slot }>): string[] {
  const finals = Object.values(rows).map((r) => r.slot);
  const out: string[] = [];
  if (new Set(finals).size !== 4 || finals.length !== 4) out.push("כל משבצת (A1..B2) פעם אחת בדיוק");
  if (Object.values(rows).some((r) => !r.name.trim())) out.push("חסר שם");
  return out;
}

export function Players({ id }: { id: string }) {
  const { data, error } = useAsync(() => api.playersPreview(id), [id]);
  const [rows, setRows] = useState<Record<string, { name: string; slot: Slot }>>({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!data) return;
    setRows(Object.fromEntries(Object.keys(data.slots).map((s) => [s, { name: data.names[s] ?? "", slot: s as Slot }])));
  }, [data]);

  if (error) return <div className="card"><p className="error">{error}</p></div>;
  if (!data) return <div className="card"><p className="muted">טוען...</p></div>;
  const names = Object.values(data.names);
  const problems = assignmentProblems(rows);

  async function save() {
    setBusy(true);
    setErr(null);
    try {
      await api.assignPlayers(id, rows);
      await api.process(id);
      go(`/m/${id}/status`);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="card">
      <h2>מי זה מי?</h2>
      {data.needs_recalibration_from != null && (
        <p className="warn">
          המצלמה זזה במהלך הצילום.{" "}
          <button className="link" onClick={() => go(`/m/${id}/calibrate/${data.needs_recalibration_from}`)}>כיול מחדש מאותו רגע</button>
        </p>
      )}
      {data.low_reliability && <p className="warn">איכות הסרטון נמוכה ({data.reasons.join(", ")}): הדוח יסומן באמינות נמוכה.</p>}
      <div className="crops">
        {Object.entries(data.slots).map(([detected, info]) => (
          <div key={detected} className="crop">
            {info.image_url ? <img src={info.image_url} alt={detected} /> : <div className="noimg">אין תמונה</div>}
            <select value={rows[detected]?.name ?? ""}
                    onChange={(e) => setRows((r) => ({ ...r, [detected]: { ...r[detected], name: e.target.value } }))}>
              <option value="">בחרו שם</option>
              {names.map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
            <select value={rows[detected]?.slot ?? detected}
                    onChange={(e) => setRows((r) => ({ ...r, [detected]: { ...r[detected], slot: e.target.value as Slot } }))}>
              {SLOTS.map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
        ))}
      </div>
      {problems.length > 0 && <p className="muted">{problems.join(" · ")}</p>}
      {err && <p className="error">{err}</p>}
      <button onClick={save} disabled={busy || problems.length > 0}>שמירה ועיבוד</button>
    </div>
  );
}
