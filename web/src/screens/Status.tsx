// Processing progress per stage (spec user flow step 4).

import { useEffect } from "react";
import { api } from "../lib/api";
import { STAGES, STATUS } from "../lib/labels";
import { go } from "../lib/route";
import { useAsync } from "../lib/useAsync";

const POLL_MS = 3000;
const ICON = { running: "⏳", cached: "✓", done: "✓", failed: "✗" } as const;

export function Status({ id }: { id: string }) {
  const { data, error, reload } = useAsync(() => api.status(id), [id]);
  useEffect(() => {
    if (!data) return;
    if (data.status === "awaiting_players") return go(`/m/${id}/players`);
    if (data.status === "done") return go(`/m/${id}/report`);
    if (data.status === "failed") return;
    const t = setTimeout(reload, POLL_MS);
    return () => clearTimeout(t);
  }, [data, id, reload]);
  return (
    <div className="card">
      <h2>עיבוד</h2>
      {error && <p className="error">{error}</p>}
      {data && (
        <>
          <p>סטטוס: <b>{STATUS[data.status] ?? data.status}</b></p>
          {data.error && <p className="error">{data.error}</p>}
          <ul className="stages">
            {Object.keys(STAGES).map((s) => {
              const p = data.progress[s];
              return (
                <li key={s} className={p?.state ?? "pending"}>
                  {p ? ICON[p.state] : "·"} {STAGES[s]}
                  {p && p.state === "done" && <span className="muted"> {p.elapsed_s.toFixed(0)}s</span>}
                </li>
              );
            })}
          </ul>
        </>
      )}
    </div>
  );
}
