// #/local: matches analysed on this machine (outputs/*/broadcast/points.json).
import { useEffect, useState } from "react";
import { local, type LocalItem } from "../lib/local";

export function LocalMatches() {
  const [items, setItems] = useState<LocalItem[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    local.list().then(setItems, (e: Error) => setError(e.message));
  }, []);
  if (error) return <div className="card error">{error}</div>;
  if (!items) return <div className="card muted">טוען…</div>;
  return (
    <div className="card">
      <h1>משחקים שנותחו במחשב הזה</h1>
      {items.length === 0 && (
        <p className="muted">אין עדיין. מריצים: uv run footvision broadcast points --video … --broadcast …</p>
      )}
      <ul className="lm-list">
        {items.map((m) => (
          <li key={m.id}>
            <a href={`#/local/${m.id}`}>
              <b>{m.teams.length === 2 && m.teams[0] !== "top row" ? `${m.teams[0]} נגד ${m.teams[1]}` : m.id}</b>
              <span className="muted">{m.broadcast} · {m.points} נקודות</span>
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}
