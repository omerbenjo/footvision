import { api } from "../lib/api";
import { STATUS } from "../lib/labels";
import { go, screenFor } from "../lib/route";
import { useAsync } from "../lib/useAsync";

export function Matches() {
  const { data, error, loading } = useAsync(api.matches, []);
  return (
    <div className="card">
      <div className="row between">
        <h2>המשחקים שלי</h2>
        <button onClick={() => go("/new")}>משחק חדש</button>
      </div>
      {loading && <p className="muted">טוען...</p>}
      {error && <p className="error">{error}</p>}
      {data && data.length === 0 && <p className="muted">עוד אין משחקים. העלו את הראשון.</p>}
      {data && data.length > 0 && (
        <table>
          <thead>
            <tr>
              <th>תאריך</th>
              <th>מיקום</th>
              <th>סטטוס</th>
            </tr>
          </thead>
          <tbody>
            {data.map((m) => (
              <tr key={m.id} className="clickable" onClick={() => go(screenFor(m.id, m.status))}>
                <td>{m.recorded_at ? new Date(m.recorded_at).toLocaleDateString("he-IL") : "-"}</td>
                <td>{m.location ?? "-"}</td>
                <td>{STATUS[m.status] ?? m.status}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
