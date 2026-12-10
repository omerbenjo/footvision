// Per-player summary from the attack tags: zone map for one player, table for all four.
import { useState } from "react";
import { pct, ZONES, type Player, type PlayerStats } from "../lib/tags";

const TEAM_CLASS = ["t0", "t1"];
const GRID_ROWS = [[4, 5, 6], [1, 2, 3]];

function heat(count: number, max: number): React.CSSProperties {
  const t = max ? count / max : 0;
  const mix = (a: number, b: number) => Math.round(a + (b - a) * (0.12 + 0.88 * t));
  return {
    background: count ? `rgb(${mix(253, 194)},${mix(236, 65)},${mix(222, 12)})` : "#f3efe6",
    color: t > 0.55 ? "white" : "#1d2733",
  };
}

export function PlayerSummary({ players, stats, source, onSource, tagged, total, onRename }: {
  players: Player[];
  stats: PlayerStats[];
  source: "mine" | "auto";
  onSource?: (s: "mine" | "auto") => void;
  tagged: number;
  total: number;
  onRename: (i: number, name: string) => void;
}) {
  const [sel, setSel] = useState(0);
  const s = stats[sel];
  if (!s) return null;
  const max = Math.max(...s.zones.map((z) => z.count), 1);
  const smax = Math.max(...s.shark, 1);
  const sharkTotal = s.shark.reduce((a, b) => a + b, 0);

  return (
    <section className="card">
      <div className="row between">
        <h2>סיכום לפי שחקן</h2>
        <span className="muted">
          {onSource && (
            <span className="seg">
              <button className={source === "mine" ? "on" : ""} onClick={() => onSource("mine")}>התיוג שלי</button>
              <button className={source === "auto" ? "on" : ""} onClick={() => onSource("auto")}>אוטומטי</button>
            </span>
          )}
          {source === "auto" ? "מהתיוג האוטומטי" : "מתוך התיוג שלך"} · תויגו {tagged} מתוך {total} נקודות
        </span>
      </div>
      <div className="tag-players">
        {players.map((pl, i) => (
          <button key={i} className={`pl ${TEAM_CLASS[pl.team]} ${sel === i ? "on" : ""}`} onClick={() => setSel(i)}>
            {pl.name}
          </button>
        ))}
      </div>

      <div className="ps">
        <div className="ps-court">
          <div className="mc-labels"><span>קו</span><span>אמצע</span><span>קרוס</span></div>
          {GRID_ROWS.map((row) => (
            <div className="ps-row" key={row[0]}>
              {row.map((z) => {
                const c = s.zones[z - 1];
                return (
                  <div key={z} className="ps-zone" style={heat(c.count, max)}>
                    <span className="zl">{z} · {ZONES[z - 1]}</span>
                    <b>{c.count}</b>
                    <span>{pct(c.count, s.attacks)} מההתקפות</span>
                    <span className="zp">{c.points} נקודות</span>
                  </div>
                );
              })}
            </div>
          ))}
          <div className="mc-net">רשת · {players[sel].name} תוקף מהצד הזה</div>
        </div>

        <div className="ps-side">
          <div className="ps-tiles">
            <div><b>{s.attacks}</b><span>התקפות</span></div>
            <div><b>{s.points}</b><span>נקודות ({pct(s.points, s.attacks)})</span></div>
            <div><b>{s.out}</b><span>אאוט ({pct(s.out, s.attacks)})</span></div>
            <div><b>{s.net}</b><span>לרשת ({pct(s.net, s.attacks)})</span></div>
            <div><b>{s.free}</b><span>Free ball שהעביר</span></div>
            <div><b>{s.netFouls}</b><span>נגיעות ברשת</span></div>
          </div>
          <h3>Shark attack · {sharkTotal} ({s.sharkPoints} נקודות)</h3>
          <div className="ps-shark">
            {GRID_ROWS.map((row) => (
              <div className="ps-row" key={row[0]}>
                {row.map((z) => (
                  <div key={z} className="ps-szone" style={heat(s.shark[z - 1], smax)}>{s.shark[z - 1]}</div>
                ))}
              </div>
            ))}
            <div className="mc-net small">רשת</div>
          </div>
        </div>
      </div>

      <div className="scroll">
        <table className="points">
          <thead>
            <tr>
              <th>שחקן</th>
              {ZONES.map((z, i) => <th key={z}>{i + 1} {z}</th>)}
              <th>אאוט</th><th>רשת</th><th>התקפות</th><th>נקודות</th><th>Free ball</th><th>Shark</th><th>נגיעות ברשת</th>
            </tr>
          </thead>
          <tbody>
            {players.map((pl, i) => {
              const st = stats[i];
              return (
                <tr key={i} className={sel === i ? "sel" : ""}>
                  <td>
                    <span className={`dot ${TEAM_CLASS[pl.team]}`} />
                    <input className="name" value={pl.name} aria-label="שם השחקן" onChange={(e) => onRename(i, e.target.value)} />
                  </td>
                  {st.zones.map((z, k) => <td key={k} className="num">{z.count}</td>)}
                  <td className="num">{st.out}</td>
                  <td className="num">{st.net}</td>
                  <td className="num"><b>{st.attacks}</b></td>
                  <td className="num">{st.points} ({pct(st.points, st.attacks)})</td>
                  <td className="num">{st.free}</td>
                  <td className="num">{st.shark.reduce((a, b) => a + b, 0)}</td>
                  <td className="num">{st.netFouls}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="muted small-print">
        "התקפות": כל התקפה שתויגה, גם כאלה שהוגנו והראלי המשיך אחריהן.
        "נקודות": התקפה שהייתה הפעולה האחרונה שתויגה בנקודה, והקבוצה של התוקף זכתה בנקודה לפי הלוח.
        אחוזים: מתוך ההתקפות של השחקן (6 האזורים, אאוט ורשת). Shark ו־Free ball נספרים בנפרד.
        את השמות אפשר לתקן בטבלה.
      </p>
    </section>
  );
}
