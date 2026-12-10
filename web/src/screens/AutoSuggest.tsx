// The automatic tagging's attacks for one point: what it found, how sure, and a copy button.
import { fmtTime } from "../lib/local";
import { outcomeLabel, type AutoAttack, type Player } from "../lib/tags";

const TEAM_CLASS = ["t0", "t1"];

export function AutoSuggest({ attacks, players, onCopy, onSeek }: {
  attacks: AutoAttack[] | undefined;
  players: Player[];
  onCopy: () => void;
  onSeek: (t: number) => void;
}) {
  if (!attacks) return <p className="muted">אין תיוג אוטומטי לנקודה הזאת.</p>;
  return (
    <div className="auto-suggest">
      <div className="row between">
        <b>הצעת המערכת ({attacks.length})</b>
        {attacks.length > 0 && <button onClick={onCopy}>העתק לתיוג שלי</button>}
      </div>
      {attacks.length === 0 && <p className="muted">המערכת לא מצאה התקפות בנקודה הזאת.</p>}
      <ul className="tag-list">
        {attacks.map((a, i) => {
          const pl = players[a.player];
          return (
            <li key={i} className={a.unsure.length ? "unsure" : ""}>
              <button className="linkish" dir="ltr" onClick={() => onSeek(a.t)}>{fmtTime(a.t)}</button>
              {pl ? <span className={`dot ${TEAM_CLASS[pl.team]}`} /> : null}
              <b>{pl ? pl.name : "?"}</b> · {outcomeLabel(a.outcome)}{a.defended ? " · הוגנה" : ""}
              {a.unsure.length > 0 && <span className="flagtxt"> · לא בטוח: {a.unsure.join(", ")}</span>}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
