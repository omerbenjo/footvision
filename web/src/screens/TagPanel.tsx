// Tagging one point's attacks: pick the attacker, then where it went.
import { useState } from "react";
import { outcomeLabel, ZONES, type Outcome, type Player, type PointTags } from "../lib/tags";

const TEAM_CLASS = ["t0", "t1"];
// Opponent's half seen from the attacker: deep row (חזק) away from the net, short row (קטן)
// by the net; first column on the attacker's side (קו), last on the diagonal (קרוס).
const GRID_ROWS = [[4, 5, 6], [1, 2, 3]];

export function TagPanel({ players, value, onChange }: {
  players: Player[];
  value: PointTags;
  onChange: (t: PointTags) => void;
}) {
  const [player, setPlayer] = useState<number | null>(null);
  const [defended, setDefended] = useState(false);
  const [shark, setShark] = useState(false);

  const add = (outcome: Outcome) => {
    if (player === null) return;
    onChange({ ...value, attacks: [...value.attacks, { player, outcome, defended }] });
    setDefended(false);
    setShark(false);
  };
  const remove = (i: number) =>
    onChange({ ...value, attacks: value.attacks.filter((_, k) => k !== i) });

  return (
    <div className="tag">
      <div className="tag-step">
        <span className="step">1</span>
        <span>מי שלח את הכדור?</span>
        <div className="tag-players">
          {players.map((pl, i) => (
            <button key={i} className={`pl ${TEAM_CLASS[pl.team]} ${player === i ? "on" : ""}`} onClick={() => setPlayer(i)}>
              {pl.name}
            </button>
          ))}
        </div>
      </div>
      <div className={`tag-step ${player === null ? "dim" : ""}`}>
        <span className="step">2</span>
        <span>{shark ? "לאן נחת ה־Shark?" : "לאן?"}</span>
        <div className="tag-where">
          <div className="mini-court" aria-label="חצי המגרש של היריב">
            <div className="mc-labels"><span>קו</span><span>אמצע</span><span>קרוס</span></div>
            {GRID_ROWS.map((row) => (
              <div className="mc-row" key={row[0]}>
                {row.map((z) => (
                  <button key={z} disabled={player === null} className={shark ? "zone shark" : "zone"}
                          onClick={() => add(shark ? { kind: "shark", zone: z } : { kind: "zone", zone: z })}>
                    <b>{z}</b><span>{ZONES[z - 1]}</span>
                  </button>
                ))}
              </div>
            ))}
            <div className="mc-net">רשת · התוקף מהצד הזה</div>
          </div>
          <div className="tag-other">
            <button disabled={player === null} className="ghost" onClick={() => add({ kind: "out" })}>אאוט</button>
            <button disabled={player === null} className="ghost" onClick={() => add({ kind: "net" })}>לרשת</button>
            <button disabled={player === null} className="ghost" onClick={() => add({ kind: "free" })}>Free ball</button>
            <button disabled={player === null} className={shark ? "bad-on" : "ghost"} onClick={() => setShark(!shark)}>
              Shark attack{shark ? " (בחר אזור)" : ""}
            </button>
            <label className="check">
              <input type="checkbox" checked={defended} onChange={(e) => setDefended(e.target.checked)} />
              עשו עליה הגנה (האזור: איפה שהמגן נגע)
            </label>
          </div>
        </div>
      </div>

      <div className="tag-list">
        {value.attacks.length === 0 && <span className="muted">עוד לא תויג כלום בנקודה הזאת. תייג כל התקפה בראלי לפי הסדר, גם התקפות שהוגנו והראלי המשיך.</span>}
        {value.attacks.map((a, i) => (
          <span key={i} className={`tag-item ${TEAM_CLASS[players[a.player]?.team ?? 0]}`}>
            {i + 1}. {players[a.player]?.name ?? "?"} · {outcomeLabel(a.outcome)}{a.defended ? " · הגנו" : ""}
            <button className="x" aria-label="מחק" onClick={() => remove(i)}>×</button>
          </span>
        ))}
      </div>
      <label className="netfoul">
        נגיעה ברשת (לפי השופט):
        <select
          value={value.netFoul ?? ""}
          onChange={(e) => onChange({ ...value, netFoul: e.target.value === "" ? null : Number(e.target.value) })}
        >
          <option value="">אין</option>
          {players.map((pl, i) => <option key={i} value={i}>{pl.name}</option>)}
        </select>
      </label>
    </div>
  );
}
