// #/local/<id>: one analysed broadcast on this machine — score, every point on video, review.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  fmtTime,
  local,
  playWindow,
  pointKey,
  sets,
  teamNames,
  type LocalAnalysis,
  type LocalPoint,
  type Mark,
  type Review,
} from "../lib/local";
import { defaultPlayers, plainTags, summarise, taggedCount, type AutoTags, type PointTags, type Tags } from "../lib/tags";
import { AutoSuggest } from "./AutoSuggest";
import { PlayerSummary } from "./PlayerSummary";
import { TagPanel } from "./TagPanel";

const TEAM_CLASS = ["t0", "t1"];

function Chip({ p, active, mark, tagged, onPick }: {
  p: LocalPoint;
  active: boolean;
  mark?: Mark;
  tagged: boolean;
  onPick: () => void;
}) {
  const cls = [
    "chip",
    tagged ? "tagged" : "",
    p.winner === null ? "tx" : TEAM_CLASS[p.winner],
    p.note ? "flag" : "",
    active ? "active" : "",
    mark?.status ?? "",
  ].join(" ");
  const score = `${p.after[0]}:${p.after[1]}`;
  return (
    <button className={cls} onClick={onPick} title={`${score}${p.note_he ? ` · ${p.note_he}` : ""}`}>
      {p.winner === null ? "?" : p.after[p.winner]}
    </button>
  );
}

export function LocalMatch({ id }: { id: string }) {
  const [a, setA] = useState<LocalAnalysis | null>(null);
  const [error, setError] = useState("");
  const [review, setReview] = useState<Review>({});
  const [current, setCurrent] = useState(0);
  const [autoStop, setAutoStop] = useState(true);
  const [tags, setTags] = useState<Tags | null>(null);
  const [auto, setAuto] = useState<AutoTags | null>(null);
  const [source, setSource] = useState<"mine" | "auto">("mine");
  const video = useRef<HTMLVideoElement>(null);
  const stopAt = useRef<number | null>(null);

  useEffect(() => {
    local.analysis(id).then(setA, (e: Error) => setError(e.message));
    local.review(id).then(setReview, () => setReview({}));
  }, [id]);

  useEffect(() => {
    if (!a || tags) return;
    const fresh = (): Tags => ({ players: defaultPlayers(teamNames(a)), points: {} });
    local.tags(id).then(
      (t) => setTags(t.players && t.points ? (t as Tags) : fresh()),
      () => setTags(fresh()),
    );
  }, [a, id, tags]);

  useEffect(() => {
    local.autoTags(id).then((t) => setAuto(t.points ? (t as AutoTags) : null), () => setAuto(null));
  }, [id]);

  const saveTags = (next: Tags) => {
    setTags(next);
    local.saveTags(id, next).catch((e: Error) => setError(`שמירת התיוג נכשלה: ${e.message}`));
  };

  const points = a?.points ?? [];
  const summary = useMemo(() => sets(points), [points]);
  const names = a ? teamNames(a) : (["", ""] as [string, string]);
  const p = points[current];

  const play = useCallback((i: number) => {
    setCurrent(i);
    const v = video.current;
    const pt = points[i];
    if (!v || !pt) return;
    const [start, end] = playWindow(pt);
    stopAt.current = end;
    v.currentTime = start;
    void v.play();
  }, [points]);

  const onTime = () => {
    const v = video.current;
    if (v && autoStop && stopAt.current !== null && v.currentTime >= stopAt.current) {
      v.pause();
      stopAt.current = null;
    }
  };

  const mark = (key: string, m: Mark) => {
    const next = { ...review, [key]: { ...review[key], ...m } };
    setReview(next);
    local.saveReview(id, next).catch((e: Error) => setError(`השמירה נכשלה: ${e.message}`));
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      if (e.key === "ArrowLeft") play(Math.min(current + 1, points.length - 1));
      if (e.key === "ArrowRight") play(Math.max(current - 1, 0));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [current, points.length, play]);

  if (error) return <div className="card error">{error}</div>;
  if (!a || !tags) return <div className="card muted">טוען…</div>;

  const reviewed = Object.values(review).filter((m) => m.status).length;
  const wrong = Object.values(review).filter((m) => m.status === "wrong").length;
  const setsWon = [0, 1].map((t) => summary.filter((s) => s.final[t] > s.final[1 - t]).length);
  const missing = summary.reduce((n, s) => n + s.missing, 0);
  const key = p ? pointKey(p) : "";
  const shown = source === "auto" && auto ? plainTags(auto, tags.players) : tags;
  const stats = summarise(points, shown);
  const pointTags: PointTags = tags.points[key] ?? { attacks: [] };

  return (
    <div className="lm">
      <div className="lm-top">
        <div>
          <a href="#/local" className="muted">← כל המשחקים</a>
          <h1>{names[0]} <span className="vs">נגד</span> {names[1]}</h1>
          <div className="muted">{a.broadcast} · קריאת הלוח: {a.digit_reader === "templates" ? "תבניות ספרות" : "OCR"}</div>
        </div>
        <table className="board">
          <tbody>
            {[0, 1].map((t) => (
              <tr key={t}>
                <th><span className={`dot ${TEAM_CLASS[t]}`} />{names[t]}</th>
                {summary.map((s) => (
                  <td key={s.set_no} className={s.final[t] > s.final[1 - t] ? "won" : ""}>{s.final[t]}</td>
                ))}
                <td className="sets">{setsWon[t]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="lm-stats">
        <div><b>{points.length}</b><span>נקודות שזוהו</span></div>
        <div><b>{missing}</b><span>חסרות (לפי הלוח)</span></div>
        <div><b>{a.flagged}</b><span>מסומנות לבדיקה</span></div>
        <div><b>{reviewed}/{points.length}</b><span>נבדקו על ידך</span></div>
        <div className={wrong ? "bad" : ""}><b>{wrong}</b><span>סומנו כשגויות</span></div>
        <div><b>{taggedCount(tags)}/{points.length}</b><span>נקודות שתויגו</span></div>
      </div>

      <div className="lm-main">
        <section className="card lm-player">
          <video
            ref={video}
            src={local.videoUrl(id)}
            controls
            preload="metadata"
            onTimeUpdate={onTime}
          />
          {p && (
            <div className="now">
              <div className="now-head">
                <div>
                  <div className="muted">מערכה {p.set_no} · נקודה {p.number}</div>
                  <div className="now-score">
                    {p.before[0]}:{p.before[1]} <span className="arrow">←</span> {p.after[0]}:{p.after[1]}
                  </div>
                  <div>
                    זכתה: {p.winner === null ? "לא ידוע" : <><span className={`dot ${TEAM_CLASS[p.winner]}`} />{names[p.winner]}</>}
                    <span className="muted"> · ראלי <span dir="ltr">{fmtTime(p.rally_start_s)}–{fmtTime(p.rally_end_s)}</span></span>
                  </div>
                  {p.note_he && <div className="warn">{p.note_he}</div>}
                </div>
                <div className="nav">
                  <button className="ghost" onClick={() => play(Math.max(current - 1, 0))}>הקודמת</button>
                  <button onClick={() => play(current)}>נגן נקודה</button>
                  <button className="ghost" onClick={() => play(Math.min(current + 1, points.length - 1))}>הבאה</button>
                </div>
              </div>
              <div className="verdict">
                <span>הנקודה זוהתה נכון?</span>
                <button className={review[key]?.status === "ok" ? "ok-on" : "ghost"} onClick={() => mark(key, { status: "ok" })}>נכון</button>
                <button className={review[key]?.status === "wrong" ? "bad-on" : "ghost"} onClick={() => mark(key, { status: "wrong" })}>שגוי</button>
                <input
                  placeholder="מה לא נכון? (לא חובה)"
                  value={review[key]?.note ?? ""}
                  onChange={(e) => mark(key, { note: e.target.value })}
                />
              </div>
              <label className="check muted">
                <input type="checkbox" checked={autoStop} onChange={(e) => setAutoStop(e.target.checked)} />
                לעצור בסוף הראלי · חיצים במקלדת: נקודה קודמת/הבאה
              </label>
              <h3>תיוג הנקודה</h3>
              {auto && (
                <AutoSuggest
                  attacks={auto.points[key]?.attacks}
                  players={tags.players}
                  onSeek={(t) => { const v = video.current; if (v) { stopAt.current = null; v.currentTime = Math.max(0, t - 2); void v.play(); } }}
                  onCopy={() => saveTags({ ...tags, points: { ...tags.points, [key]: { ...pointTags,
                    attacks: (auto.points[key]?.attacks ?? []).map(({ player, outcome, defended }) => ({ player, outcome, defended })) } } })}
                />
              )}
              <TagPanel
                key={key}
                players={tags.players}
                value={pointTags}
                onChange={(t) => saveTags({ ...tags, points: { ...tags.points, [key]: t } })}
              />
            </div>
          )}
        </section>

        <section className="card lm-sets">
          <h2>מהלך הנקודות</h2>
          {summary.map((s) => (
            <div key={s.set_no} className="set">
              <div className="set-head">
                <b>מערכה {s.set_no}</b>
                <span className="muted">{s.final[0]}:{s.final[1]}{s.missing ? ` · ${s.missing} חסרות` : ""}</span>
              </div>
              <div className="chips">
                {s.points.map((pt) => {
                  const i = points.indexOf(pt);
                  const t = tags.points[pointKey(pt)];
                  return <Chip key={pointKey(pt)} p={pt} active={i === current} mark={review[pointKey(pt)]}
                               tagged={!!t && (t.attacks.length > 0 || t.netFoul != null)} onPick={() => play(i)} />;
                })}
              </div>
            </div>
          ))}
          <div className="legend muted">
            <span><span className="dot t0" />{names[0]}</span>
            <span><span className="dot t1" />{names[1]}</span>
            <span><span className="chip-mini flag" />לבדיקה</span>
            <span><span className="chip-mini ok" />סימנת נכון</span>
            <span><span className="chip-mini wrong" />סימנת שגוי</span>
            <span><span className="chip-mini tagged" />תויגה</span>
          </div>
        </section>
      </div>

      <section className="card">
        <h2>כל הנקודות</h2>
        <div className="scroll">
          <table className="points">
            <thead>
              <tr><th>מערכה</th><th>#</th><th>תוצאה</th><th>זכתה</th><th>ראלי</th><th>משך</th><th>הערה</th><th>הבדיקה שלך</th></tr>
            </thead>
            <tbody>
              {points.map((pt, i) => {
                const m = review[pointKey(pt)];
                const dur = pt.rally_start_s !== null && pt.rally_end_s !== null ? Math.round(pt.rally_end_s - pt.rally_start_s) : null;
                return (
                  <tr key={pointKey(pt)} className={`clickable ${i === current ? "sel" : ""}`} onClick={() => play(i)}>
                    <td>{pt.set_no}</td>
                    <td>{pt.number}</td>
                    <td className="num">{pt.before[0]}:{pt.before[1]} ← {pt.after[0]}:{pt.after[1]}</td>
                    <td>{pt.winner === null ? "?" : <><span className={`dot ${TEAM_CLASS[pt.winner]}`} />{names[pt.winner]}</>}</td>
                    <td className="num"><span dir="ltr">{fmtTime(pt.rally_start_s)}–{fmtTime(pt.rally_end_s)}</span></td>
                    <td className="num">{dur === null ? "—" : `${dur} ש׳`}</td>
                    <td className={pt.note ? "flagtxt" : "muted"}>{pt.note_he || "—"}</td>
                    <td>{m?.status === "ok" ? <span className="ok">נכון</span> : m?.status === "wrong" ? <span className="error">שגוי{m.note ? `: ${m.note}` : ""}</span> : <span className="muted">—</span>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <PlayerSummary
        players={tags.players}
        stats={stats}
        source={source}
        onSource={auto ? setSource : undefined}
        tagged={taggedCount(shown)}
        total={points.length}
        onRename={(i, name) =>
          saveTags({ ...tags, players: tags.players.map((pl, k) => (k === i ? { ...pl, name } : pl)) })
        }
      />
    </div>
  );
}
