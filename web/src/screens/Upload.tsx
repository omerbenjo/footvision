// Upload (spec user flow step 1): file, date, location, the 4 players and their consent.

import { useState } from "react";
import { api, type PlayerConsent, SLOTS } from "../lib/api";
import { go } from "../lib/route";
import { uploadParts } from "../lib/upload";

const blank = (): PlayerConsent[] =>
  SLOTS.map((slot) => ({ slot, name: "", consent: false, adult: true, training_consent: false }));

export function consentProblems(players: PlayerConsent[]): string[] {
  const out: string[] = [];
  for (const p of players) {
    if (!p.name.trim()) out.push(`${p.slot}: חסר שם`);
    else if (!p.consent) out.push(`${p.name}: חסרה הסכמה`);
    else if (!p.adult && !(p.guardian_name?.trim() && p.guardian_consent))
      out.push(`${p.name}: שחקן מתחת לגיל 18 צריך הסכמת הורה`);
  }
  return out;
}

export function Upload() {
  const [file, setFile] = useState<File | null>(null);
  const [date, setDate] = useState("");
  const [location, setLocation] = useState("");
  const [players, setPlayers] = useState(blank);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const problems = consentProblems(players);

  function update(i: number, patch: Partial<PlayerConsent>) {
    setPlayers((ps) => ps.map((p, j) => (j === i ? { ...p, ...patch } : p)));
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setError(null);
    try {
      const m = await api.createMatch({
        filename: file.name,
        size_bytes: file.size,
        recorded_at: date ? new Date(date).toISOString() : undefined,
        location: location || undefined,
        players,
      });
      setProgress(0);
      const parts = await uploadParts(file, m.upload.part_size, m.upload.parts, {
        onProgress: (b) => setProgress(b / file.size),
      });
      await api.completeUpload(m.match_id, parts);
      go(`/m/${m.match_id}/calibrate`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setProgress(null);
    }
  }

  return (
    <form className="card" onSubmit={submit}>
      <h2>העלאת משחק</h2>
      <label>
        קובץ וידאו (mp4 / mov)
        <input type="file" accept=".mp4,.mov,video/mp4,video/quicktime"
               onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
      </label>
      <p className="muted">מומלץ 1080p ו-50 פריימים לשנייה לפחות. סרטון חלש יותר יעובד, אבל הדוח יסומן באמינות נמוכה.</p>
      <div className="row">
        <label>
          תאריך
          <input type="date" value={date} onChange={(e) => setDate(e.target.value)} />
        </label>
        <label>
          מיקום
          <input value={location} onChange={(e) => setLocation(e.target.value)} />
        </label>
      </div>
      <h3>השחקנים והסכמתם</h3>
      <p className="muted">
        כל ארבעת השחקנים צריכים להסכים במפורש לעיבוד הסרטון. אנשים מחוץ למגרש יטושטשו בקליפים.
        הסרטון המקורי נמחק אחרי 30 יום; הנתונים המעובדים נשמרים.
      </p>
      <div className="players-grid">
        {players.map((p, i) => (
          <fieldset key={p.slot}>
            <legend>{p.slot[0] === "A" ? "זוג A" : "זוג B"} · {p.slot}</legend>
            <input placeholder="שם" value={p.name} onChange={(e) => update(i, { name: e.target.value })} />
            <label className="check">
              <input type="checkbox" checked={p.consent} onChange={(e) => update(i, { consent: e.target.checked })} />
              מסכים/ה לעיבוד הסרטון
            </label>
            <label className="check">
              <input type="checkbox" checked={!p.adult} onChange={(e) => update(i, { adult: !e.target.checked })} />
              מתחת לגיל 18
            </label>
            {!p.adult && (
              <>
                <input placeholder="שם ההורה" value={p.guardian_name ?? ""}
                       onChange={(e) => update(i, { guardian_name: e.target.value })} />
                <label className="check">
                  <input type="checkbox" checked={!!p.guardian_consent}
                         onChange={(e) => update(i, { guardian_consent: e.target.checked })} />
                  ההורה מסכים/ה
                </label>
              </>
            )}
            <label className="check">
              <input type="checkbox" checked={p.training_consent}
                     onChange={(e) => update(i, { training_consent: e.target.checked })} />
              מסכים/ה גם לשימוש לאימון מודלים (רשות)
            </label>
          </fieldset>
        ))}
      </div>
      {problems.length > 0 && <ul className="muted">{problems.map((p) => <li key={p}>{p}</li>)}</ul>}
      {error && <p className="error">{error}</p>}
      {progress !== null && <progress value={progress} max={1} />}
      <button disabled={!file || problems.length > 0 || progress !== null}>העלאה</button>
    </form>
  );
}
