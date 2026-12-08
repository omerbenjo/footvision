import { useState } from "react";
import { api, token } from "../lib/api";
import { go } from "../lib/route";

export function Login() {
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    token.set(value.trim());
    try {
      await api.me();
      go("/");
    } catch {
      token.clear();
      setError("הטוקן לא תקין");
    }
  }
  return (
    <form className="card narrow" onSubmit={submit}>
      <h2>כניסה</h2>
      <p className="muted">הדביקו את טוקן ה-API שקיבלתם ממנהל המערכת.</p>
      <input value={value} onChange={(e) => setValue(e.target.value)} placeholder="token" dir="ltr" />
      {error && <p className="error">{error}</p>}
      <button disabled={!value.trim()}>כניסה</button>
    </form>
  );
}
