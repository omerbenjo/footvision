// Court calibration (spec user flow step 2): click 4 corners and the 2 net tops, choose the
// court size, see the computed lines over the frame, confirm or fix.

import { useEffect, useRef, useState } from "react";
import { api, type CalibrationResult } from "../lib/api";
import {
  addClick,
  CLICK_LABELS,
  complete,
  emptyClicks,
  nextLabel,
  toImagePx,
  toRequest,
  undoClick,
} from "../lib/calibration";
import { go } from "../lib/route";

export function Calibrate({ id, frameIndex = 0 }: { id: string; frameIndex?: number }) {
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [natural, setNatural] = useState({ width: 0, height: 0 });
  const [clicks, setClicks] = useState(emptyClicks);
  const [size, setSize] = useState(8.5);
  const [result, setResult] = useState<CalibrationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const img = useRef<HTMLImageElement>(null);

  useEffect(() => {
    let url: string | null = null;
    api.frame(id, frameIndex).then(
      (b) => setFrameUrl((url = URL.createObjectURL(b))),
      (e) => setError(String(e.message ?? e)),
    );
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [id, frameIndex]);

  function click(e: React.MouseEvent<HTMLImageElement>) {
    if (!img.current) return;
    const p = toImagePx(e.clientX, e.clientY, img.current.getBoundingClientRect(), natural);
    setClicks((c) => addClick(c, p));
    setResult(null);
  }

  async function send(confirm: boolean) {
    setBusy(true);
    setError(null);
    try {
      const r = await api.calibrate(id, {
        ...toRequest(clicks),
        size_m: size,
        image_size: [natural.width, natural.height],
        frame_index: frameIndex,
        confirm,
      });
      setResult(r);
      if (r.saved) go(`/m/${id}/status`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const label = nextLabel(clicks);
  return (
    <div className="card">
      <h2>כיול מגרש</h2>
      {frameIndex > 0 && <p className="warn">המצלמה זזה במהלך הצילום: סמנו את המגרש מחדש על הפריים מהרגע שבו זה קרה.</p>}
      <p>{label ? <>לחצו על: <b>{label}</b> ({clicks.points.length + 1}/{CLICK_LABELS.length})</> : "כל הנקודות סומנו."}</p>
      <div className="row">
        <label>
          מידות מגרש
          <select value={size} onChange={(e) => setSize(Number(e.target.value))}>
            <option value={8}>8 × 16 מ'</option>
            <option value={8.5}>8.5 × 17 מ'</option>
            <option value={9}>9 × 18 מ'</option>
          </select>
        </label>
        <button type="button" onClick={() => setClicks(undoClick)} disabled={!clicks.points.length}>ביטול נקודה</button>
        <button type="button" onClick={() => { setClicks(emptyClicks()); setResult(null); }}>התחלה מחדש</button>
      </div>
      {error && <p className="error">{error}</p>}
      <div className="frame">
        {result?.overlay_png_base64 ? (
          <img src={`data:image/png;base64,${result.overlay_png_base64}`} alt="overlay" />
        ) : (
          frameUrl && (
            <>
              <img ref={img} src={frameUrl} alt="frame" onClick={click}
                   onLoad={(e) => setNatural({ width: e.currentTarget.naturalWidth, height: e.currentTarget.naturalHeight })} />
              <svg className="marks" viewBox={`0 0 ${natural.width || 1} ${natural.height || 1}`}>
                {clicks.points.map(([x, y], i) => (
                  <g key={i}>
                    <circle cx={x} cy={y} r={natural.width / 150} className={i < 4 ? "corner" : "net"} />
                    <text x={x + natural.width / 100} y={y}>{i + 1}</text>
                  </g>
                ))}
              </svg>
            </>
          )
        )}
      </div>
      {result && (
        <p className={result.net_check.ok ? "ok" : "error"}>
          בדיקת רשת: סטייה {(result.net_check.max_error_m * 100).toFixed(0)} ס"מ
          {result.net_check.ok ? " - תקין" : ` (מעל ${(result.net_check.threshold_m * 100).toFixed(0)} ס"מ, תקנו את הנקודות)`}
        </p>
      )}
      <div className="row">
        <button onClick={() => send(false)} disabled={!complete(clicks) || busy}>הצגת קווי המגרש</button>
        <button onClick={() => send(true)} disabled={!result?.net_check.ok || busy}>אישור והמשך</button>
        {result && <button type="button" onClick={() => setResult(null)}>חזרה לנקודות</button>}
      </div>
    </div>
  );
}
