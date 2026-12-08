import type { Point } from "../lib/api";
import { type CourtBox, toSvg, viewBox } from "../lib/court";

const COLORS: Record<string, string> = { A1: "#1f77b4", A2: "#6baed6", B1: "#d62728", B2: "#fc9272" };

export function Court({ size, points }: { size: number; points: { slot: string; kind: "serve" | "attack"; p: Point }[] }) {
  const b: CourtBox = { size, margin: 1.5, scale: 16 };
  const [w, h] = viewBox(b);
  const [x0, y0] = toSvg(b, 0, 2 * size);
  const [x1, y1] = toSvg(b, size, 0);
  const [, yn] = toSvg(b, 0, size);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="court">
      <rect x={0} y={0} width={w} height={h} fill="#f4e4c1" />
      <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke="#555" strokeWidth={2} />
      <line x1={x0 - 8} y1={yn} x2={x1 + 8} y2={yn} stroke="#222" strokeWidth={3} />
      {points.map(({ slot, kind, p }, i) => {
        const [x, y] = toSvg(b, p[0], p[1]);
        return kind === "serve" ? (
          <circle key={i} cx={x} cy={y} r={5} fill={COLORS[slot]} opacity={0.85} />
        ) : (
          <rect key={i} x={x - 5} y={y - 5} width={10} height={10} fill={COLORS[slot]} opacity={0.85} />
        );
      })}
    </svg>
  );
}
