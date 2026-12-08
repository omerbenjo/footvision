// Court-click state: 4 corners in a fixed order, then the 2 top ends of the net
// (spec user flow step 2; footvision/court.py CORNER_ORDER / NET_ORDER).

import type { Point } from "./api";

export const CLICK_LABELS = [
  "פינה קרובה שמאל",
  "פינה קרובה ימין",
  "פינה רחוקה ימין",
  "פינה רחוקה שמאל",
  "קצה רשת עליון שמאל",
  "קצה רשת עליון ימין",
] as const;

export interface Clicks {
  points: Point[];
}

export const emptyClicks = (): Clicks => ({ points: [] });

export function addClick(c: Clicks, p: Point): Clicks {
  return c.points.length >= CLICK_LABELS.length ? c : { points: [...c.points, p] };
}

export function undoClick(c: Clicks): Clicks {
  return { points: c.points.slice(0, -1) };
}

export const complete = (c: Clicks) => c.points.length === CLICK_LABELS.length;

export function nextLabel(c: Clicks): string | null {
  return complete(c) ? null : CLICK_LABELS[c.points.length];
}

export function toRequest(c: Clicks): { corners_px: Point[]; net_top_px: Point[] } {
  if (!complete(c)) throw new Error("6 clicks needed");
  return { corners_px: c.points.slice(0, 4), net_top_px: c.points.slice(4, 6) };
}

/** Click position on a scaled <img> -> pixel coordinates of the original frame. */
export function toImagePx(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  natural: { width: number; height: number },
): Point {
  const x = ((clientX - rect.left) / rect.width) * natural.width;
  const y = ((clientY - rect.top) / rect.height) * natural.height;
  return [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
}
