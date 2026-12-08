// Court-diagram geometry: court metres (x across, y along, net at y = S, near side y < S)
// -> SVG coordinates with the far side at the top.

export interface CourtBox {
  size: number; // S: court width (m); length is 2S
  margin: number; // metres drawn around the court
  scale: number; // px per metre
}

export function toSvg(b: CourtBox, x: number, y: number): [number, number] {
  return [(x + b.margin) * b.scale, (2 * b.size + b.margin - y) * b.scale];
}

export function viewBox(b: CourtBox): [number, number] {
  return [(b.size + 2 * b.margin) * b.scale, (2 * b.size + 2 * b.margin) * b.scale];
}
