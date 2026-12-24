/** Everything the page does with an attention map, kept apart from the screen so it can be tested. */

export const SIZE = 288;
export const GRID = 72;
/** Share of looks for each square of the grid. All of them add up to 1. */
export type Looks = Float32Array;
/** A rectangle as fractions of the design, from 0 to 1. */
export type Box = { x: number; y: number; w: number; h: number };

/** Where a design sits when it is shrunk to fit a square, in whole pixels. */
export function settle(w: number, h: number, size = SIZE): [number, number, number, number] {
  const k = size / Math.max(w, h);
  const nw = Math.max(1, Math.round(w * k));
  const nh = Math.max(1, Math.round(h * k));
  return [Math.floor((size - nw) / 2), Math.floor((size - nh) / 2), nw, nh];
}

/** The same place on the grid of looks. */
export const cells = (f: [number, number, number, number]) => f.map((v) => Math.round((v * GRID) / SIZE)) as [number, number, number, number];

export function maskOf([x, y, w, h]: [number, number, number, number]): Float32Array {
  const m = new Float32Array(GRID * GRID);
  for (let r = y; r < y + h; r++) m.fill(1, r * GRID + x, r * GRID + x + w);
  return m;
}

/** Reads a map stored as bytes and makes it add up to 1. */
export function unpack(text: string): Looks {
  const raw = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
  const total = raw.reduce((a, b) => a + b, 0) || 1;
  return Float32Array.from(raw, (v) => v / total);
}

/** How much of the looking happens inside a box, and how much of the design the box covers. */
export function inside(looks: Looks, at: [number, number, number, number], b: Box) {
  const [gx, gy, gw, gh] = at;
  let sum = 0;
  for (let r = 0; r < gh; r++)
    for (let c = 0; c < gw; c++) {
      // Squares on the edge of the box count for the part that is inside it.
      const wide = Math.max(0, Math.min((c + 1) / gw, b.x + b.w) - Math.max(c / gw, b.x)) * gw;
      const tall = Math.max(0, Math.min((r + 1) / gh, b.y + b.h) - Math.max(r / gh, b.y)) * gh;
      if (wide && tall) sum += looks[(gy + r) * GRID + gx + c] * wide * tall;
    }
  return { looks: sum, area: b.w * b.h };
}

export type Stop = { x: number; y: number; share: number; first: boolean };

/**
 * The spots most likely to be looked at, in a likely order. The first two come from the first second and the rest from the first three.
 * After each spot, the area around it is set aside so the next one is somewhere new.
 */
export function stops(one: Looks, three: Looks, [gx, gy, gw, gh]: [number, number, number, number], count = 5): Stop[] {
  const reach = Math.max(3, Math.max(gw, gh) * 0.1);
  const maps = [one.slice(), three.slice()];
  const out: Stop[] = [];
  for (let n = 0; n < count; n++) {
    const m = maps[n < 2 ? 0 : 1];
    let best = 0;
    let at = -1;
    for (let r = gy; r < gy + gh; r++)
      for (let c = gx; c < gx + gw; c++) {
        // Compare small neighborhoods, so one bright square cannot win alone.
        let v = 0;
        for (let i = Math.max(gy, r - 1); i <= Math.min(gy + gh - 1, r + 1); i++)
          for (let j = Math.max(gx, c - 1); j <= Math.min(gx + gw - 1, c + 1); j++) v += m[i * GRID + j];
        if (v > best) {
          best = v;
          at = r * GRID + c;
        }
      }
    if (at < 0) break;
    const [cy, cx] = [Math.floor(at / GRID), at % GRID];
    let share = 0;
    for (let r = gy; r < gy + gh; r++)
      for (let c = gx; c < gx + gw; c++)
        if (Math.hypot(r - cy, c - cx) <= reach) {
          share += maps[1][r * GRID + c];
          maps[0][r * GRID + c] = maps[1][r * GRID + c] = 0;
        }
    if (share < 0.02 && n > 2) break;
    out.push({ x: (cx - gx + 0.5) / gw, y: (cy - gy + 0.5) / gh, share, first: n < 2 });
  }
  return out;
}

/** "Top left", "Center" and so on. */
export function where(x: number, y: number) {
  const v = y < 1 / 3 ? "top" : y > 2 / 3 ? "bottom" : "";
  const h = x < 1 / 3 ? "left" : x > 2 / 3 ? "right" : "";
  const words = v && h ? `${v} ${h}` : v ? `${v} center` : h ? `middle ${h}` : "center";
  return words[0].toUpperCase() + words.slice(1);
}

/** Compares a box's looks with its size, in words. */
export function verdict(looks: number, area: number) {
  const times = area ? looks / area : 0;
  if (times >= 1.5) return `It pulls ${times < 9.5 ? times.toFixed(1).replace(/\.0$/, "") : Math.round(times)} times its share for its size.`;
  if (times >= 0.75) return "That is about what its size would earn.";
  if (looks < 0.01) return "Almost nobody looks here in the first three seconds.";
  return "That is less than its size would earn.";
}

/** The level that marks off the most-looked-at part of a design, such as its top fifth. */
export function level(looks: Looks, area: number) {
  const sorted = Float32Array.from(looks).sort().reverse();
  return sorted[Math.min(sorted.length - 1, Math.floor(area))];
}
