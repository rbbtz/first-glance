import { cells, GRID, type Looks, level, SIZE, settle } from "./eyes";

/** Drawing. Coral is the first second, blue is the first three, as in an eye test. */
export type Source = HTMLImageElement | ImageBitmap | HTMLCanvasElement;
export const EARLY = [244, 128, 103];
/** Dark green, for the places where both agree. */
const INK = [37, 49, 34];
export const LATER = [120, 176, 190];

export function canvas(w: number, h: number) {
  const el = document.createElement("canvas");
  el.width = Math.max(1, Math.round(w));
  el.height = Math.max(1, Math.round(h));
  return [el, el.getContext("2d", { willReadFrequently: true }) as CanvasRenderingContext2D] as const;
}

/** Shrinks in halves, which keeps small text from breaking up. */
export function shrink(src: Source, sw: number, sh: number, w: number, h: number): Source {
  let [now, cw, ch] = [src, sw, sh];
  while (cw / 2 >= w && ch / 2 >= h) {
    const [half, c] = canvas(cw / 2, ch / 2);
    c.drawImage(now, 0, 0, half.width, half.height);
    [now, cw, ch] = [half, half.width, half.height];
  }
  const [out, c] = canvas(w, h);
  c.imageSmoothingQuality = "high";
  c.drawImage(now, 0, 0, out.width, out.height);
  return out;
}

/** The square picture the model reads. */
export function forModel(src: Source, w: number, h: number) {
  const [x, y, nw, nh] = settle(w, h);
  const [, c] = canvas(SIZE, SIZE);
  c.fillStyle = "rgb(127,127,127)";
  c.fillRect(0, 0, SIZE, SIZE);
  c.drawImage(shrink(src, w, h, nw, nh), x, y);
  return c.getImageData(0, 0, SIZE, SIZE).data;
}

/** The looks as a small picture whose transparency follows `how`, cropped to the design. */
function veil(looks: Looks, at: [number, number, number, number], color: number[], how: (v: number) => number) {
  const [gx, gy, gw, gh] = at;
  const [el, c] = canvas(gw, gh);
  const img = c.createImageData(gw, gh);
  for (let r = 0; r < gh; r++)
    for (let q = 0; q < gw; q++) {
      const i = (r * gw + q) * 4;
      img.data.set(color, i);
      img.data[i + 3] = 255 * how(looks[(gy + r) * GRID + gx + q]);
    }
  c.putImageData(img, 0, 0);
  return el;
}

const ease = (a: number, b: number, v: number) => {
  const t = Math.max(0, Math.min(1, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export type Paint = { src: Source; soft: Source; w: number; h: number };

/** Prepares a design for painting: a clear copy, and a blurred one that stands for the corner of your eye. */
export function prepare(src: Source, w: number, h: number): Paint {
  const k = Math.min(1, 1400 / Math.max(w, h));
  const [pw, ph] = [Math.round(w * k), Math.round(h * k)];
  const clear = shrink(src, w, h, pw, ph);
  // Shrinking and stretching again blurs in every browser. Doing it in steps keeps it smooth.
  const tiny = Math.max(pw, ph) / 44;
  let soft = shrink(clear, pw, ph, pw / tiny, ph / tiny);
  for (const step of [tiny / 3, 1]) {
    const [el, c] = canvas(pw / step, ph / step);
    c.imageSmoothingQuality = "high";
    c.drawImage(soft, 0, 0, el.width, el.height);
    soft = el;
  }
  return { src: clear, soft, w: pw, h: ph };
}

export type Mode = "eyes" | "heat" | "plain";

export function paint(c: CanvasRenderingContext2D, p: Paint, looks: Looks, mode: Mode, late: number) {
  const at = cells(settle(p.w, p.h));
  c.imageSmoothingEnabled = true;
  c.imageSmoothingQuality = "high";
  c.globalCompositeOperation = "source-over";
  c.globalAlpha = 1;
  if (mode === "plain") return c.drawImage(p.src, 0, 0);
  const top = level(looks, 40);
  if (mode === "eyes") {
    // Start from the shape of attention, fill it with the clear design, then slide the blurred one behind it.
    c.clearRect(0, 0, p.w, p.h);
    c.drawImage(
      veil(looks, at, [0, 0, 0], (v) => ease(0.1, 0.55, v / top)),
      0,
      0,
      p.w,
      p.h,
    );
    c.globalCompositeOperation = "source-in";
    c.drawImage(p.src, 0, 0);
    c.globalCompositeOperation = "destination-over";
    c.drawImage(p.soft, 0, 0);
    c.globalCompositeOperation = "source-over";
    return;
  }
  c.drawImage(p.src, 0, 0);
  c.fillStyle = "rgba(255,255,255,0.45)";
  c.fillRect(0, 0, p.w, p.h);
  c.globalCompositeOperation = "multiply";
  const color = EARLY.map((v, i) => v + (LATER[i] - v) * late);
  c.drawImage(
    veil(looks, at, color, (v) => 0.95 * ease(0.05, 0.8, v / top)),
    0,
    0,
    p.w,
    p.h,
  );
  c.globalCompositeOperation = "source-over";
}

/** The most-looked-at fifth of a design: the model's guess in coral, real eyes in blue, dark where they agree. */
export function overlap(el: HTMLCanvasElement, model: Looks, real: Looks, [gx, gy, gw, gh]: number[]) {
  const k = 6;
  el.width = gw * k;
  el.height = gh * k;
  const c = el.getContext("2d") as CanvasRenderingContext2D;
  c.fillStyle = "#fff";
  c.fillRect(0, 0, el.width, el.height);
  const grow = (m: Looks) => {
    const cut = level(m, (gw * gh) / 5);
    // Stretch the numbers first and cut them after, so the edges come out smooth.
    const at = (y: number, x: number) => m[Math.min(gy + gh - 1, Math.max(gy, y)) * GRID + Math.min(gx + gw - 1, Math.max(gx, x))];
    return (px: number, py: number) => {
      const [x, y] = [gx + (px + 0.5) / k - 0.5, gy + (py + 0.5) / k - 0.5];
      const [x0, y0] = [Math.floor(x), Math.floor(y)];
      const [fx, fy] = [x - x0, y - y0];
      const v = (at(y0, x0) * (1 - fx) + at(y0, x0 + 1) * fx) * (1 - fy) + (at(y0 + 1, x0) * (1 - fx) + at(y0 + 1, x0 + 1) * fx) * fy;
      return ease(0.94, 1.06, v / cut);
    };
  };
  const [a, b] = [grow(model), grow(real)];
  const img = c.getImageData(0, 0, el.width, el.height);
  for (let y = 0; y < el.height; y++)
    for (let x = 0; x < el.width; x++) {
      const [p, q] = [a(x, y), b(x, y)];
      const i = (y * el.width + x) * 4;
      for (let j = 0; j < 3; j++) {
        const mixed = 255 * (1 - p * (1 - EARLY[j] / 255)) * (1 - q * (1 - LATER[j] / 255));
        img.data[i + j] = mixed + (INK[j] - mixed) * p * q;
      }
    }
  c.putImageData(img, 0, 0);
}
