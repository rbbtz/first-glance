import { describe, expect, it } from "vitest";
import { type Box, cells, GRID, inside, level, maskOf, settle, stops, unpack, verdict, where } from "../src/eyes";
import proof from "../src/proof.json";
import samples from "../src/samples.json";

const full: [number, number, number, number] = [0, 0, GRID, GRID];
/** A map with all its looks around a few points. */
function bumps(...at: [number, number, number][]) {
  const m = new Float32Array(GRID * GRID);
  for (let r = 0; r < GRID; r++) for (let c = 0; c < GRID; c++) for (const [x, y, w] of at) m[r * GRID + c] += w * Math.exp(-((c - x) ** 2 + (r - y) ** 2) / 8);
  const t = m.reduce((a, b) => a + b, 0);
  return m.map((v) => v / t);
}

describe("fitting a design", () => {
  it("centers wide and tall designs the way the training script does", () => {
    expect(settle(1280, 800)).toEqual([0, 54, 288, 180]);
    expect(settle(780, 1600)).toEqual([74, 0, 140, 288]);
    expect(maskOf(cells(settle(1000, 1000))).reduce((a, b) => a + b, 0)).toBe(GRID * GRID);
  });
});

describe("measuring a box", () => {
  const map = bumps([18, 18, 1], [54, 54, 1]);
  it("finds half the looks in the half that holds one of two spots", () => {
    const r = inside(map, full, { x: 0, y: 0, w: 1, h: 0.5 });
    expect(r.looks).toBeCloseTo(0.5, 2);
    expect(r.area).toBe(0.5);
  });
  it("counts everything once when boxes tile the design", () => {
    const tiles: Box[] = [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => ({ x: i / 3, y: j / 3, w: 1 / 3, h: 1 / 3 })));
    expect(tiles.reduce((s, b) => s + inside(map, full, b).looks, 0)).toBeCloseTo(1, 4);
  });
  it("puts the result in plain words", () => {
    expect(verdict(0.6, 0.2)).toBe("It pulls 3 times its share for its size.");
    expect(verdict(0.2, 0.2)).toContain("about what its size");
    expect(verdict(0.001, 0.2)).toContain("Almost nobody");
    expect(verdict(0.05, 0.2)).toContain("less than");
  });
});

describe("the likely order", () => {
  it("starts with the strongest early spot and never repeats a place", () => {
    const s = stops(bumps([10, 10, 3], [60, 12, 2]), bumps([10, 10, 1], [60, 12, 1], [30, 60, 2]), full);
    expect(s.slice(0, 3).map((q) => where(q.x, q.y))).toEqual(["Top left", "Top right", "Bottom center"]);
    expect(s.map((q) => q.first).slice(0, 3)).toEqual([true, true, false]);
    for (const [i, a] of s.entries()) for (const b of s.slice(i + 1)) expect(Math.hypot(a.x - b.x, a.y - b.y)).toBeGreaterThan(0.08);
  });
});

describe("the data in the page", () => {
  it("has two maps for each sample that add up to 1", () => {
    for (const s of Object.values(samples)) for (const m of s) expect(unpack(m).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 4);
  });
  it("shows examples whose stated match is the real one", () => {
    for (const e of proof.examples) {
      const [x, y, w, h] = e.box;
      const pick = (m: Float32Array) => Array.from({ length: w * h }, (_, i) => m[(y + Math.floor(i / w)) * GRID + x + (i % w)]);
      const [a, b] = [pick(unpack(e.model)), pick(unpack(e.real))];
      const mean = (v: number[]) => v.reduce((s, q) => s + q, 0) / v.length;
      const [ma, mb] = [mean(a), mean(b)];
      const top = a.reduce((s, v, i) => s + (v - ma) * (b[i] - mb), 0);
      const r = top / Math.sqrt(a.reduce((s, v) => s + (v - ma) ** 2, 0) * b.reduce((s, v) => s + (v - mb) ** 2, 0));
      expect(Math.abs(r - e.match)).toBeLessThan(0.015);
    }
  });
  it("beats the simple rival on every measure and never beats perfect", () => {
    const { model, usual, perfect } = proof.score;
    for (const k of ["match1", "match3", "held1", "held3", "hit1", "hit3"] as const) {
      expect(model[k]).toBeGreaterThan(usual[k]);
      expect(model[k]).toBeLessThan(perfect[k]);
    }
  });
  it("cuts off the right share of a map", () => {
    const m = bumps([30, 30, 1]);
    const cut = level(m, 500);
    expect(m.filter((v) => v > cut).length).toBeLessThanOrEqual(500);
  });
});
