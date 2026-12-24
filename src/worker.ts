import wasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import * as ort from "onnxruntime-web/wasm";
import { GRID, SIZE } from "./eyes";

/** Runs the model away from the page, so the page never freezes. The page passes the model's address as this worker's name. */
export type Ask = { id: number; pixels: Uint8ClampedArray; mask: Float32Array };
export type Answer = { id: number; one?: Float32Array; three?: Float32Array; ms?: number };

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm: new URL(wasm, self.location.href).href };
let model: Promise<ort.InferenceSession> | undefined;

self.onmessage = async ({ data }: MessageEvent<Ask>) => {
  try {
    model ??= ort.InferenceSession.create(self.name, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    const net = await model;
    const n = SIZE * SIZE;
    const image = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) image[c * n + i] = data.pixels[i * 4 + c] / 255;
    const start = performance.now();
    const out = await net.run({ image: new ort.Tensor("float32", image, [1, 3, SIZE, SIZE]), mask: new ort.Tensor("float32", data.mask, [1, 1, GRID, GRID]) });
    const looks = out.map.data as Float32Array;
    const cell = GRID * GRID;
    self.postMessage({ id: data.id, one: looks.slice(0, cell), three: looks.slice(cell), ms: performance.now() - start } satisfies Answer);
  } catch (e) {
    console.warn(e);
    model = undefined;
    self.postMessage({ id: data.id } satisfies Answer);
  }
};
