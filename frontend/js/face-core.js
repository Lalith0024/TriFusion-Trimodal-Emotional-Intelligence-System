// Emotion model: preprocessing + ONNX Runtime Web (plain wasm, single thread).
// Runs inside face-worker.js, or on the main thread when workers are unavailable.
import * as ort from '../vendor/ort/ort.wasm.min.mjs';
import { WASM, fetchPinned } from './config.js';

let cfg, session, canvas, ctx, mid, tiny;
const make = (n) => (typeof OffscreenCanvas === 'function' ? new OffscreenCanvas(n, n) : Object.assign(document.createElement('canvas'), { width: n, height: n }));
const K = 4; // oversampling factor for the area-average downscale

export async function init(config) {
  cfg = config;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = { mjs: new URL('../vendor/ort/ort-wasm-simd-threaded.mjs', import.meta.url).href };
  ort.env.wasm.wasmBinary = await fetchPinned(WASM.ort);
  session = await ort.InferenceSession.create(cfg.modelUrl, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const n = cfg.inputSize;
  canvas = make(n);
  ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  await run(new Float32Array(3 * n * n)); // warm-up so the first real frame is fast
}

async function run(chw) {
  const n = cfg.inputSize;
  const out = await session.run({ [cfg.inputName]: new ort.Tensor('float32', chw, [1, 3, n, n]) });
  const logits = out[cfg.outputName].data;
  let max = -Infinity, sum = 0;
  for (const v of logits) if (v > max) max = v;
  const probs = Array.from(logits, (v) => { const e = Math.exp(v - max); sum += e; return e; });
  return probs.map((p) => p / sum);
}

// source: ImageBitmap | HTMLVideoElement | HTMLImageElement; crop: {x, y, s} square in source pixels, or null for the whole source.
export async function infer(source, crop) {
  const n = cfg.inputSize, t0 = performance.now();
  const paint = (c, size) => (crop ? c.drawImage(source, crop.x, crop.y, crop.s, crop.s, 0, 0, size, size) : c.drawImage(source, 0, 0, size, size));
  const tr = cfg.trainResolution;
  if (!tr) paint(ctx, n);
  else {
    // Mimic the training data: area-average down to tr x tr (FER2013 is 48 px), then upscale to the model input.
    if (!mid || mid.width !== tr * K) {
      mid = make(tr * K); tiny = make(tr);
      mid.c = mid.getContext('2d', { willReadFrequently: true }); mid.c.imageSmoothingQuality = 'high';
      tiny.c = tiny.getContext('2d');
    }
    paint(mid.c, tr * K);
    const src = mid.c.getImageData(0, 0, tr * K, tr * K).data, out = tiny.c.createImageData(tr, tr);
    for (let y = 0; y < tr; y++) for (let x = 0; x < tr; x++) for (let ch = 0; ch < 4; ch++) {
      let s = 0;
      for (let dy = 0; dy < K; dy++) for (let dx = 0; dx < K; dx++) s += src[((y * K + dy) * tr * K + x * K + dx) * 4 + ch];
      out.data[(y * tr + x) * 4 + ch] = s / (K * K);
    }
    tiny.c.putImageData(out, 0, 0);
    ctx.drawImage(tiny, 0, 0, n, n);
  }
  const px = ctx.getImageData(0, 0, n, n).data, area = n * n;
  const chw = new Float32Array(3 * area), [mr, mg, mb] = cfg.mean, [sr, sg, sb] = cfg.std;
  let lum = 0;
  for (let i = 0, p = 0; i < area; i++, p += 4) {
    let r = px[p] / 255, g = px[p + 1] / 255, b = px[p + 2] / 255;
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    lum += y;
    if (cfg.grayscale) r = g = b = y;
    chw[i] = (r - mr) / sr; chw[area + i] = (g - mg) / sg; chw[2 * area + i] = (b - mb) / sb;
  }
  let probs = await run(chw);
  if (cfg.flipTTA) {
    const flipped = new Float32Array(chw.length);
    for (let c = 0; c < 3; c++) for (let yy = 0; yy < n; yy++) {
      const o = c * area + yy * n;
      for (let x = 0; x < n; x++) flipped[o + x] = chw[o + n - 1 - x];
    }
    const p2 = await run(flipped);
    probs = probs.map((p, i) => (p + p2[i]) / 2);
  }
  return { probs, brightness: lum / area, ms: performance.now() - t0 };
}
