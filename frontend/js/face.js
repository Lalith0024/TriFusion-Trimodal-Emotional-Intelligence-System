// In-browser face pipeline: MediaPipe face detector -> square crop -> EfficientNet-B0 (ONNX).
// Video frames never leave this file; only probabilities are reported.
import { EMOTIONS, WASM, fetchPinned, dominant, clamp01 } from './config.js';
import { probe, logFace } from './debug.js';

const rel = (p) => new URL(p, import.meta.url).href;

// Every tunable of the face pipeline lives here.
export const FACE_CONFIG = {
  modelUrl: rel('../models/face_emotion.onnx'),
  inputName: 'input',
  outputName: 'logits',
  inputSize: 224,
  labels: ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised'], // model output order
  boxSide: 'max',                    // which detector-box side sets the square: 'max' | 'w' | 'h'
  // Crop calibrated on RAVDESS video (4 actors, 624 frames, tuned on 2, checked on 2 unseen): a tight, slightly raised
  // crop matches FER2013's framing. Balanced accuracy 0.41 -> 0.53, sad recall 0.11 -> 0.53, no sad read as happy.
  cropPadding: -0.10,                // margin on each side of the square, as a fraction of that side (negative = tighter)
  cropOffsetX: 0,                    // shift of the crop centre, as a fraction of the crop side (+ = right in the unmirrored frame)
  cropOffsetY: -0.05,                // (+ = down)
  trainResolution: null,             // e.g. 48: area-average the crop down to 48x48 first, then upscale to inputSize
  grayscale: true,                   // FER2013 is grayscale: luminance replicated to 3 channels
  mean: [0.485, 0.456, 0.406],       // ImageNet
  std: [0.229, 0.224, 0.225],
  flipTTA: false,                    // average with a horizontally flipped pass (2x cost)
  detectFps: 15,                     // face box refresh
  minFps: 5, maxFps: 8,              // emotion inference, adaptive between these
  emaSeconds: 0.6,                   // plain EMA time constant for display (no hysteresis)
  detectorMinConfidence: 0.5,
  detectorModelUrl: rel('../vendor/mediapipe/blaze_face_short_range.tflite'),
  detectorLoaderUrl: rel('../vendor/mediapipe/vision_wasm_internal.js'),
  minFaceArea: 0.03,                 // face box area / frame area below this -> "Move closer"
  minBrightness: 0.22,               // mean luminance (0-1) below this -> "More light"
  useWorker: true,
};

// Square crop for a detector box {originX, originY, width, height} in a W x H frame, kept inside the frame.
export function cropFor(b, W, H, c = FACE_CONFIG) {
  const base = c.boxSide === 'w' ? b.width : c.boxSide === 'h' ? b.height : Math.max(b.width, b.height);
  const s = Math.round(Math.min(Math.max(8, base * (1 + 2 * c.cropPadding)), W, H));
  const fit = (centre, limit) => Math.round(Math.min(Math.max(centre - s / 2, 0), limit - s));
  return { s, x: fit(b.originX + b.width / 2 + c.cropOffsetX * s, W), y: fit(b.originY + b.height / 2 + c.cropOffsetY * s, H) };
}

export function toUnified(probs7, labels = FACE_CONFIG.labels) {
  const out = Object.fromEntries(EMOTIONS.map((e) => [e, 0])); // calm stays 0: not a FER2013 class
  labels.forEach((name, i) => { out[name] = probs7[i]; });
  return out;
}

// Emotion model runner: a module worker when possible, main thread otherwise.
async function createRunner(config) {
  if (config.useWorker && typeof Worker === 'function' && typeof OffscreenCanvas === 'function' && typeof createImageBitmap === 'function') {
    try {
      const worker = new Worker(rel('./face-worker.js'), { type: 'module' });
      const pending = new Map();
      let seq = 0;
      await new Promise((resolve, reject) => {
        worker.onerror = () => reject(new Error('worker failed'));
        worker.onmessage = ({ data }) => (data.type === 'ready' ? resolve() : reject(new Error(data.message)));
        worker.postMessage({ type: 'init', config });
      });
      worker.onmessage = ({ data }) => {
        const p = pending.get(data.id);
        pending.delete(data.id);
        if (p) data.type === 'result' ? p.resolve(data.result) : p.reject(new Error(data.message));
      };
      return {
        kind: 'worker',
        async infer(source, crop) {
          const bitmap = crop ? await createImageBitmap(source, crop.x, crop.y, crop.s, crop.s) : await createImageBitmap(source);
          return new Promise((resolve, reject) => {
            const id = ++seq;
            pending.set(id, { resolve, reject });
            worker.postMessage({ type: 'infer', id, bitmap }, [bitmap]);
          });
        },
        close() { worker.terminate(); },
      };
    } catch { /* fall through to the main thread */ }
  }
  const core = await import('./face-core.js');
  await core.init(config);
  return { kind: 'main', infer: core.infer, close() {} };
}

// @mediapipe/tasks-vision 1.2.3 keeps a usage logger (task.o.m) that POSTs to odml.pa.googleapis.com every 60 s
// and on close(). The CSP blocks it, which only produced console errors; here the queue is dropped instead of sent.
// The property names are from the pinned minified bundle, so every step is checked and a mismatch is a no-op.
function muteTelemetry(task) {
  const log = task && task.o && task.o.m;
  if (!log || typeof log.flush !== 'function' || !Array.isArray(log.i)) return;
  if (log.h !== undefined) { clearInterval(log.h); log.h = undefined; }
  log.flush = (ok) => { log.i = []; if (typeof ok === 'function') ok(); };
}

// The MediaPipe wasm prints its own "INFO: ..." start-up lines through console.error. While the detector is
// created, lines starting with "INFO:" are sent to console.info instead; everything else passes through untouched.
async function quietInfo(fn) {
  const err = console.error;
  console.error = (...a) => (typeof a[0] === 'string' && a[0].startsWith('INFO:') ? console.info(...a) : err.apply(console, a));
  try { return await fn(); } finally { console.error = err; }
}

// Events per second over a rolling ~1 s window, written to probe.perf (detectFps / inferFps).
function rate(self, kind, now) {
  const k = `_${kind}`, w = (self[k] ||= { n: 0, since: now });
  w.n++;
  if (now - w.since >= 1000) {
    probe.perf[`${kind}Fps`] = Math.round((w.n * 10000) / (now - w.since)) / 10;
    probe.perf.inferMs = Math.round(self.inferMs); probe.perf.detectMs = Math.round((self.detectMs || 0) * 10) / 10;
    w.n = 0; w.since = now;
  }
}

export class FacePipeline {
  constructor(video, onResult, config = FACE_CONFIG) {
    Object.assign(this, { video, onResult, config, running: false, busy: false, ema: null, emaAt: 0, lastDetect: 0, lastInfer: 0, inferMs: 120, brightness: null });
  }

  // onStep(step, state): step 'detector' | 'model', state 'done'. Lets the UI show what is still loading.
  async load(onStep = () => {}) {
    probe.face.status = 'loading';
    try { await this.loadAll(onStep); probe.face.status = 'ready'; } catch (e) { probe.face.status = 'error'; throw e; }
  }

  async loadAll(onStep) {
    const c = this.config;
    const model = createRunner(c).then((r) => { onStep('model', 'done'); return r; });
    try {
      const [{ FaceDetector }, wasm] = await Promise.all([import('../vendor/mediapipe/vision_bundle.mjs'), fetchPinned(WASM.mediapipe)]);
      this.wasmUrl = URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' }));
      this.detector = await quietInfo(() => FaceDetector.createFromOptions(
        { wasmLoaderPath: c.detectorLoaderUrl, wasmBinaryPath: this.wasmUrl },
        { baseOptions: { modelAssetPath: c.detectorModelUrl, delegate: 'CPU' }, runningMode: 'VIDEO', minDetectionConfidence: c.detectorMinConfidence },
      ));
      muteTelemetry(this.detector);
      onStep('detector', 'done');
    } catch (e) {
      model.then((r) => r.close(), () => {});
      throw e;
    }
    this.runner = await model;
    if (this.stopped) { this.stop(); return; } // the view was left while loading: release everything
    activeRunner = this.runner;
  }

  start() {
    this.running = true; probe.face.status = 'running';
    const v = this.video;
    const loop = () => {
      if (!this.running) return;
      this.frame(performance.now());
      if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(loop); else requestAnimationFrame(loop);
    };
    loop();
  }

  stop() {
    this.running = false; this.stopped = true; probe.face.status = 'idle';
    if (activeRunner === this.runner) activeRunner = null;
    this.runner?.close();
    this.detector?.close();
    if (this.wasmUrl) URL.revokeObjectURL(this.wasmUrl);
    this.runner = this.detector = this.wasmUrl = null;
  }

  frame(now) {
    const c = this.config, v = this.video;
    if (!v.videoWidth || v.readyState < 2 || now - this.lastDetect < 1000 / c.detectFps) return;
    this.lastDetect = now; this.frameAt = now;
    let best = null;
    const found = this.detector.detectForVideo(v, now).detections;
    this.detectMs = performance.now() - now;
    rate(this, 'detect', now);
    for (const d of found) {
      const b = d.boundingBox;
      if (b && (!best || b.width * b.height > best.box.width * best.box.height)) best = { box: b, score: d.categories?.[0]?.score ?? 0 };
    }
    if (!best) {
      if (now - this.emaAt > 1000) this.ema = this.raw = null; // face gone: do not carry an old reading over
      this.emit({ faceDetected: false, hint: 'No face', box: null, raw: null, probabilities: null, quality: 0 });
      return;
    }
    const b = best.box, W = v.videoWidth, H = v.videoHeight;
    const box = { x: b.originX, y: b.originY, w: b.width, h: b.height };
    this.face = { box, score: best.score, area: (b.width * b.height) / (W * H) };
    this.emit(this.snapshot());

    // Emotion inference: adaptive 5-8 fps, never overlapping.
    const gap = Math.min(1000 / c.minFps, Math.max(1000 / c.maxFps, this.inferMs * 1.5));
    if (this.busy || now - this.lastInfer < gap) return;
    this.busy = true; this.lastInfer = now;
    this.runner.infer(v, cropFor(b, W, H, c)).then((r) => {
      if (!this.running) return;
      this.inferMs = r.ms; this.brightness = r.brightness; this.raw = r.probs; this.frameAt = now;
      rate(this, 'infer', performance.now());
      const probs = toUnified(r.probs, c.labels), t = performance.now();
      const a = this.ema ? 1 - Math.exp(-(t - this.emaAt) / (c.emaSeconds * 1000)) : 1;
      this.ema = this.ema ? Object.fromEntries(EMOTIONS.map((e) => [e, this.ema[e] + a * (probs[e] - this.ema[e])])) : probs;
      this.emaAt = t;
      this.emit(this.snapshot());
    }).catch(() => {}).finally(() => { this.busy = false; });
  }

  snapshot() {
    const c = this.config, f = this.face;
    const dark = this.brightness != null && this.brightness < c.minBrightness;
    const small = f.area < c.minFaceArea;
    const quality = clamp01(f.score) * clamp01(f.area / (c.minFaceArea * 2)) * (this.brightness == null ? 1 : clamp01(this.brightness / (c.minBrightness * 1.5)));
    const [dom, conf] = this.ema ? dominant(this.ema) : [null, 0];
    return {
      faceDetected: true, box: f.box, probabilities: this.ema, raw: this.raw, dominant: dom, confidence: conf,
      quality, hint: small ? 'Move closer' : dark ? 'More light' : null, inferMs: this.inferMs, runner: this.runner?.kind,
    };
  }

  emit(result) {
    const W = this.video.videoWidth, H = this.video.videoHeight, b = result.box;
    if (probe.on) logFace({
      t: performance.now(), capturedAt: this.frameAt, faceDetected: result.faceDetected,
      box: b ? { x: b.x / W, y: b.y / H, w: b.w / W, h: b.h / H } : null,
      raw: result.raw ? Array.from(result.raw) : null,
      smoothed: result.probabilities || Object.fromEntries(EMOTIONS.map((e) => [e, 0])),
      quality: result.quality, inferMs: this.inferMs, detectMs: this.detectMs,
    });
    this.onResult({ ...result, frameWidth: W, frameHeight: H, capturedAt: Date.now() / 1000 });
  }
}

// Debug hook: classify an already-cropped face through the same preprocessing + model path as live frames.
let activeRunner = null, spareRunner = null;
if (probe.on) probe.face.classify = async (source) => {
  const runner = activeRunner || (spareRunner ||= await createRunner(FACE_CONFIG));
  const r = await runner.infer(source, null);
  return { labels: [...FACE_CONFIG.labels], probs: Array.from(r.probs) };
};

// ?selftest=1 : run the emotion model on two bundled FER2013 test images and report the result.
export async function selfTest() {
  const runner = await createRunner(FACE_CONFIG);
  const out = { runner: runner.kind };
  for (const name of ['happy', 'sad']) {
    const img = await createImageBitmap(await (await fetch(rel(`../models/selftest_${name}.png`))).blob());
    const r = await runner.infer(img, null);
    const sum = r.probs.reduce((a, b) => a + b, 0);
    const top = FACE_CONFIG.labels[r.probs.indexOf(Math.max(...r.probs))];
    out[name] = { top, sum: +sum.toFixed(4), ms: Math.round(r.ms), probs: Object.fromEntries(FACE_CONFIG.labels.map((l, i) => [l, +r.probs[i].toFixed(4)])) };
  }
  runner.close();
  return out;
}
