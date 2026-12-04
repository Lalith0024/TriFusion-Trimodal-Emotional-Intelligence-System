// Shared constants. No secrets live in the frontend.
export const EMOTIONS = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'surprised', 'disgusted', 'calm'];
export const VALENCE = { neutral: 0, happy: 1, sad: -0.8, angry: -0.8, fearful: -0.7, surprised: 0.2, disgusted: -0.7, calm: 0.4 };
// One colour per emotion (kept in step with the [data-emotion] rules in css/app.css).
export const COLORS = { neutral: '#8C9096', happy: '#E3A92B', surprised: '#E8743B', angry: '#C73A3A', fearful: '#8B6CC7', disgusted: '#6E9A3C', sad: '#3F78C0', calm: '#2FA393' };
// Emotion compass: roughly a valence (x) / arousal (y) circumplex, spread out so the labels never collide.
// Degrees, 0 = right, counter-clockwise. Neutral is the centre.
export const ANGLE = { happy: 25, surprised: 80, fearful: 130, angry: 172, disgusted: 214, sad: 262, calm: 322 };

// Relative to the app's folder, so it works at / and when mounted under a path (Streamlit: /trifusion/).
export const API_BASE = new URL('../api/v1', import.meta.url).href.replace(/\/$/, '');
export const SESSION_SECONDS = 45;
export const TICK_MS = 500;          // vision tick to the backend, ~2 per second
export const AUDIO_CLIP_S = 3;       // seconds of audio per upload
export const AUDIO_RATE = 16000;
export const SILENCE_RMS = 0.008;    // below this a clip is not uploaded
export const SAMPLE_SPEED = 3;       // the scripted sample plays 45 s in 15 s
export const HISTORY_MAX = 20;

const params = new URLSearchParams(location.search);
export const FLAGS = { mock: params.get('mock') === '1', selftest: params.get('selftest') === '1', debug: params.get('debug') === '1', autostart: params.get('autostart') === '1' };

const rel = (p) => new URL(p, import.meta.url).href;
// The two big .wasm runtimes are not committed (see vendor/README.md). They are loaded from
// vendor/ when present (run vendor/fetch-wasm.sh), otherwise from a version-pinned CDN URL.
// Either way the bytes must match the SHA-256 below or the browser refuses them.
export const WASM = {
  mediapipe: {
    local: rel('../vendor/mediapipe/vision_wasm_internal.wasm'),
    cdn: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm/vision_wasm_internal.wasm',
    integrity: 'sha256-IlvAbA9Rqc8x/qDp4LAkPp4B+17zMswaf6Zlbb39qr8=',
  },
  ort: {
    local: rel('../vendor/ort/ort-wasm-simd-threaded.wasm'),
    cdn: 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm',
    integrity: 'sha256-S4hMIDsPpI0Fe+MzLGVRP/hao8W93WlGrMD6t+zaAB0=',
  },
};

export async function fetchPinned({ local, cdn, integrity }) {
  for (const url of [local, cdn]) {
    try {
      const r = await fetch(url, { integrity, credentials: 'omit' });
      if (r.ok) return await r.arrayBuffer();
    } catch { /* try the next source */ }
  }
  throw new Error('runtime download failed');
}

export const label = (e) => (EMOTIONS.includes(e) ? e[0].toUpperCase() + e.slice(1) : '–');
export const clamp01 = (n) => (Number.isFinite(n) ? Math.min(1, Math.max(0, n)) : 0);
export const fmtTime = (s) => { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
export function dominant(probs) {
  let best = 'neutral', p = -1;
  for (const e of EMOTIONS) if ((probs[e] ?? 0) > p) { p = probs[e] ?? 0; best = e; }
  return [best, Math.max(0, p)];
}
