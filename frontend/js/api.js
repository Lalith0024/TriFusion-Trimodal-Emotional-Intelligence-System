// Backend client. The contract is documented in ../API_CONTRACT.md and must match this file.
// HttpBackend talks to the same-origin FastAPI server; MockBackend stands in when it is absent.
import { API_BASE, EMOTIONS, SESSION_SECONDS, clamp01, dominant } from './config.js';

export class ApiError extends Error {
  constructor(status) { super(`api ${status}`); this.status = status; } // status 0 = network failure or timeout
}

// ---- response validation: nothing from the network is trusted or rendered as HTML ----
const str = (v, max) => (typeof v === 'string' ? v.slice(0, max) : '');
const emo = (v) => (EMOTIONS.includes(v) ? v : null);
const probs = (p) => Object.fromEntries(EMOTIONS.map((e) => [e, clamp01(Number(p && p[e]))]));
const MODALITIES = ['vision', 'audio', 'text'];
const SOURCES = ['llm', 'template', 'safety'];

function modality(m) {
  if (!m || typeof m !== 'object') return null;
  const d = emo(m.dominant);
  return {
    available: m.available === true && d !== null, dominant: d, confidence: clamp01(Number(m.confidence)),
    probabilities: probs(m.probabilities), reason: str(m.reason, 40) || null, transcript: str(m.transcript, 500),
  };
}
function audioResult(j) { return { audio: modality(j && j.audio), text: modality(j && j.text) }; }
function tickResult(j) {
  const f = (j && j.fusion) || {}, a = (j && j.agent) || {};
  const score = f.incongruence_score;
  return {
    fusion: {
      dominant_emotion: emo(f.dominant_emotion), confidence: clamp01(Number(f.confidence)),
      fused_probabilities: probs(f.fused_probabilities),
      incongruence_score: typeof score === 'number' && Number.isFinite(score) ? clamp01(score) : null,
      incongruence_label: str(f.incongruence_label, 40),
      active_modalities: Array.isArray(f.active_modalities) ? f.active_modalities.filter((m) => MODALITIES.includes(m)) : [],
      modality_weights: Object.fromEntries(MODALITIES.map((m) => [m, clamp01(Number(f.modality_weights && f.modality_weights[m]))])),
    },
    agent: {
      message: str(a.message, 600), source: SOURCES.includes(a.source) ? a.source : 'template',
      trace: Array.isArray(a.trace) ? a.trace.slice(0, 12).map((t) => str(t, 240)).filter(Boolean) : [],
      escalated: a.escalated === true,
    },
    ...audioResult(j),
  };
}

async function call(path, { method = 'GET', body, type, timeout = 5000 } = {}) {
  let res;
  try {
    res = await fetch(API_BASE + path, {
      method, body, headers: type ? { 'Content-Type': type } : undefined,
      signal: AbortSignal.timeout(timeout), credentials: 'same-origin', cache: 'no-store',
    });
  } catch { throw new ApiError(0); }
  if (!res.ok) throw new ApiError(res.status);
  try { return await res.json(); } catch { throw new ApiError(0); }
}

// The static build (gh-pages branch) adds <meta name="trifusion-static">: no API there.
// Static hosting has no API: the gh-pages build (meta tag) and Streamlit's /app/static/.
const STATIC_HOST = !!document.querySelector('meta[name="trifusion-static"]') || location.pathname.includes('/app/static/');

export class HttpBackend {
  kind = 'server';
  async health() {
    // Static hosting has no API: go straight to face-only mode, no failed request.
    if (STATIC_HOST) throw new ApiError(0);
    const j = await call('/health', { timeout: 2500 });
    if (!j || j.status !== 'ok') throw new ApiError(0);
    return j;
  }
  async createSession() {
    const j = await call('/sessions', { method: 'POST', timeout: 8000 });
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(j.session_id)) throw new ApiError(0); // goes into a URL path, so it is checked
    this.id = j.session_id;
    const max = Number(j.max_seconds);
    return { session_id: this.id, max_seconds: Number.isFinite(max) ? Math.min(120, Math.max(5, max)) : SESSION_SECONDS };
  }
  async sendAudio(pcm) { // pcm: ArrayBuffer, int16 little-endian, 16 kHz mono, at most 5 s
    return audioResult(await call(`/sessions/${this.id}/audio`, { method: 'POST', body: pcm, type: 'application/octet-stream', timeout: 20000 }));
  }
  async tick(vision) {
    return tickResult(await call(`/sessions/${this.id}/tick`, { method: 'POST', body: JSON.stringify({ vision }), type: 'application/json', timeout: 4000 }));
  }
  async end() {
    if (!this.id) return null;
    return call(`/sessions/${this.id}/end`, { method: 'POST', timeout: 4000 });
  }
}

// ---- Mock ----
// mode 'sample':  scripted voice + words for the sample session and for ?mock=1 (synthetic, labelled as such in the UI).
// mode 'offline': the server is unreachable. Face-only passthrough; voice and words report reason "server_offline".
const seg = (list, t) => { let cur = list[0]; for (const s of list) if (t >= s[0]) cur = s; return cur; };
const FACE = [[0, 'neutral', 0.7], [9, 'happy', 0.8], [24, 'neutral', 0.66], [33, 'happy', 0.84]];
const VOICE = [[0, null, 0], [3, 'neutral', 0.6], [9, 'sad', 0.64], [24, 'neutral', 0.58], [33, 'happy', 0.7]];
const WORDS = [
  [0, null, 0, ''],
  [3, 'neutral', 0.62, 'Okay, so, today has been pretty normal so far.'],
  [9, 'happy', 0.76, 'Honestly I am fine, everything is going great.'],
  [24, 'neutral', 0.55, 'I guess I have been a bit tired this week.'],
  [33, 'happy', 0.8, 'But I am really looking forward to the weekend.'],
];

function shape(dom, conf, t) {
  const c = clamp01(conf + 0.04 * Math.sin(t * 1.7)), rest = 1 - c, out = {};
  for (const e of EMOTIONS) out[e] = e === dom ? c : e === 'neutral' ? rest * 0.4 : rest * (dom === 'neutral' ? 1 : 0.6) / (dom === 'neutral' ? 7 : 6);
  return out;
}
const scripted = (row, t) => (row[1]
  ? { available: true, dominant: row[1], confidence: dominant(shape(row[1], row[2], t))[1], probabilities: shape(row[1], row[2], t), reason: null, transcript: row[3] || '' }
  : { available: false, dominant: null, confidence: 0, probabilities: probs(null), reason: 'warming_up', transcript: '' });

// Scripted face for the sample session (there is no camera in that mode).
export function sampleFaceAt(t) {
  const [, dom, conf] = seg(FACE, t), p = shape(dom, conf, t);
  return { faceDetected: true, probabilities: p, dominant: dom, confidence: p[dom], quality: 0.9, hint: null, capturedAt: Date.now() / 1000 };
}

function symKL(p, q) {
  let s = 0;
  for (const e of EMOTIONS) { const a = p[e] + 1e-6, b = q[e] + 1e-6; s += (a - b) * Math.log(a / b); }
  return s / 2;
}

export class MockBackend {
  kind = 'mock';
  constructor(mode = 'sample') { this.mode = mode; this.clock = () => 0; this.audio = this.text = null; }
  async health() { return { status: 'ok', models: { vision: 'browser', audio: 'mock', text: 'mock', agent: 'mock' } }; }
  async createSession() { return { session_id: 'mock', max_seconds: SESSION_SECONDS }; }
  async sendAudio() { return this.voiceAndWords(); }
  async end() { return { summary: {} }; }

  voiceAndWords() {
    if (this.mode === 'offline') {
      const off = { available: false, dominant: null, confidence: 0, probabilities: probs(null), reason: 'server_offline', transcript: '' };
      return { audio: off, text: off };
    }
    const t = this.clock();
    return { audio: scripted(seg(VOICE, t), t), text: scripted(seg(WORDS, t), t) };
  }

  async tick(vision) {
    const { audio, text } = this.voiceAndWords();
    const parts = [];
    if (vision.face_detected && vision.probabilities) parts.push(['vision', vision.probabilities, 0.4 * (0.5 + vision.quality / 2)]);
    if (audio.available) parts.push(['audio', audio.probabilities, 0.3]);
    if (text.available) parts.push(['text', text.probabilities, 0.3]);
    const total = parts.reduce((s, p) => s + p[2], 0) || 1;
    const fused = Object.fromEntries(EMOTIONS.map((e) => [e, parts.reduce((s, p) => s + p[1][e] * p[2], 0) / total]));
    const [dom, conf] = parts.length ? dominant(fused) : [null, 0];
    let score = null;
    if (parts.length > 1) {
      let s = 0, n = 0;
      for (let i = 0; i < parts.length; i++) for (let j = i + 1; j < parts.length; j++) { s += symKL(parts[i][1], parts[j][1]); n++; }
      score = clamp01(1 - Math.exp(-(s / n) / 1.5));
    }
    const name = { vision: 'face', audio: 'voice', text: 'words' };
    const trace = [
      'perceive: ' + (parts.map((p) => `${name[p[0]]}=${dominant(p[1])[0]} (${dominant(p[1])[1].toFixed(2)})`).join(', ') || 'no signal yet'),
      score === null ? 'assess: one signal only, agreement not computed' : `assess: incongruence ${score.toFixed(2)}`,
      'safety gate: no crisis language detected',
    ];
    let message;
    if (this.mode === 'offline') message = 'This hosted version reads your face only. Voice, words and the wellness agent run in the full app (see the GitHub README).';
    else if (!parts.length) message = 'I cannot see a face yet. Move into the frame when you are ready.';
    else if (score === null) message = 'Reading your face. Say a few words so your voice and speech can join in.';
    else if (score >= 0.6) message = 'Your words sound more upbeat than your voice does. That happens a lot. No need to explain it; a slow breath might help.';
    else if (score >= 0.3) message = 'Your signals are a little mixed right now. That is common and there is nothing to fix.';
    else if (dom === 'happy') message = 'Face, voice and words all read as upbeat. Keep going.';
    else message = 'Everything reads steady so far. Keep talking naturally.';
    trace.push(`respond: template (${this.mode === 'offline' ? 'offline' : 'mock'} backend, no LLM call)`);
    return tickResult({
      fusion: {
        dominant_emotion: dom, confidence: conf, fused_probabilities: fused, incongruence_score: score,
        incongruence_label: score === null ? 'INSUFFICIENT DATA' : score >= 0.7 ? 'HIGH DISAGREEMENT' : score >= 0.3 ? 'MODERATE' : 'CONGRUENT',
        active_modalities: parts.map((p) => p[0]), modality_weights: Object.fromEntries(parts.map((p) => [p[0], p[2] / total])),
      },
      agent: { message, source: 'template', trace, escalated: false },
      audio, text,
    });
  }
}
