// Demo view: plays media/demo-*.mp4 through the real in-browser face pipeline (same model, same readouts as live).
// media/timeline.json lists the expression expected in each part of the clip; the scrubber shows it next to
// what the model actually saw. Voice and words are not in the clip; an opt-in scripted track (MockBackend,
// labelled "Scripted" everywhere) shows how agreement works. Nothing in this view calls the server.
import { EMOTIONS, COLORS, label, fmtTime, TICK_MS } from './config.js';
import { $, h } from './dom.js';
import { FacePipeline } from './face.js';
import { MockBackend } from './api.js';
import { setPhase } from './debug.js';
import { onFrame, hidpi } from './loop.js';
import { el, readouts, overlay, setMode, hud, panel, step, run, halt, setText } from './studio.js';

const MEDIA = new URL('../media/', import.meta.url).href;
const SRC = { hd: `${MEDIA}demo-1080.mp4`, uhd: `${MEDIA}demo-2160.mp4` };
const BUCKET = 0.25; // seconds per "model saw" cell
const ALIAS = { surprise: 'surprised', fear: 'fearful', disgust: 'disgusted', happiness: 'happy', joy: 'happy', sadness: 'sad', anger: 'angry', contempt: 'disgusted' };
const ui = {
  video: el.demoVideo, play: $('#demo-play'), slow: $('#demo-slow'), loop: $('#demo-loop'), time: $('#demo-time'), uhd: $('#demo-4k'), scrub: $('#scrub'), jumps: $('#demo-jumps'),
  exp: $('#exp-val'), pred: $('#pred-val'), match: $('#match'), script: $('#demo-script'), score: $('#demo-score'),
};
const scrubEl = $('#scrub-cv'), scrubCv = hidpi(scrubEl);
const OFF = { available: false, dominant: null, confidence: 0, probabilities: null, status: 'Not in this clip', scripted: false };

let loopSeg = null, playT = 0, lastNow = 0, token = 0, pipe = null, segs = [], cells = null, latest = null, mock = null, mockTimer = 0, offScrub = null, scrubKey = '', scrubDirty = true, ready = false;

// ---- timeline.json: accepts a list, or { segments | timeline | events | expressions: [...] } ----
const emo = (v) => { const s = String(v || '').toLowerCase().trim(); const e = ALIAS[s] || s; return EMOTIONS.includes(e) ? e : null; };
const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : null);
function parseTimeline(j) {
  const list = Array.isArray(j) ? j : j && (j.segments || j.timeline || j.events || j.expressions || j.clips);
  if (!Array.isArray(list)) return [];
  return list.slice(0, 200).map((s) => ({
    start: num(s.start ?? s.t ?? s.from ?? s.start_s ?? s.begin ?? s.t0),
    end: num(s.end ?? s.to ?? s.end_s ?? s.stop ?? s.t1),
    e: emo(s.expected ?? s.emotion ?? s.label ?? s.expression),
    note: typeof (s.note ?? s.title ?? s.caption) === 'string' ? String(s.note ?? s.title ?? s.caption).slice(0, 80) : '',
  })).filter((s) => s.start !== null && s.e).sort((a, b) => a.start - b.start)
    .map((s, i, arr) => ({ ...s, end: s.end ?? (arr[i + 1] ? arr[i + 1].start : Infinity) }));
}
const expectedAt = (t) => segs.find((s) => t >= s.start && t < s.end) || null;

function missing() {
  setPhase('idle');
  hud(null);
  el.demoVideo.hidden = true;
  ui.play.disabled = true;
  panel({
    title: 'The demo video is not here yet',
    text: 'The recorded demo clip has not been added to this build. You can still try TriFusion live with your webcam, or play a short scripted sample that shows every readout.',
    actions: [{ label: 'Try it live', primary: true, href: '#/live' }, { label: 'Play the scripted sample', href: '#/live/sample' }],
  });
  setText(el.sub, 'The demo clip is missing from this build.');
}

function wantUhd() { return ui.uhd.getAttribute('aria-pressed') === 'true'; }

async function boot(my) {
  const head = await fetch(SRC.hd, { method: 'HEAD', cache: 'no-cache' }).catch(() => null);
  if (my !== token) return;
  if (!head || !head.ok) return missing();
  el.demoVideo.hidden = false;
  ui.video.poster = `${MEDIA}demo-poster.jpg`;
  ui.video.loop = true;
  ui.video.src = wantUhd() ? SRC.uhd : SRC.hd;
  panel({
    title: 'Loading the face model',
    text: 'The same model as the live session runs on this clip, in your browser.',
    steps: [
      { key: 'video', label: 'Demo clip', size: wantUhd() ? '2160p' : '1080p' },
      { key: 'detector', label: 'Face detector (BlazeFace)', size: '15 MB runtime, first visit' },
      { key: 'model', label: 'Emotion model (EfficientNet-B0)', size: '9 MB + 15 MB runtime' },
    ],
  });
  fetch(`${MEDIA}timeline.json`, { cache: 'no-cache' }).then((r) => (r.ok ? r.json() : null)).then((j) => {
    if (my !== token) return;
    segs = parseTimeline(j);
    renderJumps();
  }).catch(() => {});
  const canPlay = new Promise((res) => { if (ui.video.readyState >= 2) res(); else ui.video.addEventListener('loadeddata', res, { once: true }); })
    .then(() => step('video', 'done', 'ready'));
  pipe = new FacePipeline(ui.video, onFace);
  try {
    await Promise.all([pipe.load((k, s) => step(k, s, 'ready')), canPlay]);
  } catch {
    if (my !== token) return;
    panel({ title: 'The face model did not load', text: 'Check your connection and try again.', actions: [{ label: 'Try again', primary: true, onClick: () => enter() }, { label: 'Try it live', href: '#/live' }], focus: true });
    return;
  }
  if (my !== token) { pipe?.stop(); return; }
  ready = true;
  panel(null);
  hud({ label: 'Real face model', badge: '', timer: false, end: false });
  setText(el.sub, 'A recorded clip, read live by the same face model the live session uses. Scrub or jump to any expression.');
  pipe.start();
  ui.play.disabled = false;
  ui.video.play().catch(() => {}); // muted, so autoplay is allowed
  setPhase('demo');
}

function onFace(r) {
  overlay.update(r);
  latest = r;
  const ok = r.faceDetected && r.probabilities;
  readouts.setModality('face', { available: !!ok, dominant: ok ? r.dominant : null, confidence: ok ? r.confidence : 0, probabilities: ok ? r.probabilities : null, status: r.faceDetected ? 'Warming up' : 'No face in view', scripted: false });
  if (ok && cells && !ui.video.seeking) {
    const i = Math.floor(ui.video.currentTime / BUCKET);
    if (i >= 0 && i < cells.length && cells[i] !== EMOTIONS.indexOf(r.dominant) + 1) { cells[i] = EMOTIONS.indexOf(r.dominant) + 1; scrubDirty = true; }
  }
}

// ---- scripted voice + words (opt-in, labelled) ----
function setScript(on) {
  ui.script.setAttribute('aria-checked', String(on));
  clearInterval(mockTimer); mock = null;
  readouts.setModality('voice', OFF); readouts.setModality('words', OFF); readouts.setFusion(null); readouts.clearAgent(); readouts.setHeard('');
  if (!on) { setText(el.note, ''); return; }
  setText(el.note, 'Voice and words are scripted, not taken from the clip. The face reading is real.');
  mock = new MockBackend('sample');
  const t0 = performance.now(); // the script is 45 s long and the clip loops, so it runs on its own clock (from 0:06, where voice and words have started)
  mock.clock = () => (6 + (performance.now() - t0) / 1000) % 45;
  mockTimer = setInterval(async () => {
    if (!mock || ui.video.paused) return;
    const f = latest, seen = !!(f && f.faceDetected && f.probabilities), m = mock;
    const r = await m.tick({ probabilities: seen ? f.probabilities : null, confidence: seen ? f.confidence : 0, quality: seen ? f.quality : 0, face_detected: seen, captured_at: Date.now() / 1000 });
    if (m !== mock) return;
    for (const [k, v] of [['voice', r.audio], ['words', r.text]]) readouts.setModality(k, { available: v.available, dominant: v.dominant, confidence: v.confidence, probabilities: v.available ? v.probabilities : null, status: 'Warming up', scripted: true });
    readouts.setFusion(r.fusion); readouts.setAgent(r.agent, true); readouts.setHeard(r.text.transcript);
  }, TICK_MS);
}

// ---- controls ----
function renderJumps() {
  ui.jumps.replaceChildren(...segs.filter((s) => s.e).map((s) => {
    const b = h('button', { class: 'chip', type: 'button', 'data-emotion': s.e, title: s.note || null, text: `${label(s.e)} · ${fmtTime(s.start)}` });
    b.addEventListener('click', () => { if (loopSeg) loopSeg = s; seek(s.start + 0.05); if (ui.video.paused) ui.video.play().catch(() => {}); });
    return b;
  }));
  scrubDirty = true;
}
function seek(t) {
  const d = ui.video.duration;
  if (!Number.isFinite(d)) return;
  ui.video.currentTime = Math.min(Math.max(0, t), d - 0.05);
}
ui.play.addEventListener('click', () => { if (!ready) return; ui.video.paused ? ui.video.play().catch(() => {}) : ui.video.pause(); });
ui.uhd.addEventListener('click', () => {
  const on = !wantUhd();
  ui.uhd.setAttribute('aria-pressed', String(on));
  if (!ui.video.src) return;
  const t = ui.video.currentTime, playing = !ui.video.paused;
  ui.video.src = on ? SRC.uhd : SRC.hd;
  ui.video.addEventListener('loadedmetadata', () => { ui.video.currentTime = t; if (playing) ui.video.play().catch(() => {}); }, { once: true });
});
ui.slow.addEventListener('click', () => {
  const on = ui.slow.getAttribute('aria-pressed') !== 'true';
  ui.slow.setAttribute('aria-pressed', String(on));
  ui.video.playbackRate = on ? 0.5 : 1;
});
// "Loop this one": repeat the expected segment that was on screen when it was pressed
ui.loop.addEventListener('click', () => {
  const seg = ui.loop.getAttribute('aria-pressed') === 'true' ? null : expectedAt(ui.video.currentTime);
  loopSeg = seg;
  ui.loop.setAttribute('aria-pressed', String(!!seg));
});
ui.script.addEventListener('click', () => setScript(ui.script.getAttribute('aria-checked') !== 'true'));
for (const ev of ['play', 'pause']) ui.video.addEventListener(ev, () => { ui.play.toggleAttribute('data-playing', !ui.video.paused); ui.play.setAttribute('aria-label', ui.video.paused ? 'Play' : 'Pause'); });
ui.video.addEventListener('loadedmetadata', () => {
  const n = Math.ceil(ui.video.duration / BUCKET);
  if (Number.isFinite(n) && (!cells || cells.length !== n)) cells = new Uint8Array(n);
  ui.scrub.setAttribute('aria-valuemax', String(Math.round(ui.video.duration)));
});
ui.video.addEventListener('error', () => {
  if (!ui.video.getAttribute('src')) return;
  if (ui.video.src === SRC.uhd) { ui.uhd.setAttribute('aria-pressed', 'false'); ui.video.src = SRC.hd; return; } // no 4K file: fall back
  if (el.root.hidden || el.stage.dataset.mode !== 'demo') return;
  token++; pipe?.stop(); pipe = null; missing();
});

function scrubTo(clientX) {
  const r = scrubEl.getBoundingClientRect();
  seek(((clientX - r.left) / r.width) * ui.video.duration);
}
ui.scrub.addEventListener('pointerdown', (e) => {
  if (!ready) return;
  ui.scrub.setPointerCapture(e.pointerId);
  scrubTo(e.clientX);
  const move = (ev) => scrubTo(ev.clientX);
  ui.scrub.addEventListener('pointermove', move);
  ui.scrub.addEventListener('pointerup', () => ui.scrub.removeEventListener('pointermove', move), { once: true });
});
ui.scrub.addEventListener('keydown', (e) => {
  const d = { ArrowLeft: -2, ArrowRight: 2, PageDown: -10, PageUp: 10 }[e.key];
  if (d) seek(ui.video.currentTime + d);
  else if (e.key === 'Home') seek(0);
  else if (e.key === 'End') seek(ui.video.duration);
  else if (e.key === ' ') ui.play.click();
  else return;
  e.preventDefault();
});

// ---- per frame: time, expected vs model, scrubber ----
function frame(now) {
  const v = ui.video, t = v.currentTime, d = v.duration;
  // lanes run on play time: they pause with the video and keep scrolling across loops and seeks
  if (lastNow && !v.paused && !v.seeking) playT += Math.min(0.1, (now - lastNow) / 1000);
  lastNow = now;
  if (loopSeg && ready && (t >= Math.min(loopSeg.end, v.duration - 0.1) || t < loopSeg.start - 0.3)) seek(loopSeg.start + 0.02);
  if (!Number.isFinite(d) || !ready) return;
  const exp = expectedAt(t), f = latest && latest.faceDetected ? readouts.faceLabel : null; // same reading as the badge and the Face lane
  const key = `${Math.floor(t * 20)}|${scrubCv.w}|${exp ? exp.e : ''}|${f ? f.text : ''}`;
  if (key === scrubKey && !scrubCv.dirty && !scrubDirty) return;
  scrubKey = key; scrubDirty = false;
  setText(ui.time, `${fmtTime(t)} / ${fmtTime(d)}`);
  ui.scrub.setAttribute('aria-valuenow', String(Math.round(t)));
  ui.scrub.setAttribute('aria-valuetext', `${fmtTime(t)}${exp ? `, expected ${exp.e}` : ''}`);
  setText(ui.exp, exp ? label(exp.e) : '–');
  setText(ui.pred, f ? f.text : latest && !latest.faceDetected ? 'No face' : '–');
  const m = exp && f ? (exp.e === f.e ? 'yes' : 'no') : '';
  if (ui.match.dataset.match !== m) { ui.match.dataset.match = m; setText(ui.match, m === 'yes' ? 'Match' : m === 'no' ? 'Differs' : ''); }
  for (const b of ui.jumps.children) { const cur = String(!!exp && b.textContent.endsWith(fmtTime(exp.start))); if (b.getAttribute('aria-current') !== cur) b.setAttribute('aria-current', cur); }
  drawScrub(t, d);
  // running score over what the model has watched so far
  if (segs.length && cells) {
    let seen = 0, hit = 0;
    for (let i = 0; i < cells.length; i++) if (cells[i]) { const s = expectedAt(i * BUCKET + BUCKET / 2); if (s) { seen++; if (EMOTIONS[cells[i] - 1] === s.e) hit++; } }
    setText(ui.score, seen >= 8 ? `Model matched the expected expression ${Math.round((hit / seen) * 100)}% of the ${Math.round(seen * BUCKET)} s it has watched` : '');
  }
}
function drawScrub(t, d) {
  const cv = scrubCv;
  if (!cv.w) return;
  cv.dirty = false;
  const c = cv.begin(), W = cv.w, x = (s) => (Math.min(s, d) / d) * W, rowH = 22, y2 = 28;
  c.fillStyle = '#F1EEE7'; c.fillRect(0, 0, W, rowH); c.fillRect(0, y2, W, rowH);
  for (const s of segs) { c.fillStyle = COLORS[s.e]; c.fillRect(x(s.start), 0, Math.max(1, x(s.end) - x(s.start) - 1), rowH); }
  if (cells) {
    const cw = (BUCKET / d) * W;
    let i = 0;
    while (i < cells.length) {
      if (!cells[i]) { i++; continue; }
      let j = i; while (j < cells.length && cells[j] === cells[i]) j++;
      c.fillStyle = COLORS[EMOTIONS[cells[i] - 1]]; c.fillRect(i * cw, y2, (j - i) * cw + 0.5, rowH);
      i = j;
    }
  }
  c.fillStyle = '#16171A'; c.fillRect(Math.round(x(t)) - 1, 0, 2, y2 + rowH);
}

export function enter() {
  leave();
  const my = ++token;
  setMode('demo');
  readouts.reset();
  playT = 0; lastNow = 0;
  readouts.setClock(() => playT);
  readouts.setIdle('Starting the clip…');
  readouts.setModality('voice', OFF); readouts.setModality('words', OFF);
  ui.uhd.setAttribute('aria-pressed', String(innerWidth >= 1440 && matchMedia('(pointer: fine)').matches));
  ui.script.setAttribute('aria-checked', 'false');
  loopSeg = null; ui.loop.setAttribute('aria-pressed', 'false'); ui.slow.setAttribute('aria-pressed', 'false'); ui.video.playbackRate = 1;
  ui.play.disabled = true;
  setText(el.sub, 'A recorded clip, read live by the real face model.');
  setText(ui.score, '');
  run();
  offScrub = onFrame(frame);
  boot(my);
}
export function leave() {
  token++;
  ready = false;
  clearInterval(mockTimer); mock = null;
  pipe?.stop(); pipe = null; latest = null; cells = null; segs = []; scrubKey = ''; scrubDirty = true;
  offScrub?.(); offScrub = null;
  halt();
  overlay.clear();
  const v = ui.video;
  v.pause();
  if (v.getAttribute('src')) { v.removeAttribute('src'); v.load(); }
  ui.jumps.replaceChildren();
  setPhase('idle');
}
