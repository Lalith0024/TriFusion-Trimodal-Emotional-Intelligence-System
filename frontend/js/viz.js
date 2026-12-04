// Live readouts shared by the live session and the demo: emotion compass, three modality lanes, agreement gauge,
// verdict line and agent card, plus the face box drawn over the video. Everything animates inside the single
// loop in loop.js; DOM text is written at most 4 times a second and only when it changed.
import { EMOTIONS, COLORS, ANGLE, VALENCE, label } from './config.js';
import { $, h, announce } from './dom.js';
import { onFrame, hidpi, reducedMotion } from './loop.js';

export const MODS = ['face', 'voice', 'words'];
const NAME = { face: 'Face', voice: 'Voice', words: 'Words' };
const SOURCES = { llm: 'LLM', template: 'Template', safety: 'Safety reply' };
const WINDOW = 30;     // seconds of history in the lanes
const STEP = 0.25;     // lane sample spacing, seconds
const INK = '#16171A', MUTED = '#8A8D93', LINE = '#E4E0D7', SIGNAL = '#C2410C';

const RAD = Math.PI / 180;
const UNIT = Object.fromEntries(EMOTIONS.map((e) => [e, e in ANGLE ? [Math.cos(ANGLE[e] * RAD), -Math.sin(ANGLE[e] * RAD)] : [0, 0]]));
// Probability-weighted position on the compass, in units of the radius (neutral pulls to the centre).
function compassPoint(p) {
  let x = 0, y = 0;
  for (const e of EMOTIONS) { const w = p[e] || 0; x += w * UNIT[e][0]; y += w * UNIT[e][1]; }
  return [x, y];
}
const ease = (dt, tau) => (reducedMotion.matches ? 1 : 1 - Math.exp(-dt / tau));
const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };
const pct = (c) => `${Math.round(c * 100)}%`;

export function agreementWord(a) { return a == null ? '–' : a >= 0.7 ? 'Agree' : a >= 0.3 ? 'Mixed' : 'Disagree'; }

// The headline sentence. Its wording follows the agreement score (the same number the gauge shows), so the two
// can never contradict each other; the top labels only name the signals when the score is in the disagree band.
export function verdictFor(st, agree, fusedDominant) {
  const on = MODS.filter((m) => st[m].available && st[m].dominant);
  if (!on.length) return null;
  const read = (m) => (m === 'words' ? 'read' : 'reads'), says = (m) => (m === 'words' ? 'say' : 'says');
  if (on.length === 1) return `Your ${on[0]} ${read(on[0])} ${st[on[0]].dominant}.`;
  const names = on.length === 3 ? 'Face, voice and words' : `${NAME[on[0]]} and ${on[1]}`;
  if (agree == null) return `Comparing your ${on.join(', ').replace(/, ([^,]*)$/, ' and $1')}…`;
  // the pair furthest apart in valence tells the story best
  let best = null;
  for (let i = 0; i < on.length; i++) for (let j = i + 1; j < on.length; j++) {
    const a = st[on[i]], b = st[on[j]], gap = Math.abs(VALENCE[a.dominant] - VALENCE[b.dominant]);
    if (a.dominant !== b.dominant && (!best || gap > best.gap)) best = { gap, a: on[i], b: on[j] };
  }
  if (agree >= 0.7) return `${names} agree${fusedDominant ? `: ${fusedDominant}` : ''}.`;
  if (!best) { // same top label everywhere, but the readings still differ in strength
    const d = st[on[0]].dominant;
    return agree >= 0.3 ? `Partly in step: all lean ${d}, with differences.` : `All lean ${d}, but the readings differ a lot.`;
  }
  const leans = (m) => (m === 'words' ? 'lean' : 'leans');
  if (agree >= 0.3) return `Mixed signals: your ${best.a} ${leans(best.a)} ${st[best.a].dominant}, your ${best.b} ${leans(best.b)} ${st[best.b].dominant}.`;
  return `Your ${best.a} ${says(best.a)} ${st[best.a].dominant}, your ${best.b} ${says(best.b)} ${st[best.b].dominant}.`;
}

export class Readouts {
  constructor(root) {
    this.el = {
      verdict: $('[data-r="verdict"]', root), now: $('[data-r="now"]', root),
      nowMain: $('[data-r="now-main"]', root), nowEmo: $('[data-r="now-emo"]', root), nowConf: $('[data-r="now-conf"]', root),
      gaugeNeedle: $('[data-r="needle"]', root), gaugeVal: $('[data-r="agree-val"]', root), gaugeWord: $('[data-r="agree-word"]', root), gauge: $('[data-r="gauge"]', root),
      agent: $('[data-r="agent"]', root), agentMsg: $('[data-r="agent-msg"]', root), agentSrc: $('[data-r="agent-src"]', root),
      why: $('[data-r="why"]', root), trace: $('[data-r="trace"]', root), heard: $('[data-r="heard"]', root),
    };
    this.lanes = Object.fromEntries(MODS.map((m) => {
      const r = $(`[data-lane="${m}"]`, root);
      return [m, { row: r, val: $('.lane__val', r), tag: $('.lane__tag', r) }];
    }));
    // "Right now" rows: value text plus a confidence bar that glides every frame.
    this.now = Object.fromEntries(MODS.map((m) => {
      const r = $(`[data-now="${m}"]`, root);
      return [m, { row: r, val: $('.nm__v', r), bar: $('.nm__bar i', r), shown: 0, set: -1, emo: '' }];
    }));
    this.compass = hidpi($('[data-r="compass"]', root));
    this.laneCv = hidpi($('[data-r="lanes"]', root));
    this.clock = () => performance.now() / 1000;
    this.reset();
  }

  setClock(fn) { this.clock = fn; this.hist = null; }

  reset() {
    this.st = Object.fromEntries(MODS.map((m) => [m, { available: false, dominant: null, confidence: 0, probabilities: null, status: 'Not started', scripted: false }]));
    this.fused = null; this.score = null; this.agree = null;
    this.dot = Object.fromEntries([...MODS, 'fused'].map((m) => [m, { x: 0, y: 0, a: 0, trail: [] }]));
    this.needle = 0.5; this.needleShown = null; this.hist = null; this.lastT = null; this.textAt = 0; this.announced = '';
    this.idle = 'Waiting for the first reading.';
    this.clearAgent();
    setText(this.el.heard, '–');
    this.compass.dirty = this.laneCv.dirty = true;
    this.flushText(true);
  }

  // m: face | voice | words. r: { available, dominant, confidence, probabilities, status, scripted }
  setModality(m, r) { Object.assign(this.st[m], r); }
  setIdle(text) { this.idle = text; }

  // fusion from a tick: { fused_probabilities, dominant_emotion, incongruence_score }
  setFusion(f) {
    this.fused = f && f.dominant_emotion ? f : null;
    this.score = f ? f.incongruence_score : null;
    this.agree = this.score == null ? null : 1 - this.score;
  }

  setAgent(a, scripted = false) {
    if (!a || !a.message) return;
    if (a.message !== this.msgKey) {
      this.msgKey = a.message;
      setText(this.el.agentMsg, a.message);
      this.el.agent.dataset.state = this.el.agent.dataset.state === 'a' ? 'b' : 'a'; // restarts the fade-in
    }
    setText(this.el.agentSrc, (scripted ? 'Scripted · ' : '') + SOURCES[a.source] + (a.escalated ? ' · escalated' : ''));
    const key = a.trace.join('\n');
    if (key !== this.traceKey) {
      this.traceKey = key;
      this.el.trace.replaceChildren(...a.trace.map((line) => h('li', { text: line })));
      this.el.why.hidden = !a.trace.length;
    }
  }

  clearAgent() {
    this.msgKey = this.traceKey = '';
    setText(this.el.agentMsg, 'The agent replies once two signals are in.'); setText(this.el.agentSrc, '');
    this.el.agent.dataset.state = 'idle'; this.el.trace.replaceChildren(); this.el.why.open = false; this.el.why.hidden = true;
  }

  setHeard(text) { setText(this.el.heard, text ? (text.length > 120 ? '…' + text.slice(-120) : text) : '–'); }

  start() { this.stop(); this.off = onFrame((now) => this.frame(now)); }
  stop() { this.off?.(); this.off = null; }

  frame(now) {
    const dt = this.prevNow ? Math.min(0.1, (now - this.prevNow) / 1000) : 0;
    this.prevNow = now;
    const t = this.clock();
    this.sample(t);
    // dots ease toward their targets; the needle eases toward the agreement value
    for (const m of [...MODS, 'fused']) {
      const s = m === 'fused' ? (this.fused ? { available: true, probabilities: this.fused.fused_probabilities } : null) : this.st[m];
      const d = this.dot[m], on = !!(s && s.available && s.probabilities);
      if (on) {
        const [tx, ty] = compassPoint(s.probabilities), k = d.a < 0.05 ? 1 : ease(dt, 0.35);
        d.x += (tx - d.x) * k; d.y += (ty - d.y) * k;
        if (!d.trail.length || Math.hypot(d.trail[d.trail.length - 1][0] - d.x, d.trail[d.trail.length - 1][1] - d.y) > 0.01) {
          d.trail.push([d.x, d.y]); if (d.trail.length > 28) d.trail.shift();
        }
      }
      d.a += ((on ? 1 : 0) - d.a) * ease(dt, 0.25);
    }
    if (this.agree != null) this.needle += (this.agree - this.needle) * ease(dt, 0.4);
    for (const m of MODS) {
      const s = this.st[m], n = this.now[m], target = s.available && s.dominant ? s.confidence : 0;
      n.shown += (target - n.shown) * ease(dt, 0.18);
      const w = Math.round(n.shown * 200) / 200;
      if (w !== n.set) { n.set = w; n.bar.style.transform = `scaleX(${w})`; }
    }
    this.drawCompass();
    this.drawLanes(t);
    const angle = this.agree == null ? null : Math.round((this.needle - 0.5) * 1800) / 10;
    if (angle !== this.needleShown) { this.needleShown = angle; this.el.gaugeNeedle.style.transform = `rotate(${angle ?? 0}deg)`; }
    if (now - this.textAt > 250) { this.textAt = now; this.flushText(); }
  }

  // DOM text, throttled to 4 Hz by the caller. Widths are fixed in CSS so text changes never move layout.
  flushText(force = false) {
    const fs = this.st.face;
    this.faceLabel = fs.available && fs.dominant ? { text: `${label(fs.dominant)} ${pct(fs.confidence)}`, e: fs.dominant } : null;
    for (const m of MODS) {
      const s = this.st[m], L = this.lanes[m], on = s.available && s.dominant;
      setText(L.val, on ? `${label(s.dominant)} ${pct(s.confidence)}` : s.status);
      if ((L.row.dataset.emotion || '') !== (on ? s.dominant : '')) L.row.dataset.emotion = on ? s.dominant : '';
      L.row.classList.toggle('is-off', !on);
      setText(L.tag, s.scripted ? 'Scripted' : '');
    }
    const v = verdictFor(this.st, this.agree, this.fused ? this.fused.dominant_emotion : null);
    this.flushNow();
    setText(this.el.gaugeVal, this.agree == null ? '' : this.agree.toFixed(2));
    setText(this.el.gaugeWord, this.agree == null ? 'Needs two signals' : agreementWord(this.agree));
    this.el.gauge.classList.toggle('is-off', this.agree == null);
    if (this.el.gauge.dataset.zone !== agreementWord(this.agree)) this.el.gauge.dataset.zone = agreementWord(this.agree);
    // screen readers: only when the sentence itself changes, at most every 6 s
    const now = performance.now();
    if (!force && v && v !== this.announced && now - (this.announcedAt || 0) > 6000) { this.announced = v; this.announcedAt = now; announce(v); }
  }

  // The compact "Right now" card: the combined emotion, a short agreement state and one row per signal.
  flushNow() {
    const on = MODS.filter((m) => this.st[m].available && this.st[m].dominant);
    const zone = this.agree == null ? '' : agreementWord(this.agree);
    const state = !on.length ? 'Waiting' : on.length === 1 ? 'One signal' : this.agree == null ? 'Comparing…'
      : `${{ Agree: 'In sync', Mixed: 'Mixed', Disagree: 'Split' }[zone]} · ${this.agree.toFixed(2)}`;
    setText(this.el.verdict, state);
    if (this.el.now.dataset.zone !== zone) this.el.now.dataset.zone = zone;
    // headline: the fused reading, or the only signal there is
    const main = this.fused ? { e: this.fused.dominant_emotion, c: this.fused.confidence } : on.length === 1 ? { e: this.st[on[0]].dominant, c: this.st[on[0]].confidence } : null;
    const emo = main ? main.e : '';
    if ((this.el.nowMain.dataset.emotion || '') !== emo) {
      this.el.nowMain.dataset.emotion = emo;
      this.el.nowMain.dataset.flip = this.el.nowMain.dataset.flip === 'a' ? 'b' : 'a'; // replays the pop
    }
    this.el.nowMain.classList.toggle('is-off', !main);
    setText(this.el.nowEmo, main ? label(main.e) : on.length ? '…' : '–');
    setText(this.el.nowConf, main && Number.isFinite(main.c) && main.c > 0 ? pct(main.c) : '');
    for (const m of MODS) {
      const s = this.st[m], n = this.now[m], ok = s.available && s.dominant;
      setText(n.val, ok ? label(s.dominant) : s.status);
      n.row.classList.toggle('is-off', !ok);
      const e = ok ? s.dominant : '';
      if (n.emo !== e) {
        n.emo = e; n.row.dataset.emotion = e;
        if (e) n.row.dataset.flip = n.row.dataset.flip === 'a' ? 'b' : 'a';
      }
    }
  }

  // ---- lanes: emotion ribbons per signal, thickness = confidence, plus the agreement line ----
  sample(t) {
    if (!this.hist || t < this.lastT - 0.5) { this.hist = { face: [], voice: [], words: [], agree: [] }; this.lastT = null; this.laneCv.dirty = true; }
    if (this.lastT !== null && t - this.lastT < STEP) return;
    this.lastT = t;
    for (const m of MODS) {
      const s = this.st[m], arr = this.hist[m];
      arr.push({ t, e: s.available ? s.dominant : null, c: s.available ? s.confidence : 0 });
      while (arr.length && arr[0].t < t - WINDOW - 1) arr.shift();
    }
    const a = this.hist.agree;
    a.push({ t, v: this.agree });
    while (a.length && a[0].t < t - WINDOW - 1) a.shift();
    this.laneCv.dirty = true;
  }

  drawLanes(t) {
    const cv = this.laneCv;
    if (!cv.w || (!cv.dirty && this.lastDrawT === t)) return;
    this.lastDrawT = t; cv.dirty = false;
    const c = cv.begin(), W = cv.w, laneH = 40, gap = 8, x = (tt) => W - ((t - tt) / WINDOW) * W;
    MODS.forEach((m, i) => {
      const y0 = i * (laneH + gap), mid = y0 + laneH / 2, arr = this.hist[m];
      c.fillStyle = LINE; c.fillRect(0, mid - 0.5, W, 1);
      let run = [];
      const flush = () => {
        if (run.length) {
          c.fillStyle = COLORS[run[0].e];
          c.beginPath();
          run.forEach((p, k) => { const hh = 3 + p.c * (laneH / 2 - 4); k ? c.lineTo(x(p.t), mid - hh) : c.moveTo(x(p.t), mid - hh); });
          const last = run[run.length - 1], end = Math.min(W, x(last.t) + (W / WINDOW) * STEP);
          c.lineTo(end, mid - 3 - last.c * (laneH / 2 - 4)); c.lineTo(end, mid + 3 + last.c * (laneH / 2 - 4));
          for (let k = run.length - 1; k >= 0; k--) c.lineTo(x(run[k].t), mid + 3 + run[k].c * (laneH / 2 - 4));
          c.closePath(); c.fill();
        }
        run = [];
      };
      for (const p of arr) { if (!p.e || (run.length && run[0].e !== p.e)) flush(); if (p.e) run.push(p); }
      flush();
    });
    // agreement: a line, with the low-agreement stretches marked underneath
    const y0 = 3 * (laneH + gap), ah = laneH, y = (v) => y0 + ah - 2 - v * (ah - 4);
    c.fillStyle = LINE; c.fillRect(0, y0 + ah - 0.5, W, 1);
    c.fillStyle = 'rgba(194,65,12,.14)';
    for (const p of this.hist.agree) if (p.v != null && p.v < 0.3) c.fillRect(x(p.t), y0, (W / WINDOW) * STEP + 0.6, ah);
    c.strokeStyle = INK; c.lineWidth = 1.5; c.lineJoin = 'round';
    c.beginPath();
    let pen = false;
    for (const p of this.hist.agree) {
      if (p.v == null) { pen = false; continue; }
      pen ? c.lineTo(x(p.t), y(p.v)) : c.moveTo(x(p.t), y(p.v)); pen = true;
    }
    c.stroke();
  }

  // ---- compass: 7 emotions around the circle, neutral in the middle, one dot per signal ----
  drawCompass() {
    const cv = this.compass;
    if (!cv.w) return;
    const c = cv.begin(), W = cv.w, H = cv.h, cx = W / 2, cy = H / 2, R = Math.max(30, Math.min(W / 2 - 60, H / 2 - 24));
    c.strokeStyle = LINE; c.lineWidth = 1;
    for (const f of [1, 0.5]) { c.beginPath(); c.arc(cx, cy, R * f, 0, Math.PI * 2); c.stroke(); }
    c.font = '500 10.5px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'; c.textBaseline = 'middle';
    const lead = this.fused ? this.fused.dominant_emotion : null;
    for (const e of Object.keys(ANGLE)) {
      const [ux, uy] = UNIT[e];
      c.fillStyle = COLORS[e]; c.beginPath(); c.arc(cx + ux * R, cy + uy * R, 3, 0, Math.PI * 2); c.fill();
            // labels sit outside the ring (dots stay inside it), anchored away from the centre; the padding in R keeps them on the canvas
      c.textAlign = ux > 0.3 ? 'left' : ux < -0.3 ? 'right' : 'center';
      c.fillStyle = e === lead ? INK : MUTED; c.fillText(label(e), cx + ux * (R + 14), cy + uy * (R + 14));
    }
    c.textAlign = 'center'; c.fillStyle = lead === 'neutral' ? INK : MUTED; c.fillText('Neutral', cx, cy + R * 0.5 + 10);
    c.fillStyle = COLORS.neutral; c.beginPath(); c.arc(cx, cy, 2.5, 0, Math.PI * 2); c.fill();

    const P = (d) => [cx + d.x * R, cy + d.y * R];
    const live = MODS.filter((m) => this.dot[m].a > 0.05);
    // the triangle between the signals: the bigger it is, the more they disagree
    if (live.length > 1) {
      c.globalAlpha = Math.min(...live.map((m) => this.dot[m].a));
      c.fillStyle = this.agree != null && this.agree < 0.3 ? 'rgba(194,65,12,.16)' : 'rgba(22,23,26,.06)';
      c.strokeStyle = this.agree != null && this.agree < 0.3 ? SIGNAL : 'rgba(22,23,26,.35)';
      c.lineWidth = 1; c.setLineDash([3, 3]);
      c.beginPath(); live.forEach((m, i) => { const [px, py] = P(this.dot[m]); i ? c.lineTo(px, py) : c.moveTo(px, py); }); c.closePath();
      c.fill(); c.stroke(); c.setLineDash([]); c.globalAlpha = 1;
    }
    for (const m of MODS) {
      const d = this.dot[m], s = this.st[m];
      if (d.a < 0.02) continue;
      const col = s.dominant ? COLORS[s.dominant] : COLORS.neutral;
      // fading trail
      c.strokeStyle = col; c.lineWidth = 2; c.lineCap = 'round';
      for (let i = 1; i < d.trail.length; i++) {
        c.globalAlpha = d.a * (i / d.trail.length) * 0.45;
        c.beginPath(); c.moveTo(cx + d.trail[i - 1][0] * R, cy + d.trail[i - 1][1] * R); c.lineTo(cx + d.trail[i][0] * R, cy + d.trail[i][1] * R); c.stroke();
      }
      c.globalAlpha = d.a;
      const [px, py] = P(d);
      c.fillStyle = col; c.beginPath(); c.arc(px, py, 10, 0, Math.PI * 2); c.fill();
      c.strokeStyle = '#fff'; c.lineWidth = 2; c.stroke();
      c.fillStyle = '#fff'; c.font = '700 10px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
      c.fillText(NAME[m][0], px, py + 0.5);
      c.globalAlpha = 1;
    }
    const f = this.dot.fused;
    if (f.a > 0.05) {
      const [px, py] = P(f);
      c.globalAlpha = f.a; c.strokeStyle = INK; c.lineWidth = 2;
      c.beginPath(); c.arc(px, py, 16, 0, Math.PI * 2); c.stroke(); c.globalAlpha = 1;
    }
  }
}

// ---- face box over the video ----
export class Overlay {
  // label(): the face text to draw, taken from the readouts so the badge and the Face lane always match
  constructor(canvas, label) { this.cv = hidpi(canvas); this.label = label; this.box = null; this.shown = null; this.alpha = 0; this.lastLabel = ''; }
  // fit: 'cover' | 'contain' (must match the video's object-fit); mirror: the preview is flipped
  configure({ fit, mirror }) { this.fit = fit; this.mirror = mirror; this.clear(); }
  clear() { this.target = null; this.shown = null; this.alpha = 0; this.sampleFace = null; this.cv.dirty = true; this.dirty = true; }
  update(r) {
    if (r.faceDetected && r.box) this.target = { ...r.box, fw: r.frameWidth, fh: r.frameHeight };
    else if (this.target) this.target = { ...this.target, gone: true };
    this.dirty = true;
  }
  // scripted sample (no camera): a drawn face whose mouth follows the valence
  sample(probabilities) { this.sampleFace = { probabilities }; this.dirty = true; }

  draw(dt) {
    const cv = this.cv;
    if (!cv.w) return;
    const T = this.target;
    const want = T && !T.gone ? 1 : 0;
    const settling = Math.abs(want - this.alpha) > 0.01;
    const L = this.label ? this.label() : null, lkey = L ? L.text : '';
    if (lkey !== this.lastLabel) { this.lastLabel = lkey; this.dirty = true; }
    if (!this.dirty && !settling && !cv.dirty && !this.moving) return;
    cv.dirty = false; this.dirty = false;
    const c = cv.begin(), W = cv.w, H = cv.h;
    if (this.sampleFace) return this.drawSample(c, W, H, L);
    this.alpha += (want - this.alpha) * ease(dt, 0.15);
    if (!T || this.alpha < 0.02) { this.moving = false; return; }
    const s = this.fit === 'contain' ? Math.min(W / T.fw, H / T.fh) : Math.max(W / T.fw, H / T.fh);
    const ox = (W - T.fw * s) / 2, oy = (H - T.fh * s) / 2, w = T.w * s, hh = T.h * s;
    const x = this.mirror ? W - (T.x * s + ox) - w : T.x * s + ox, y = T.y * s + oy;
    const sh = this.shown;
    if (!sh) this.shown = { x, y, w, h: hh };
    else { const k = ease(dt, 0.08); sh.x += (x - sh.x) * k; sh.y += (y - sh.y) * k; sh.w += (w - sh.w) * k; sh.h += (hh - sh.h) * k; }
    const b = this.shown;
    this.moving = Math.abs(b.x - x) + Math.abs(b.y - y) + Math.abs(b.w - w) > 0.5;
    this.bracket(c, b.x, b.y, b.w, b.h, L ? L.text : 'Reading…', L ? L.e : null);
  }

  bracket(c, x, y, w, hh, text, e) {
    c.globalAlpha = this.sampleFace ? 1 : this.alpha;
    const k = Math.min(w, hh) * 0.22;
    c.strokeStyle = '#fff'; c.lineWidth = 2.5; c.lineCap = 'square';
    c.beginPath();
    c.moveTo(x, y + k); c.lineTo(x, y); c.lineTo(x + k, y);
    c.moveTo(x + w - k, y); c.lineTo(x + w, y); c.lineTo(x + w, y + k);
    c.moveTo(x + w, y + hh - k); c.lineTo(x + w, y + hh); c.lineTo(x + w - k, y + hh);
    c.moveTo(x + k, y + hh); c.lineTo(x, y + hh); c.lineTo(x, y + hh - k);
    c.stroke();
    c.font = '600 14px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'; c.textBaseline = 'middle'; c.textAlign = 'left';
    const tw = c.measureText(text).width + 34, ty = y - 36 < 56 ? y + hh + 8 : y - 36; // below the box when it would meet the HUD
    c.fillStyle = 'rgba(15,16,18,.88)'; c.beginPath(); c.roundRect(x, ty, tw, 28, 6); c.fill();
    c.fillStyle = e ? COLORS[e] : '#9BA1A6'; c.beginPath(); c.arc(x + 14, ty + 14, 5, 0, Math.PI * 2); c.fill();
    c.fillStyle = '#fff'; c.fillText(text, x + 25, ty + 14.5);
    c.globalAlpha = 1;
  }

  drawSample(c, W, H, L) {
    const f = this.sampleFace, cx = W / 2, cy = H * 0.55, R = Math.min(W, H) * 0.26;
    const val = EMOTIONS.reduce((s, e) => s + (f.probabilities[e] || 0) * VALENCE[e], 0);
    c.strokeStyle = '#6B7076'; c.fillStyle = '#6B7076'; c.lineWidth = 2; c.lineCap = 'round';
    c.beginPath(); c.ellipse(cx, cy, R * 0.86, R, 0, 0, Math.PI * 2); c.stroke();
    for (const dx of [-0.34, 0.34]) { c.beginPath(); c.arc(cx + dx * R, cy - 0.18 * R, R * 0.06, 0, Math.PI * 2); c.fill(); }
    c.beginPath(); c.moveTo(cx - 0.36 * R, cy + 0.38 * R); c.quadraticCurveTo(cx, cy + 0.38 * R + val * 0.4 * R, cx + 0.36 * R, cy + 0.38 * R); c.stroke();
    this.bracket(c, cx - R * 1.05, cy - R * 1.2, R * 2.1, R * 2.4, L ? L.text : 'Reading…', L ? L.e : null);
  }
}
