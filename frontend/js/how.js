// "How it works": the architecture diagram, built from one node/edge list in two layouts
// (wide = left to right, narrow = top to bottom). Data pulses run along the edges stage by stage
// on the shared frame loop, only while the diagram is on screen. Static under prefers-reduced-motion.
import { $, svg } from './dom.js';
import { onFrame, reducedMotion } from './loop.js';

// id, title, sub, key (f face, v voice, w words, x fused, a agreement/agent), one-line explanation,
// wide [x, y, w, h], narrow [x, y, w, h]
const N = [
  ['cam', 'Camera', 'stays in the page', 'f', 'Your webcam is read inside this page. Video is never uploaded.', [30, 64, 140, 56], [12, 48, 144, 52]],
  ['blaze', 'BlazeFace', 'finds the face', 'f', 'MediaPipe BlazeFace finds where your face is in each frame.', [210, 64, 150, 56], [12, 144, 144, 52]],
  ['eff', 'EfficientNet-B0', 'face emotion', 'f', 'Reads your expression about 6 times a second, in your browser. Only the numbers leave.', [400, 64, 160, 56], [12, 240, 144, 52]],
  ['mic', 'Microphone', '3 s clips', 'v', 'Sound is cut into 3-second clips. Silent clips are never sent.', [30, 278, 140, 56], [224, 48, 140, 52]],
  ['wav', 'Wav2Vec2', 'tone of voice', 'v', 'Wav2Vec2 hears emotion in how you sound, not in what you say.', [400, 208, 160, 56], [224, 144, 140, 52]],
  ['whi', 'Whisper', 'speech to text', 'w', 'Whisper writes down what you said. The clip is dropped once read.', [210, 344, 150, 56], [224, 240, 140, 52]],
  ['rob', 'RoBERTa', 'emotion in words', 'w', 'RoBERTa (trained on GoEmotions) reads the feeling in your words.', [400, 344, 160, 56], [224, 336, 140, 52]],
  ['fus', 'Fusion', 'reliability-weighted', 'x', 'One reading from three: each signal counts as much as it can be trusted right now.', [612, 204, 150, 64], [95, 444, 200, 56]],
  ['inc', 'Incongruence', 'do they agree?', 'a', 'Jensen–Shannon distance between the signals, weighted toward distress: how far apart they are. This drives the agreement gauge.', [806, 204, 156, 64], [95, 536, 200, 56]],
  ['gate', 'Safety gate', 'rules, no model', 'a', 'Runs first. Crisis words get fixed help resources; weak signals stay quiet.', [1014, 94, 150, 52], [120, 654, 150, 52]],
  ['plan', 'Planner', 'picks one tool', 'a', 'Chooses one small tool (breathing, grounding, reframe…). Lasting disagreement gets a gentle check-in.', [1014, 210, 150, 52], [120, 740, 150, 52]],
  ['llm', 'Groq LLM', 'writes one line', 'a', 'One Groq call writes the message. A guard rejects unsafe wording and falls back to a template.', [1014, 326, 150, 52], [120, 826, 150, 52]],
  ['out', 'Reply', 'with its trace', 'a', 'One short, calm message, with a trace of why it was chosen.', [1204, 326, 114, 52], [120, 930, 150, 52]],
];
// from, to, stage (pulse start order), side overrides [wide, narrow]: 'rl' = right → left, 'bt' = bottom → top …
const E = [
  ['cam', 'blaze', 0], ['mic', 'wav', 0], ['mic', 'whi', 0, 'rl', 'rr'],
  ['blaze', 'eff', 1], ['whi', 'rob', 1],
  ['eff', 'fus', 2], ['wav', 'fus', 2, 'rl', 'lt'], ['rob', 'fus', 2],
  ['fus', 'inc', 3], ['inc', 'gate', 4], ['gate', 'plan', 5, 'bt'], ['plan', 'llm', 6, 'bt'], ['llm', 'out', 7],
];
const L = {
  wide: { box: '0 0 1330 440', zones: ['M14 30H580V142H190V356H14Z', 'M594 30H1320V430H196V158H594Z'], zt: [[28, 50], [610, 50]], group: [996, 52, 186, 344], gt: [1089, 78], notes: [[612, 150, 'numbers only'], [236, 252, 'audio clips']], def: 'rl' },
  narrow: { box: '0 0 392 1000', zones: ['M4 20H388V120H166V312H4Z', 'M172 126H388V992H4V318H172Z'], zt: [[14, 38], [16, 340]], group: [96, 616, 198, 276], gt: [195, 640], notes: [[18, 394, 'numbers only'], [300, 128, 'clips']], def: 'bt' },
};
const STAGE = 0.46, TRAVEL = 0.8, CYCLE = 4.6, GLOW = 0.9;

const fig = $('#arch'), info = $('#dg-info'), wideMq = matchMedia('(min-width: 860px)');
let paths = [], nodes = {}, off = null, t0 = 0, visible = false, active = false, built = '';

function anchor([x, y, w, h], side) {
  return { l: [x, y + h / 2], r: [x + w, y + h / 2], t: [x + w / 2, y], b: [x + w / 2, y + h] }[side];
}
const NORMAL = { l: [-1, 0], r: [1, 0], t: [0, -1], b: [0, 1] };

function build() {
  const mode = wideMq.matches ? 'wide' : 'narrow', lay = L[mode];
  if (mode === built) return;
  built = mode;
  const k = mode === 'wide' ? 5 : 6, g = svg('svg', { viewBox: lay.box, class: `dg dg--${mode}`, role: 'group', 'aria-labelledby': 'arch-t' });
  g.append(svg('defs', null, svg('marker', { id: 'dg-ah', viewBox: '0 0 8 8', refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, svg('path', { d: 'M0 0.8L7.2 4 0 7.2z', class: 'dg-ah' }))));
  lay.zones.forEach((d, i) => g.append(svg('path', { d, class: `dg-zone${i ? ' dg-zone--srv' : ''}` })));
  ['In your browser', 'On the server'].forEach((t, i) => g.append(svg('text', { x: lay.zt[i][0], y: lay.zt[i][1], class: 'dg-zt', text: t })));
  const [gx, gy, gw, gh] = lay.group;
  g.append(svg('rect', { x: gx, y: gy, width: gw, height: gh, rx: 12, class: 'dg-group' }), svg('text', { x: lay.gt[0], y: lay.gt[1], class: 'dg-gt', text: 'LangGraph agent' }));
  lay.notes.forEach(([x, y, t]) => g.append(svg('text', { x, y, class: 'dg-note', text: t })));
  const pos = Object.fromEntries(N.map((n) => [n[0], n[mode === 'wide' ? 5 : 6]]));
  const keyOf = Object.fromEntries(N.map((n) => [n[0], n[3]]));
  paths = E.map(([a, b, stage, sw, sn]) => {
    const sides = (mode === 'wide' ? sw : sn || (sw === 'bt' ? 'bt' : null)) || lay.def;
    const p0 = anchor(pos[a], sides[0]), p1 = anchor(pos[b], sides[1]);
    const n0 = NORMAL[sides[0]], n1 = NORMAL[sides[1]];
    const reach = sides[0] === sides[1] ? 22 : Math.max(28, Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 2.4);
    const d = `M${p0}C${p0[0] + n0[0] * reach},${p0[1] + n0[1] * reach} ${p1[0] + n1[0] * reach},${p1[1] + n1[1] * reach} ${p1[0]},${p1[1] - (sides[1] === 't' ? 1 : 0)}`;
    const key = keyOf[a] === 'v' && b === 'whi' ? 'w' : keyOf[a];
    const base = svg('path', { d, class: 'dg-edge', 'marker-end': 'url(#dg-ah)' });
    const pulse = svg('path', { d, class: `dg-pulse k-${key}`, pathLength: 100 });
    g.append(base, pulse);
    return { pulse, stage, to: b, on: false };
  });
  nodes = {};
  for (const [id, title, sub, key, text] of N) {
    const [x, y, w, h] = pos[id];
    const node = svg('g', { class: `dg-node k-${key}`, tabindex: 0, 'data-id': id, 'aria-label': `${title}: ${text}` },
      svg('rect', { x: x - 4, y: y - 4, width: w + 8, height: h + 8, rx: 12, class: 'dg-halo' }),
      svg('rect', { x, y, width: w, height: h, rx: 9, class: 'dg-box' }),
      svg('rect', { x: x + 1, y: y + 12, width: 3, height: h - 24, rx: 1.5, class: 'dg-stripe' }),
      svg('text', { x: x + w / 2 + 1, y: y + h / 2 - k + 2, class: 'dg-title', text: title }),
      svg('text', { x: x + w / 2 + 1, y: y + h / 2 + k + 8, class: 'dg-sub', text: sub }));
    node.dataset.info = text;
    nodes[id] = node;
    g.append(node);
  }
  fig.replaceChildren(g);
}

function show(node) {
  const [, title] = N.find((n) => n[0] === node.dataset.id);
  info.replaceChildren(Object.assign(document.createElement('b'), { textContent: title }), ` ${node.dataset.info}`);
}
function reset() { info.textContent = info.dataset.idle; }

function frame(now) {
  const t = ((now - t0) / 1000) % CYCLE;
  for (const p of paths) {
    const local = (t - p.stage * STAGE + CYCLE) % CYCLE, k = local / TRAVEL;
    const live = k <= 1;
    // a 16-unit comet runs from the start (offset 16) to past the end (offset -100)
    if (live || p.on) p.pulse.style.strokeDashoffset = live ? (16 - k * 116).toFixed(1) : '16';
    if (live !== p.on) { p.on = live; p.pulse.classList.toggle('is-on', live); }
    const glow = local >= TRAVEL * 0.86 && local < TRAVEL * 0.86 + GLOW;
    if (glow !== p.glow) { p.glow = glow; nodes[p.to].classList.toggle('is-hot', glow); }
  }
}

function sync() {
  const run = active && visible && !reducedMotion.matches;
  if (run && !off) { t0 = performance.now(); off = onFrame(frame); }
  if (!run && off) { off(); off = null; }
  fig.classList.toggle('is-static', !run);
}

fig.addEventListener('pointerover', (e) => { const n = e.target.closest('.dg-node'); if (n) show(n); });
fig.addEventListener('pointerleave', () => { if (!fig.contains(document.activeElement)) reset(); });
fig.addEventListener('focusin', (e) => { const n = e.target.closest('.dg-node'); if (n) show(n); });
fig.addEventListener('focusout', (e) => { if (!fig.contains(e.relatedTarget)) reset(); });
new IntersectionObserver(([e]) => { visible = e.isIntersecting; sync(); }).observe(fig);
wideMq.addEventListener('change', () => { build(); sync(); });
reducedMotion.addEventListener('change', sync);

export function enter() { build(); active = true; sync(); }
export function leave() { active = false; sync(); }
