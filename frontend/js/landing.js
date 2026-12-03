// Landing page: the hero compass drifts between a few example readings so the idea is visible at a glance.
// Dots move by transform; the triangle between them follows. Static under prefers-reduced-motion.
import { ANGLE } from './config.js';
import { $ } from './dom.js';
import { onFrame, reducedMotion } from './loop.js';

const CX = 160, CY = 150, R = 112, HOLD = 3.4, MOVE = 1.3;
const at = (e, f) => (e === 'neutral' ? [CX, CY] : [CX + Math.cos((ANGLE[e] * Math.PI) / 180) * R * f, CY - Math.sin((ANGLE[e] * Math.PI) / 180) * R * f]);
// [face, voice, words] as [emotion, distance from the centre], the sentence, and whether they disagree
const SCENES = [
  [[['happy', 0.8], ['sad', 0.7], ['happy', 0.55]], '“Your face says happy, your voice says sad.”', true],
  [[['happy', 0.22], ['calm', 0.2], ['neutral', 0]], '“Face, voice and words agree: neutral.”', false],
  [[['surprised', 0.72], ['fearful', 0.55], ['surprised', 0.5]], '“Mixed signals: your face leans surprised.”', false],
  [[['sad', 0.55], ['sad', 0.7], ['happy', 0.72]], '“Your words say happy, your voice says sad.”', true],
].map(([dots, text, split]) => ({ pts: dots.map(([e, f]) => at(e, f)), emos: dots.map(([e]) => e), text, split }));

const svgEl = $('#hero-compass'), tri = $('#ha-tri'), quote = $('#ha-quote');
const dots = ['#ha-f', '#ha-v', '#ha-w'].map((q) => $(q));
let off = null, t0 = 0, shown = -1;

const ease = (x) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2);

function scene(i) {
  const s = SCENES[i];
  dots.forEach((d, k) => d.setAttribute('data-emotion', s.emos[k] === 'neutral' ? 'neutral' : s.emos[k]));
  svgEl.classList.toggle('is-split', s.split);
  quote.textContent = s.text;
  quote.dataset.k = quote.dataset.k === 'a' ? 'b' : 'a'; // restarts the fade
}

function place(pts) {
  pts.forEach(([x, y], k) => { dots[k].style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`; });
  tri.setAttribute('points', pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' '));
  svgEl.classList.add('ready');
}

function frame(now) {
  const t = Math.max(0, (now - t0) / 1000), cycle = HOLD + MOVE, i = Math.floor(t / cycle) % SCENES.length, local = t % cycle;
  const from = SCENES[i], to = SCENES[(i + 1) % SCENES.length];
  const k = local < HOLD ? 0 : ease((local - HOLD) / MOVE);
  const target = k > 0.5 ? (i + 1) % SCENES.length : i;
  if (target !== shown) { shown = target; scene(target); }
  const wob = Math.sin(t * 1.3);
  place(from.pts.map(([x, y], d) => [x + (to.pts[d][0] - x) * k + wob * (d - 1) * 1.5, y + (to.pts[d][1] - y) * k + Math.cos(t * 1.1 + d) * 1.5]));
}

export function enter() {
  leave();
  shown = -1;
  if (reducedMotion.matches) { scene(0); shown = 0; place(SCENES[0].pts); return; }
  t0 = performance.now();
  off = onFrame(frame);
}
export function leave() { off?.(); off = null; }
