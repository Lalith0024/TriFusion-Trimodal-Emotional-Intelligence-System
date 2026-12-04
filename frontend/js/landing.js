// Landing page: a short looping example of what TriFusion does. Three signals read one moment,
// their readings converge into the agreement meter, and the agent replies. Runs on the shared
// frame loop only while visible; shows one finished example under prefers-reduced-motion.
import { $ } from './dom.js';
import { onFrame, reducedMotion } from './loop.js';

// said, how it was said, [face, voice, words] as [emotion, confidence], agreement 0..1, reply
const SCENES = [
  ['“I’m fine. Just tired of everything.”', 'said with a smile', [['happy', 0.78], ['sad', 0.61], ['sad', 0.88]], 0.17,
    'You’re smiling, but your words sound heavy. Want to say more about the tired part?'],
  ['“Honestly, today went really well.”', 'said with a smile', [['happy', 0.84], ['happy', 0.66], ['happy', 0.91]], 0.88,
    'That sounds like a good day. What made it go well?'],
];
// seconds into a scene at which each part appears; the last entry ends the scene
const AT = [0.3, 0.9, 1.5, 2.2, 3.1, 3.9, 9.4];
const FADE = 0.45;

const fig = $('#story');
const q = (s) => fig.querySelector(`[data-s="${s}"]`);
const sigs = [...fig.querySelectorAll('.sig')], wires = [...fig.querySelectorAll('.story__wires path')];
const meter = fig.querySelector('.meter'), pos = fig.querySelector('.meter__pos'), reply = fig.querySelector('.reply');
const tabs = [...fig.querySelectorAll('.story__tab')];
const parts = [...sigs, meter, reply];
let off = null, scene = 0, step = -1, t0 = 0, paused = 0, visible = false, active = false;

const cap = (e) => e[0].toUpperCase() + e.slice(1);

function load(i) {
  scene = i;
  const [said, how, reads] = SCENES[i];
  q('said').textContent = said; q('how').textContent = how;
  reads.forEach(([e, c], k) => {
    sigs[k].dataset.emotion = e; wires[k].dataset.emotion = e;
    sigs[k].querySelector('.sig__v').textContent = `${cap(e)} ${Math.round(c * 100)}%`;
    sigs[k].querySelector('i').style.transform = 'scaleX(0)';
  });
  q('word').textContent = '';
  tabs.forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)));
  fig.dataset.scene = i;
  for (const p of parts) p.classList.remove('is-in', 'is-typing');
  fig.classList.remove('is-out', 'is-fused');
  step = -1;
}

function reach(n) {
  const [, , reads, agree, text] = SCENES[scene];
  for (let s = step + 1; s <= n; s++) {
    if (s < 3) { sigs[s].classList.add('is-in'); sigs[s].querySelector('i').style.transform = `scaleX(${reads[s][1]})`; }
    if (s === 3) {
      fig.classList.add('is-fused'); meter.classList.add('is-in');
      pos.style.transform = `translateX(${(agree * 100).toFixed(1)}%)`;
      meter.dataset.zone = agree < 0.4 ? 'Disagree' : agree > 0.6 ? 'Agree' : 'Mixed';
      q('word').textContent = `${meter.dataset.zone} · ${agree.toFixed(2)}`;
    }
    if (s === 4) reply.classList.add('is-in', 'is-typing');
    if (s === 5) { q('reply').textContent = text; reply.classList.remove('is-typing'); }
  }
  step = n;
}

function frame(now) {
  const t = (now - t0) / 1000;
  if (t >= AT[6]) { load((scene + 1) % SCENES.length); t0 = now; return; }
  fig.classList.toggle('is-out', t >= AT[6] - FADE);
  let n = -1;
  while (n + 1 < 6 && t >= AT[n + 1]) n++;
  if (n > step) reach(n);
}

function sync() {
  const run = active && visible && !reducedMotion.matches;
  if (run && !off) { t0 = performance.now() - paused; off = onFrame(frame); }
  if (!run && off) { paused = performance.now() - t0; off(); off = null; }
}

function go(i) {
  load(i); paused = 0; t0 = performance.now();
  if (reducedMotion.matches) reach(5);
}

tabs.forEach((b, k) => b.addEventListener('click', () => go(k)));
new IntersectionObserver(([e]) => { visible = e.isIntersecting; sync(); }).observe(fig);
reducedMotion.addEventListener('change', () => { go(scene); sync(); });

export function enter() { active = true; go(0); sync(); }
export function leave() { active = false; sync(); }
