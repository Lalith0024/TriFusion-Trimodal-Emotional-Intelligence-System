// The studio view: one stage (video + face box + HUD + panel) and one set of readouts, used by live.js and demo.js.
import { $, h, svg } from './dom.js';
import { onFrame } from './loop.js';
import { Readouts, Overlay } from './viz.js';

const root = $('[data-view="studio"]');
export const el = {
  root, stage: $('#stage'), cam: $('#cam'), demoVideo: $('#demo-video'), hud: $('#hud'), hudLabel: $('#hud-label'), badge: $('#badge'),
  timer: $('#timer'), timerWrap: $('#timer-wrap'), clock: $('#clock-fg'), end: $('#end-now'), hint: $('#hint'),
  panel: $('#panel'), panelTitle: $('#panel-title'), panelText: $('#panel-text'), panelPoints: $('#panel-points'), panelSteps: $('#panel-steps'), panelActions: $('#panel-actions'),
  guide: $('#guide'), guideX: $('#guide-x'),
  title: $('#studio-title'), sub: $('#studio-sub'), other: $('#studio-other'), note: $('#studio-note'), demoBar: $('#demo-bar'),
};
export const readouts = new Readouts(root);
export const overlay = new Overlay($('#overlay'), () => readouts.faceLabel);
export const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };

let offOverlay = null, prev = 0;
// Starts the readouts and the face-box drawing in the shared loop.
export function run() {
  readouts.start();
  offOverlay?.();
  offOverlay = onFrame((now) => { const dt = prev ? Math.min(0.1, (now - prev) / 1000) : 0; prev = now; overlay.draw(dt); });
}
export function halt() { readouts.stop(); offOverlay?.(); offOverlay = null; prev = 0; }

// One-time orientation strip per mode; dismissing it is remembered in this browser.
const GUIDES = {
  live: ['Allow the camera and mic', 'Talk about your day for 45 s', 'See your results'],
  demo: ['Watch the face box read each expression', 'Compare expected with what the model saw', 'Add the scripted voice to see disagreement'],
};
const guideKey = (m) => `trifusion.guide.${m}`;
function showGuide(mode) {
  let seen = false;
  try { seen = localStorage.getItem(guideKey(mode)) === '1'; } catch { /* storage blocked: show it */ }
  el.guide.hidden = seen;
  el.guide.dataset.mode = mode;
  GUIDES[mode].forEach((t, i) => setText(el.guide.querySelector(`[data-g="${i}"]`), t));
}
el.guideX.addEventListener('click', () => {
  el.guide.hidden = true;
  try { localStorage.setItem(guideKey(el.guide.dataset.mode), '1'); } catch { /* memory only */ }
});

const icon = (name) => svg('svg', { class: 'ic', 'aria-hidden': 'true' }, svg('use', { href: `#i-${name}` }));

export function setMode(mode) {
  el.stage.dataset.mode = mode;
  const live = mode !== 'demo';
  setText(el.title, live ? 'Live session' : 'Demo');
  setText(el.other, live ? 'Watch the demo instead' : 'Try it live instead');
  el.other.href = live ? '#/demo' : '#/live';
  el.demoBar.hidden = live;
  el.cam.hidden = true; el.demoVideo.hidden = true;
  overlay.configure(live ? { fit: 'cover', mirror: true } : { fit: 'contain', mirror: false });
  hud(null); hint(null); setText(el.note, '');
  showGuide(live ? 'live' : 'demo');
}

// The HUD across the top of the stage. opts: { label, badge, timer: bool, end: bool }
export function hud(opts) {
  el.hud.hidden = !opts;
  if (!opts) return;
  setText(el.hudLabel, opts.label || 'Live');
  el.badge.hidden = !opts.badge;
  if (opts.badge) setText(el.badge, opts.badge);
  el.timerWrap.hidden = !opts.timer;
  el.end.hidden = !opts.end;
}
export function countdown(left, total) {
  const s = Math.max(0, Math.ceil(left));
  setText(el.timer, `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`);
  const off = String(Math.round(100 - (Math.max(0, left) / total) * 100));
  if (el.clock.style.strokeDashoffset !== off) el.clock.style.strokeDashoffset = off;
}
export function hint(text) { el.hint.hidden = !text; if (text) setText(el.hint, text); }

// Panel over the stage. spec: { title, text, points: [{icon, text}], steps: [{key, label, size}], actions: [{label, primary, href, onClick}] } or null
export function panel(spec) {
  el.panel.hidden = !spec;
  if (!spec) return;
  setText(el.panelTitle, spec.title); setText(el.panelText, spec.text || '');
  el.panelText.hidden = !spec.text;
  el.panelPoints.hidden = !spec.points;
  el.panelPoints.replaceChildren(...(spec.points || []).map((p) => h('li', null, icon(p.icon), h('span', { text: p.text }))));
  el.panelSteps.hidden = !spec.steps;
  el.panelSteps.replaceChildren(...(spec.steps || []).map((s) => h('li', { 'data-step': s.key, 'data-state': 'pending' },
    h('span', { class: 'ck', 'aria-hidden': 'true' }), h('span', { text: s.label }), h('small', { text: s.size || '' }))));
  el.panelActions.replaceChildren(...(spec.actions || []).map((a) => {
    const cls = `btn${a.primary ? ' btn--accent btn--lg' : ' btn--lg'}`;
    const b = a.href ? h('a', { class: cls, href: a.href, text: a.label }) : h('button', { class: cls, type: 'button', text: a.label });
    if (a.onClick) b.addEventListener('click', a.onClick);
    return b;
  }));
  el.panelActions.hidden = !(spec.actions || []).length;
  const first = el.panelActions.firstElementChild;
  if (spec.focus && first) first.focus({ preventScroll: true });
}
// state: pending | done | offline; note replaces the size hint
export function step(key, state, note) {
  const li = el.panelSteps.querySelector(`[data-step="${key}"]`);
  if (!li) return;
  li.dataset.state = state;
  if (note) setText(li.lastElementChild, note);
}
