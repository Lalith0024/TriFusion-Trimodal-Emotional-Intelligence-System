// Hash router. Views are static sections in index.html; modules only patch them.
// #/live and #/demo share the "studio" section (one stage, one set of readouts).
import { FLAGS } from './config.js';
import { $ } from './dom.js';
import { setPhase } from './debug.js';
import * as landing from './landing.js';
import * as live from './live.js';
import * as demo from './demo.js';
import * as results from './results.js';
import * as history from './history.js';
import * as how from './how.js';

const VIEWS = {
  '': ['landing', 'TriFusion · does your face agree with your words?', landing],
  live: ['studio', 'Live session · TriFusion', live, 'live'],
  demo: ['studio', 'Demo · TriFusion', demo, 'demo'],
  results: ['results', 'Results · TriFusion', results, 'history'],
  how: ['how', 'How it works · TriFusion', how],
  models: ['how', 'Models · TriFusion', how, 'how'],
  history: ['history', 'Your sessions · TriFusion', history, 'history'],
};
let current = null, first = true;

function route() {
  const [name = '', arg] = location.hash.replace(/^#\/?/, '').split('/');
  const key = name in VIEWS ? name : '';
  const [view, title, mod, nav = key || view] = VIEWS[key];
  if (current && current !== mod) current.leave?.();
  current = mod || null;
  for (const s of document.querySelectorAll('[data-view]')) s.hidden = s.dataset.view !== view;
  for (const a of document.querySelectorAll('[data-nav]')) a.dataset.nav === nav ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current');
  document.title = title;
  mod?.enter?.(arg);
  if (view === 'results') setPhase('results');
  if (key === 'models') { $('#models').scrollIntoView(); $('#models').focus({ preventScroll: true }); first = false; return; }
  if (!first) { window.scrollTo(0, 0); $(`[data-view="${view}"] h1`).focus({ preventScroll: true }); }
  first = false;
}
window.addEventListener('hashchange', route);
route();

if (FLAGS.selftest) {
  import('./face.js').then((m) => m.selfTest()).then(
    (r) => { window.__selftest = r; console.info('[selftest]', JSON.stringify(r)); },
    (e) => { window.__selftest = { error: String(e) }; console.error('[selftest] failed', e); },
  );
}
