import { EMOTIONS } from './config.js';
import { $, h, svg } from './dom.js';
import * as store from './store.js';

// A thin strip of the combined emotion over the session.
function strip(s) {
  const dur = Math.max(1, Number(s.duration) || 1), pts = s.timeline, g = svg('svg', { viewBox: '0 0 100 10', preserveAspectRatio: 'none', 'aria-hidden': 'true' });
  pts.forEach((p, i) => {
    if (!EMOTIONS.includes(p.e)) return;
    const a = (Number(p.t) || 0) / dur * 100, b = (i + 1 < pts.length ? Number(pts[i + 1].t) || 0 : dur) / dur * 100;
    g.append(svg('rect', { 'data-emotion': p.e, x: a.toFixed(2), y: 0, width: Math.max(0.4, b - a + 0.1).toFixed(2), height: 10 }));
  });
  return g;
}

function render() {
  const items = store.list();
  $('#hist-list').replaceChildren(...items.map((s) => h('li', null, h('a', { href: `#/results/${encodeURIComponent(s.id)}` },
    h('span', { class: 'hist__top' },
      h('time', { text: new Date(Number(s.at) || 0).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' }) }),
      h('span', { class: 'hist__tag', text: s.mode === 'sample' ? 'Scripted sample' : s.backend === 'offline' ? 'Face only' : 'Live' })),
    h('span', { class: 'hist__line', text: s.headline }),
    strip(s),
  ))));
  $('#hist-empty').hidden = items.length > 0;
  $('#hist-actions').hidden = items.length === 0;
}
$('#hist-clear').addEventListener('click', () => {
  if (confirm('Clear all saved session summaries from this browser?')) { store.clear(); render(); }
});
export const enter = render;
