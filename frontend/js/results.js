// Results view: the story headline, three key numbers, a per-signal timeline with agreement and agent markers,
// and the agent's messages. Everything comes from the stored summary (store.js); text goes in via textContent.
import { fmtTime, label, EMOTIONS } from './config.js';
import { $, h, svg } from './dom.js';
import { agreementWord } from './viz.js';
import * as store from './store.js';

const SOURCES = { llm: 'LLM', template: 'Template', safety: 'Safety reply' };
const emo = (e) => (EMOTIONS.includes(e) ? e : null);
const num = (n) => (Number.isFinite(n) ? n : 0);
const ROWS = [['f', 'Face'], ['vo', 'Voice'], ['w', 'Words'], ['e', 'Combined']];
let current = null;

// Merged runs of one emotion for one key of the timeline points.
function runs(points, key, dur) {
  const out = [];
  points.forEach((p, i) => {
    const end = i + 1 < points.length ? num(points[i + 1].t) : dur, e = emo(p[key]), last = out[out.length - 1];
    if (last && last.e === e) last.end = end; else out.push({ e, start: num(p.t), end });
  });
  return out.filter((r) => r.e);
}

function chart(s, dur) {
  const pts = s.timeline, X = (t) => Math.min(1000, Math.max(0, (t / dur) * 1000));
  const pc = (t) => `${((Math.min(dur, Math.max(0, t)) / dur) * 100).toFixed(2)}%`;
  const labels = h('div', { class: 'chart__labels', 'aria-hidden': 'true' }, h('span', { text: 'Agent' }), ...ROWS.map(([, n]) => h('span', { text: n })), h('span', { text: 'Agreement' }), h('span'));
  const plot = h('div', { class: 'chart__plot' });

  const marks = h('div', { class: 'chart__row' });
  (Array.isArray(s.messages) ? s.messages : []).forEach((m, i) => {
    const b = h('button', { class: 'chart__mark', type: 'button', style: null, text: String(i + 1), 'aria-label': `Agent message ${i + 1} at ${fmtTime(num(m.t))}` });
    b.style.left = pc(num(m.t));
    b.addEventListener('click', () => {
      const li = $(`#res-msgs [data-n="${i + 1}"]`);
      li?.scrollIntoView({ block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
      li?.classList.add('is-flash'); setTimeout(() => li?.classList.remove('is-flash'), 1200);
    });
    marks.append(b);
  });
  plot.append(marks);

  const spoken = [];
  for (const [key, name] of ROWS) {
    const rr = runs(pts, key, dur), has = pts.some((p) => key in p);
    const row = h('div', { class: `chart__row${rr.length ? '' : ' chart__row--empty'}` });
    if (rr.length || has) {
      const g = svg('svg', { viewBox: '0 0 1000 10', preserveAspectRatio: 'none', 'aria-hidden': 'true' }, svg('rect', { class: 'chart__track', x: 0, y: 0, width: 1000, height: 10 }));
      for (const r of rr) g.append(svg('rect', { class: 'chart__seg', 'data-emotion': r.e, x: X(r.start).toFixed(1), y: 0, width: Math.max(2, X(r.end) - X(r.start) - 1).toFixed(1), height: 10 }));
      row.append(g);
    }
    spoken.push(`${name}: ${rr.length ? rr.map((r) => `${r.e} ${fmtTime(r.start)} to ${fmtTime(r.end)}`).join(', ') : 'not read'}`);
    plot.append(row);
  }

  // agreement: area + line, low stretches shaded, gaps where fewer than two signals were read
  const ag = svg('svg', { viewBox: '0 0 1000 100', preserveAspectRatio: 'none', 'aria-hidden': 'true' });
  const y = (a) => (96 - Math.min(1, Math.max(0, a)) * 90).toFixed(1);
  let run = [];
  const flush = () => {
    if (run.length) {
      const line = run.map(([px, py], i) => `${i ? 'L' : 'M'}${px} ${py}`).join('');
      ag.append(svg('path', { class: 'chart__area', d: `${line}L${run[run.length - 1][0]} 100L${run[0][0]} 100Z` }), svg('path', { class: 'chart__line', d: line }));
    }
    run = [];
  };
  pts.forEach((p, i) => {
    const end = i + 1 < pts.length ? num(pts[i + 1].t) : dur;
    if (typeof p.a !== 'number') return flush();
    if (p.a < 0.3) ag.append(svg('rect', { class: 'chart__low', x: X(num(p.t)).toFixed(1), y: 0, width: Math.max(1, X(end) - X(num(p.t))).toFixed(1), height: 100 }));
    run.push([X(num(p.t)).toFixed(1), y(p.a)], [X(end).toFixed(1), y(p.a)]);
  });
  flush();
  ag.append(svg('path', { class: 'chart__base', d: 'M0 99.5H1000' }));
  plot.append(h('div', { class: 'chart__row' }, ag));

  const ticks = [0, dur / 3, (2 * dur) / 3, dur].map((t) => { const sp = h('span', { text: fmtTime(t) }); sp.style.left = pc(t); return sp; });
  plot.append(h('div', { class: 'chart__axis', 'aria-hidden': 'true' }, ...ticks));

  if (s.gap && Number.isFinite(s.gap.at)) {
    const box = h('div', { class: 'chart__gap' }, h('span', { text: `${s.gap.seconds} s apart` }));
    box.style.left = pc(s.gap.at); box.style.width = `${((Math.min(s.gap.seconds, dur - s.gap.at) / dur) * 100).toFixed(2)}%`;
    plot.append(box);
  }
  const fig = $('#res-chart');
  fig.setAttribute('role', 'img');
  fig.setAttribute('aria-label', `Session timeline. ${spoken.join('. ')}.`);
  fig.replaceChildren(labels, plot);
  return [...new Set(ROWS.flatMap(([k]) => runs(pts, k, dur).map((r) => r.e)))];
}

function stat(k, v, sub, e) {
  return h('div', { class: 'stat' }, h('p', { class: 'stat__k', text: k }),
    h('p', { class: 'stat__v', 'data-emotion': e || null }, e ? h('span', { class: 'dot', 'aria-hidden': 'true' }) : null, v), h('p', { class: 'stat__s', text: sub }));
}

export function enter(id) {
  const s = /^[a-f0-9]{8}$/.test(id || '') ? store.get(id) : null;
  current = s;
  $('#res-body').hidden = !s;
  $('#res-share').hidden = !s;
  const notes = [];
  if (!s) {
    $('#res-meta').textContent = '';
    $('#res-headline').textContent = 'Session not found';
    notes.push('This session is not in this browser’s history. Results are only kept on the device that recorded them.');
  } else {
    const dur = Math.max(1, num(s.duration));
    $('#res-meta').textContent = `${new Date(num(s.at)).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })} · ${fmtTime(dur)} session`;
    $('#res-headline').textContent = s.headline;
    if (s.mode === 'sample') notes.push('This was the scripted sample. Its readings are synthetic, not taken from a real person.');
    else if (s.backend === 'sample') notes.push('Mock server: voice and words were scripted, only the face reading was real.');
    if (s.reason === 'connection_lost') notes.push('The connection was lost, so these are partial results.');
    if (s.reason === 'ended_early') notes.push(`Ended early at ${fmtTime(dur)}.`);
    if (s.backend === 'offline') notes.push('The server was offline, so only your face was read.');
    else if (!s.micAvailable) notes.push('No microphone, so voice and words were not read.');
    if (!s.timeline.length) notes.push('The session ended before any reading was made.');

    const a = typeof s.agreement === 'number' ? s.agreement : null;
    $('#res-stats').replaceChildren(
      stat('Mostly', s.overall ? label(s.overall) : 'Unclear', 'combined reading, most of the time', emo(s.overall)),
      stat('Agreement', a === null ? 'Not computed' : agreementWord(a), a === null ? 'needs at least two signals' : `${a.toFixed(2)} of 1 on average`),
      stat('Longest disagreement', s.gap ? `${s.gap.seconds} s at ${fmtTime(s.gap.at)}` : 'None', s.gap ? `your ${s.gap.pair[0]} and ${s.gap.pair[1]}` : 'no stretch of 2 s or more'),
    );
    const seen = chart(s, dur);
    $('#res-legend').replaceChildren(
      ...seen.map((e) => h('li', { 'data-emotion': e }, h('span', { class: 'dot' }), label(e))),
      h('li', { text: 'Shaded: low agreement' }),
    );
    const msgs = Array.isArray(s.messages) ? s.messages : [];
    $('#res-msgs').replaceChildren(...(msgs.length ? msgs.map((m, i) => h('li', { 'data-n': String(i + 1) },
      h('p', { text: String(m.message).slice(0, 600) }),
      h('p', { class: 'fine', text: `${fmtTime(num(m.t))} · ${SOURCES[m.source] || 'Template'}${m.escalated ? ' · escalated' : ''}${s.mode === 'sample' || s.backend === 'sample' ? ' · scripted' : ''}` }),
    )) : [h('li', null, h('p', { class: 'fine', text: 'No agent messages in this session.' }))]));
  }
  $('#res-notes').replaceChildren(...notes.map((n) => h('li', { text: n })));
}

$('#res-share').addEventListener('click', async (e) => {
  if (!current) return;
  const btn = e.currentTarget, text = `${current.headline} (TriFusion, ${fmtTime(num(current.duration))} session)`;
  try {
    if (navigator.share && matchMedia('(pointer: coarse)').matches) await navigator.share({ title: 'TriFusion result', text });
    else { await navigator.clipboard.writeText(text); btn.textContent = 'Copied'; setTimeout(() => { btn.textContent = 'Copy summary'; }, 1800); }
  } catch { /* cancelled or blocked */ }
});
