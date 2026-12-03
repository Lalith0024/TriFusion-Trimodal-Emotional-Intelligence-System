// Turns the recorded ticks of one session into the stored summary (no audio, video or transcript).
import { EMOTIONS, VALENCE, label, fmtTime } from './config.js';

const SIGNALS = [['face', 'v', 'face'], ['voice', 'a', 'voice'], ['words', 'x', 'words']]; // [name, tick key, noun]
const valence = (p) => EMOTIONS.reduce((s, e) => s + (p[e] || 0) * VALENCE[e], 0);

function mode(values) {
  const count = {};
  let best = null;
  for (const v of values) if (v) { count[v] = (count[v] || 0) + 1; if (!best || count[v] > count[best]) best = v; }
  return [best, best ? count[best] / values.length : 0];
}

// tick: { t, fused, conf, inc, v, a, x } where v/a/x are { d: dominant, c: confidence, val: valence } or null.
export function tickRecord(t, fusion, vision, audio, text) {
  const part = (m) => (m ? { d: m.dominant, c: m.confidence, val: valence(m.probabilities) } : null);
  return {
    t, fused: fusion.dominant_emotion, conf: fusion.confidence, inc: fusion.incongruence_score,
    v: part(vision), a: part(audio && audio.available ? audio : null), x: part(text && text.available ? text : null),
  };
}

export function summarise(ticks, meta) {
  const dur = Math.max(1, Math.round(meta.duration));
  const step = ticks.length > 1 ? dur / ticks.length : dur; // seconds represented by one tick
  const [overall] = mode(ticks.map((k) => k.fused));

  const signals = SIGNALS.map(([name, key]) => {
    const seen = ticks.filter((k) => k[key]);
    const [d, share] = mode(seen.map((k) => k[key].d));
    return {
      name, available: seen.length > 0, dominant: d, share: Math.round(share * 100),
      seconds: Math.round(seen.length * step),
      confidence: seen.length ? seen.reduce((s, k) => s + k[key].c, 0) / seen.length : 0,
    };
  });

  // Disagreement between two signals = valence gap > 0.45. For each pair: total ticks, and the longest unbroken run.
  let gap = null;
  for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) {
    const [, ki, ni] = SIGNALS[i], [, kj, nj] = SIGNALS[j];
    let up = 0, down = 0, run = 0, runStart = 0, best = 0, bestStart = 0;
    ticks.forEach((k, idx) => {
      const d = k[ki] && k[kj] ? k[ki].val - k[kj].val : 0;
      if (d > 0.45) up++; else if (d < -0.45) down++;
      if (Math.abs(d) > 0.45) { if (!run) runStart = idx; run++; if (run > best) { best = run; bestStart = runStart; } } else run = 0;
    });
    const n = up + down;
    if (n && (!gap || best > gap.best || (best === gap.best && n > gap.n))) {
      gap = { n, best, at: ticks[bestStart].t, hi: up >= down ? ni : nj, lo: up >= down ? nj : ni, pair: [ni, nj] };
    }
  }
  const scored = ticks.filter((k) => k.inc !== null);
  const agreement = scored.length ? 1 - scored.reduce((s, k) => s + k.inc, 0) / scored.length : null;

  const names = signals.filter((s) => s.available).map((s) => s.name);
  let headline = overall ? `Mostly ${overall}.` : 'No clear reading.';
  const gapSeconds = gap ? Math.round(gap.n * step) : 0;
  const runSeconds = gap ? Math.round(gap.best * step) : 0;
  const is = (n) => (n === 'words' ? 'were' : 'was');
  if (runSeconds >= 2) headline += ` Your ${gap.pair[0]} and ${gap.pair[1]} disagreed for ${runSeconds} s at ${fmtTime(gap.at)}: your ${gap.hi} ${is(gap.hi)} more positive.`;
  else if (names.length > 1) headline += ` Your ${names.length === 3 ? 'face, voice and words' : names.join(' and ')} mostly agreed.`;
  else if (signals[0].available) headline += ' Only your face was read, so there is nothing to compare it with.';

  // Timeline: at most 90 points.
  const stride = Math.max(1, Math.ceil(ticks.length / 90));
  const timeline = [];
  for (let i = 0; i < ticks.length; i += stride) {
    const k = ticks[i];
    timeline.push({
      t: Math.round(k.t * 10) / 10, e: k.fused, a: k.inc === null ? null : Math.round((1 - k.inc) * 100) / 100,
      f: k.v ? k.v.d : null, vo: k.a ? k.a.d : null, w: k.x ? k.x.d : null, // per signal, for the results chart
    });
  }

  return {
    id: meta.id, at: meta.at, mode: meta.mode, backend: meta.backend, reason: meta.reason, micAvailable: meta.micAvailable,
    duration: dur, planned: meta.planned, headline, overall, agreement, gapSeconds, signals, timeline,
    gap: runSeconds >= 2 ? { at: gap.at, seconds: runSeconds, pair: gap.pair, hi: gap.hi } : null,
    messages: meta.messages,
  };
}

export const agreementLabel = (a) => (a === null || a === undefined ? '–' : a >= 0.7 ? 'High' : a >= 0.3 ? 'Mixed' : 'Low');
export { label };
