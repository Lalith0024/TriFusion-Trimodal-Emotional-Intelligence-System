// E2E test hook. Exposed as window.__trifusion only when the page query string has debug=1.
// face.js and live.js write into this object; with debug off nothing is logged or exposed.
import { FLAGS } from './config.js';

export const probe = {
  on: FLAGS.debug,
  face: { status: 'idle', last: null, log: [], classify: null },
  session: { get route() { return location.hash; }, phase: 'idle', error: null },
  // Smoothness counters, refreshed about once a second: render loop fps, face detector and emotion model rates.
  perf: { renderFps: 0, detectFps: 0, inferFps: 0, inferMs: 0, detectMs: 0 },
};
export function logFace(entry) {
  const f = probe.face;
  f.last = entry;
  if (f.log.push(entry) > 3000) f.log.shift();
}
export function setPhase(phase, error = null) { probe.session.phase = phase; probe.session.error = error; }
if (probe.on) window.__trifusion = { face: probe.face, session: probe.session, perf: probe.perf };
