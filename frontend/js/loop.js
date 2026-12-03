// The one requestAnimationFrame loop of the app. Views subscribe a draw function while they are on screen;
// the loop stops by itself when nobody is subscribed (and the browser pauses it in hidden tabs).
import { probe } from './debug.js';

const subs = new Set();
let raf = 0, frames = 0, since = 0;

function tick(now) {
  raf = 0;
  for (const fn of subs) fn(now);
  frames++;
  if (now - since >= 1000) { probe.perf.renderFps = Math.round((frames * 1000) / (now - since)); frames = 0; since = now; }
  if (subs.size) raf = requestAnimationFrame(tick);
}

export function onFrame(fn) {
  subs.add(fn);
  if (!raf) { since = performance.now(); frames = 0; raf = requestAnimationFrame(tick); }
  return () => subs.delete(fn);
}

export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

// Canvas sized to its CSS box at the device pixel ratio (max 2). Sizes come from a ResizeObserver,
// so the draw loop never reads layout.
export function hidpi(canvas) {
  const st = { w: 0, h: 0, dpr: 1, ctx: canvas.getContext('2d'), dirty: true };
  new ResizeObserver(([e]) => {
    const r = e.contentRect;
    st.w = r.width; st.h = r.height; st.dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(st.w * st.dpr)); canvas.height = Math.max(1, Math.round(st.h * st.dpr));
    st.dirty = true;
  }).observe(canvas);
  st.begin = () => { st.ctx.setTransform(st.dpr, 0, 0, st.dpr, 0, 0); st.ctx.clearRect(0, 0, st.w, st.h); return st.ctx; };
  return st;
}
