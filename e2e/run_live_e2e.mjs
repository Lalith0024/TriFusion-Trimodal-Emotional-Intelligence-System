#!/usr/bin/env node
// Fake-webcam end-to-end rig for the TriFusion live face path. See README.md.
//   node run_live_e2e.mjs [--mode=live|classify|denied|all] [--stub] [--dir=../frontend | --url=http://host:port]
//                         [--fixtures=DIR] [--video=clip.mjpeg|.y4m] [--audio=clip.wav] [--manifest=clip.json] ...
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SCRATCH = '/private/tmp/claude-501/-Users-kasulalalithendra-Desktop-Trifusion/931860a3-801b-47a1-9244-a8d097a808e1/scratchpad/webcam/e2e';

// ---------------------------------------------------------------- options
const argv = Object.fromEntries(process.argv.slice(2).map((a) => {
  const m = a.match(/^--([^=]+)(?:=(.*))?$/);
  if (!m) { console.error(`bad argument ${a}`); process.exit(2); }
  return [m[1], m[2] ?? true];
}));
const env = (k, d) => argv[k] ?? process.env[`E2E_${k.toUpperCase().replace(/-/g, '_')}`] ?? d;
const num = (k, d) => Number(env(k, d));
const opt = {
  mode: env('mode', 'live'),
  stub: !!argv.stub,
  dir: path.resolve(HERE, env('dir', argv.stub ? 'stub' : '../frontend')),
  url: argv.url || null,
  path: env('path', argv.stub ? '/?debug=1&autostart=1&session=20#/live' : '/?debug=1&autostart=1#/live'),
  fixtures: path.resolve(env('fixtures', process.env.TRIFUSION_E2E_OUT || `${SCRATCH}/out`)),
  reports: path.resolve(env('reports', `${SCRATCH}/reports`)),
  chrome: env('chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'),
  headful: !!argv.headful,
  seconds: argv.seconds ? Number(argv.seconds) : null,    // collection time; default = one loop of the clip
  guardMs: num('guard-ms', 400),                          // drop inferences this close to an image change
  readyTimeout: num('ready-timeout', 90) * 1000,
  classifyN: num('classify-n', 40),
  keepAlive: argv['keep-alive'] !== 'false',              // hold a 2nd camera stream so app restarts do not rewind the clip
  min: { fps: num('min-fps', 24), ips: num('min-ips', 4), detect: num('min-detect', 0.6), acc: num('min-acc', 0.55), classifyAcc: num('min-classify-acc', 0.6) },
  maxPageErrors: num('max-page-errors', 0),
};
opt.video = argv.video ? path.resolve(argv.video) : `${opt.fixtures}/fer_live.mjpeg`;
opt.audio = argv.audio ? path.resolve(argv.audio) : `${opt.fixtures}/tone.wav`;
opt.manifest = argv.manifest ? path.resolve(argv.manifest)
  : argv.video ? [opt.video.replace(/\.(mjpeg|y4m)$/, '.json')].find((p) => fs.existsSync(p)) ?? null
  : `${opt.fixtures}/fer_live.json`;

// ---------------------------------------------------------------- static server
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream',
  '.tflite': 'application/octet-stream', '.json': 'application/json', '.css': 'text/css', '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.ico': 'image/x-icon', '.txt': 'text/plain' };
function serve(root) {
  const mounts = [['/__e2e/fixtures/', opt.fixtures], ['/', root]];
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const [prefix, dir] = mounts.find(([p]) => url.startsWith(p));
    let file = path.join(dir, url.slice(prefix.length));
    if (!file.startsWith(dir)) { res.writeHead(403).end(); return; }
    if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, 'index.html');
    if (!fs.existsSync(file)) { res.writeHead(404, { 'content-type': 'text/plain' }).end('not found'); return; }
    res.writeHead(200, { 'content-type': MIME[path.extname(file)] || 'application/octet-stream', 'cache-control': 'no-store' });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((r) => server.listen(0, '127.0.0.1', () => r(server)));
}

// ---------------------------------------------------------------- browser
async function launch({ fakeUi = true, video = opt.video, audio = opt.audio } = {}) {
  const args = ['--use-fake-device-for-media-stream', '--autoplay-policy=no-user-gesture-required', '--enable-precise-memory-info',
    '--no-first-run', '--no-default-browser-check', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--window-size=1280,900'];
  if (fakeUi) args.push('--use-fake-ui-for-media-stream');
  if (video) args.push(`--use-file-for-fake-video-capture=${video}`);
  // The sandboxed audio service cannot open the file on macOS ("Failed to read ..."), hence the feature switch.
  if (audio && fs.existsSync(audio)) args.push(`--use-file-for-fake-audio-capture=${audio}`, '--disable-features=AudioServiceSandbox');
  const userDataDir = fs.mkdtempSync(path.join(fs.realpathSync(process.env.TMPDIR || '/tmp'), 'trifusion-e2e-'));
  const browser = await puppeteer.launch({ executablePath: opt.chrome, headless: !opt.headful, userDataDir, args, defaultViewport: { width: 1280, height: 900 } });
  const close = async () => { await browser.close().catch(() => {}); fs.rmSync(userDataDir, { recursive: true, force: true }); };
  return { browser, close };
}

// Console, page errors and failed requests. /api/ 404s are expected when no backend runs (the app goes face-only).
function watch(page) {
  const w = { console: [], pageErrors: [], failedRequests: [] };
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warn') w.console.push({ type: m.type(), text: m.text().slice(0, 300), url: m.location()?.url }); });
  page.on('pageerror', (e) => w.pageErrors.push(String(e.stack || e.message || e).split('\n').slice(0, 2).join(' | ').slice(0, 300)));
  page.on('requestfailed', (r) => w.failedRequests.push({ url: r.url(), error: r.failure()?.errorText }));
  page.on('response', (r) => { if (r.status() >= 400) w.failedRequests.push({ url: r.url(), status: r.status() }); });
  w.summary = () => {
    // MediaPipe's wasm also prints its own INFO/W-level log lines through console.error/warn.
    const expected = (u) => /\/api\/|\/favicon\.ico|odml\.pa\.googleapis\.com|^INFO: |^[IW]\d{4} /.test(u || '');
    return {
      pageErrors: w.pageErrors,
      consoleErrors: w.console.filter((c) => c.type === 'error' && !expected(c.text) && !expected(c.url)),
      consoleWarnings: w.console.filter((c) => c.type === 'warn'),
      expectedNoise: w.console.filter((c) => c.type === 'error' && (expected(c.text) || expected(c.url))).length + w.failedRequests.filter((f) => expected(f.url)).length,
      failedRequests: w.failedRequests.filter((f) => !expected(f.url)),
    };
  };
  return w;
}

// ---------------------------------------------------------------- in-page instrumentation (installed before any app code)
function pageInstrument(cfg) {
  const E = (window.__e2e = { samples: [], frames: [], quality: [], longtasks: [], rafGaps: [], keeper: null, keeperError: null });
  try {
    new PerformanceObserver((l) => { for (const e of l.getEntries()) E.longtasks.push([e.startTime, e.duration]); }).observe({ type: 'longtask', buffered: true });
  } catch (e) { E.longtaskError = String(e); }
  let lastRaf = 0;
  const raf = (now) => { if (lastRaf && E.sampling) E.rafGaps.push(now - lastRaf); lastRaf = now; requestAnimationFrame(raf); };
  requestAnimationFrame(raf);
  // A second, unrendered camera stream keeps Chrome's fake device running, so when the app closes and reopens
  // the camera (it ends a session after 45 s) the clip continues instead of restarting from frame 0.
  // It also asks for the microphone, to check that the fake audio file is delivered (peak RMS).
  if (cfg.keepAlive) navigator.mediaDevices.getUserMedia({ video: true, audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } })
    .catch(() => navigator.mediaDevices.getUserMedia({ video: true }))
    .then((s) => {
      E.keeper = s;
      if (!s.getAudioTracks().length) return;
      const ac = new AudioContext(), an = ac.createAnalyser(), buf = new Float32Array(2048);
      an.fftSize = 2048; ac.createMediaStreamSource(s).connect(an); E.micPeakRms = 0;
      E.mic = () => { an.getFloatTimeDomainData(buf); let x = 0; for (const v of buf) x += v * v; E.micPeakRms = Math.max(E.micPeakRms, Math.sqrt(x / buf.length)); };
    }, (e) => (E.keeperError = e.name));

  const m = cfg.marker, c = document.createElement('canvas'); c.width = 8; c.height = 128;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  const decode = (v) => {
    if (!m) return null;
    const s = v.videoWidth / m.width;
    ctx.drawImage(v, m.x * s, m.y * s, m.cell * s, m.cell * m.cells * s, 0, 0, 8, 128);
    const d = ctx.getImageData(0, 0, 8, 128).data, cell = [];
    for (let k = 0; k < 16; k++) { let sum = 0; for (let y = 2; y < 6; y++) for (let x = 2; x < 6; x++) sum += d[((k * 8 + y) * 8 + x) * 4 + 1]; cell.push(sum / 16); }
    const white = Math.min(cell[0], cell[15]), black = Math.max(cell[1], cell[14]);
    if (white - black < 60) return -1;
    const bits = cell.map((x) => (x > (white + black) / 2 ? 1 : 0)), data = bits.slice(2, 12);
    if (bits[12] !== (data.filter((b, i) => i % 2 === 0 && b).length & 1) || bits[13] !== (data.filter((b, i) => i % 2 === 1 && b).length & 1)) return -2;
    return data.reduce((a, b) => a * 2 + b, 0);
  };
  let tracked = null;
  const track = (v) => {
    tracked = v;
    const cb = (now, md) => { if (tracked !== v) return; if (E.sampling) E.frames.push([now, md.presentedFrames]); v.requestVideoFrameCallback(cb); };
    if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(cb);
  };
  E.start = () => {
    E.sampling = true; E.t0 = performance.now();
    E.timer = setInterval(() => {
      const now = performance.now(), T = window.__trifusion;
      const v = [...document.querySelectorAll('video')].find((x) => x.srcObject && x.videoWidth > 0 && x.readyState >= 2) || null;
      if (v && v !== tracked) track(v);
      if (!v) tracked = null;
      E.mic?.();
      E.samples.push([now, v ? decode(v) : null, T ? T.session.phase : null, T ? T.face.status : null]);
      if (v && v.getVideoPlaybackQuality) { const q = v.getVideoPlaybackQuality(); E.quality.push([now, q.totalVideoFrames, q.droppedVideoFrames]); }
    }, 100);
  };
  E.stop = () => { E.sampling = false; clearInterval(E.timer); };
}

// ---------------------------------------------------------------- stats helpers
const q = (xs, p) => { if (!xs.length) return null; const s = [...xs].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))]; };
const r2 = (x, d = 2) => (x == null || Number.isNaN(x) ? null : +x.toFixed(d));
const argmax = (a) => a.indexOf(Math.max(...a));
const pct = (x) => (x == null ? 'n/a' : `${(x * 100).toFixed(1)}%`);

function confusion(pairs, labels) {
  const M = labels.map(() => labels.map(() => 0));
  for (const [y, p] of pairs) M[y][p]++;
  const recall = labels.map((_, i) => { const n = M[i].reduce((a, b) => a + b, 0); return n ? M[i][i] / n : null; });
  const f1 = labels.map((_, i) => { const tp = M[i][i], fp = M.reduce((a, r) => a + r[i], 0) - tp, fn = M[i].reduce((a, b) => a + b, 0) - tp; return tp ? (2 * tp) / (2 * tp + fp + fn) : 0; });
  const present = labels.map((_, i) => M[i].some((v) => v));
  const sad = labels.indexOf('sad'), happy = labels.indexOf('happy'), nSad = M[sad].reduce((a, b) => a + b, 0);
  return {
    n: pairs.length, accuracy: pairs.length ? pairs.filter(([y, p]) => y === p).length / pairs.length : null,
    macroF1: f1.filter((_, i) => present[i]).reduce((a, b) => a + b, 0) / Math.max(1, present.filter(Boolean).length),
    recall: Object.fromEntries(labels.map((l, i) => [l, r2(recall[i], 3)])), sadToHappy: nSad ? M[sad][happy] / nSad : null, matrix: M,
  };
}
const mdMatrix = (M, labels) => [`| true \\ pred | ${labels.join(' | ')} |`, `|${'---|'.repeat(labels.length + 1)}`, ...M.map((r, i) => `| ${labels[i]} | ${r.join(' | ')} |`)].join('\n');

// ---------------------------------------------------------------- live mode
async function runLive(base, manifest) {
  const label = manifest ? path.basename(opt.video) : `${path.basename(opt.video)} (unlabelled)`;
  if (!fs.existsSync(opt.video)) return { mode: 'live', skipped: `video not found: ${opt.video}${argv.video ? '' : ' (run make_fixtures.py first)'}` };
  const { browser, close } = await launch();
  const page = await browser.newPage();
  const w = watch(page);
  const res = { mode: 'live', clip: label, url: base + opt.path, restarts: 0, notes: [] };
  if (argv.audio && !fs.existsSync(opt.audio)) res.notes.push(`audio file not found (${opt.audio}): Chrome's built-in fake microphone (a beep) was used`);
  try {
    await page.evaluateOnNewDocument(pageInstrument, { marker: manifest?.marker ? { ...manifest.marker, width: manifest.width } : null, keepAlive: opt.keepAlive });
    const tNav = Date.now();
    await page.goto(base + opt.path, { waitUntil: 'load' });
    const ready = await waitFor(page, () => {
      const T = window.__trifusion;
      if (!T) return performance.now() > 15000 ? 'error: no window.__trifusion after 15 s (debug contract missing or the app failed to load)' : null;
      if (T.session.phase === 'error' || T.face.status === 'error') return `error: phase=${T.session.phase} error=${T.session.error} face=${T.face.status}`;
      return T.face.status === 'running' ? 'running' : null;
    }, opt.readyTimeout);
    res.readyMs = Date.now() - tNav;
    if (ready !== 'running') {
      res.fatal = ready || `face.status never became 'running' within ${opt.readyTimeout / 1000} s (last: ${await page.evaluate(() => JSON.stringify(window.__trifusion ? { status: window.__trifusion.face.status, phase: window.__trifusion.session.phase, error: window.__trifusion.session.error } : null))})`;
      return { ...res, errors: w.summary() };
    }
    const heap0 = (await page.metrics()).JSHeapUsedSize;
    await page.evaluate(() => window.__e2e.start());
    const seconds = opt.seconds ?? (manifest ? manifest.duration_s + 3 : 30);
    const entries = [];
    let lastT = -1;
    const tEnd = Date.now() + seconds * 1000;
    while (Date.now() < tEnd) {
      await new Promise((r) => setTimeout(r, 250));
      const s = await page.evaluate((lt) => {
        const T = window.__trifusion;
        return { phase: T.session.phase, error: T.session.error, route: location.hash, fresh: T.face.log.filter((e) => e.t > lt) };
      }, lastT);
      for (const e of s.fresh) entries.push(e);
      if (s.fresh.length) lastT = s.fresh.at(-1).t;
      if (s.phase === 'error') { res.fatal = `session error during run: ${s.error}`; break; }
      if (s.phase === 'results' || (!s.route.startsWith('#/live') && s.phase === 'idle')) { // the app ended its session: start another
        res.restarts++;
        await page.evaluate(() => { location.hash = '#/live'; });
      }
    }
    const E = await page.evaluate(() => { window.__e2e.stop(); const E = window.__e2e; return { samples: E.samples, frames: E.frames, quality: E.quality, longtasks: E.longtasks.filter((l) => l[0] >= E.t0), rafGaps: E.rafGaps, keeper: !!E.keeper, keeperError: E.keeperError, micPeakRms: E.micPeakRms ?? null, longtaskError: E.longtaskError, t0: E.t0 }; });
    const heap1 = (await page.metrics()).JSHeapUsedSize;
    const a = analyseLive(entries, E, manifest);
    a.notes = [...res.notes, ...a.notes];
    Object.assign(res, a, { heapMB: { start: r2(heap0 / 1e6, 1), end: r2(heap1 / 1e6, 1), growth: r2((heap1 - heap0) / 1e6, 1) }, seconds, keeperStream: E.keeper || E.keeperError || false, fakeMicPeakRms: r2(E.micPeakRms, 3) });
    if (opt.keepAlive && !E.keeper) res.notes.push(`keep-alive stream failed (${E.keeperError}): app restarts rewind the clip`);
  } catch (e) {
    res.fatal = `runner exception: ${e.message}`;
  } finally {
    res.errors = w.summary();
    await close();
  }
  return res;
}

async function waitFor(page, fn, ms) {
  const t = Date.now();
  let last = null;
  while (Date.now() - t < ms) {
    last = await page.evaluate(fn).catch((e) => `evaluate failed: ${e.message}`);
    if (last === 'running' || (last && last.startsWith('error'))) return last;
    await new Promise((r) => setTimeout(r, 200));
  }
  return last;
}

function analyseLive(entries, E, manifest) {
  const out = { notes: [] };
  // --- which image was on screen when: runs of identical decoded markers
  const runs = [];
  for (const [t, idx, phase] of E.samples) {
    if (idx == null || idx < 0 || (manifest && !manifest.images[idx])) continue;
    const last = runs.at(-1);
    if (last && last.idx === idx && t - last.end < 400) last.end = t; else runs.push({ idx, start: t, end: t });
  }
  const changes = [];
  for (let i = 1; i < runs.length; i++) changes.push((runs[i - 1].end + runs[i].start) / 2);
  const decoded = E.samples.filter((s) => s[1] != null);
  out.markerDecodeRate = decoded.length ? r2(decoded.filter((s) => s[1] >= 0).length / decoded.length, 3) : null;
  const imageAt = (t) => {
    if (!manifest) return null;
    const r = runs.find((x) => t >= x.start - 120 && t <= x.end + 120);
    if (!r) return null;
    if (changes.some((c) => Math.abs(c - t) < opt.guardMs)) return null;
    return r.idx;
  };

  // --- fresh inferences. Preferred: entries flagged `inferred: true`. The app (no flag) logs a detection entry for a
  // frame and later the inference entry for the SAME frame (same capturedAt), so a repeated capturedAt marks an
  // inference. Last resort: raw differs from the previous entry's raw (undercounts on static fixture frames,
  // whose consecutive inferences are bit-identical).
  const anyFlag = entries.some((e) => 'inferred' in e);
  const seenAt = new Set(), dupAt = entries.filter((e) => { const d = seenAt.has(e.capturedAt); seenAt.add(e.capturedAt); return d && e.raw; });
  let prev = null;
  const inf = anyFlag ? entries.filter((e) => e.inferred && e.raw) : dupAt.length ? dupAt : entries.filter((e) => {
    const key = e.raw ? e.raw.join(',') : null, fresh = e.raw && key !== prev;
    if (e.raw) prev = key;
    return fresh;
  });
  out.inferenceDetection = anyFlag ? 'entry.inferred flag' : dupAt.length ? 'repeated capturedAt (detection entry, then inference entry for the same frame)' : 'raw-changed heuristic';
  const runningSamples = E.samples.filter((s) => s[2] === 'live' && s[3] === 'running');
  const liveSeconds = runningSamples.length * 0.1;
  out.liveSeconds = r2(liveSeconds, 1);
  out.entries = entries.length;
  out.inferences = inf.length;
  out.inferencePerSec = liveSeconds ? r2(inf.length / liveSeconds) : null;
  out.inferMs = { p50: r2(q(inf.map((e) => e.inferMs), 0.5), 1), p95: r2(q(inf.map((e) => e.inferMs), 0.95), 1) };
  out.detectMs = { p50: r2(q(entries.map((e) => e.detectMs).filter(Number.isFinite), 0.5), 1), p95: r2(q(entries.map((e) => e.detectMs).filter(Number.isFinite), 0.95), 1) };
  const lag = inf.map((e) => e.t - e.capturedAt).filter(Number.isFinite);
  out.lagMs = { p50: r2(q(lag, 0.5), 1), p95: r2(q(lag, 0.95), 1), max: r2(Math.max(...lag), 1) };
  out.detectorHitRate = entries.length ? r2(entries.filter((e) => e.faceDetected).length / entries.length, 3) : null;

  // --- preview smoothness: rVFC callbacks per 1 s window while the session was live
  const windows = [];
  const t0 = E.t0, tN = E.samples.length ? E.samples.at(-1)[0] : t0;
  for (let a = t0; a + 1000 <= tN; a += 1000) {
    const inWin = E.samples.filter((s) => s[0] >= a && s[0] < a + 1000);
    if (!inWin.length || inWin.some((s) => s[2] !== 'live' || s[3] !== 'running')) continue;
    windows.push(E.frames.filter((f) => f[0] >= a && f[0] < a + 1000).length);
  }
  out.previewFps = { windows: windows.length, p5: q(windows, 0.05), median: q(windows, 0.5), min: windows.length ? Math.min(...windows) : null };
  let dropped = 0, total = 0;
  for (let i = 1; i < E.quality.length; i++) { const dT = E.quality[i][1] - E.quality[i - 1][1], dD = E.quality[i][2] - E.quality[i - 1][2]; if (dT >= 0 && dD >= 0) { total += dT; dropped += dD; } }
  out.droppedFrames = { dropped, total, rate: total ? r2(dropped / total, 4) : null };
  out.longTasks = { count: E.longtasks.length, totalMs: Math.round(E.longtasks.reduce((a, l) => a + l[1], 0)), maxMs: E.longtasks.length ? Math.round(Math.max(...E.longtasks.map((l) => l[1]))) : 0, note: E.longtaskError || undefined };
  out.rafMs = { p50: r2(q(E.rafGaps, 0.5), 1), p95: r2(q(E.rafGaps, 0.95), 1), p99: r2(q(E.rafGaps, 0.99), 1), max: r2(Math.max(0, ...E.rafGaps), 1), over50: E.rafGaps.filter((g) => g > 50).length };

  // --- label stability (works without a manifest): argmax switches per minute among fresh inferences
  const tops = inf.map((e) => argmax(e.raw));
  const switches = tops.filter((t, i) => i && t !== tops[i - 1]).length;
  const LAB = manifest?.labels ?? ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised'];
  out.labelShare = Object.fromEntries(LAB.map((l, k) => [l, tops.length ? r2(tops.filter((t) => t === k).length / tops.length, 3) : null]));
  out.stability = { rawSwitchesPerMin: liveSeconds ? r2((switches / liveSeconds) * 60, 1) : null, topLabelShare: tops.length ? r2(Math.max(...[0, 1, 2, 3, 4, 5, 6].map((k) => tops.filter((t) => t === k).length)) / tops.length, 3) : null };
  if (!manifest) return out;

  // --- correctness against the manifest
  const labels = manifest.labels, n = manifest.images.length;
  const per = manifest.images.map((im) => ({ index: im.index, y: im.class_index, entries: 0, detected: 0, votes: Array(7).fill(0) }));
  for (const e of entries) { const i = imageAt(e.capturedAt); if (i == null) continue; per[i].entries++; if (e.faceDetected) per[i].detected++; }
  let used = 0, dropped400 = 0;
  const perInf = [];
  for (const e of inf) {
    const i = imageAt(e.capturedAt);
    if (i == null) { dropped400++; continue; }
    used++; const p = argmax(e.raw); per[i].votes[p]++; perInf.push([per[i].y, p]);
  }
  const seen = per.filter((p) => p.entries > 0), withVotes = per.filter((p) => p.votes.some((v) => v));
  out.coverage = { images: n, seen: seen.length, withInference: withVotes.length, unseen: per.filter((p) => !p.entries).map((p) => p.index) };
  out.detection = { entryHitRate: r2(seen.reduce((a, p) => a + p.detected, 0) / Math.max(1, seen.reduce((a, p) => a + p.entries, 0)), 3), imageHitRate: r2(seen.filter((p) => p.detected / p.entries >= 0.5).length / Math.max(1, seen.length), 3) };
  out.inferencesMatched = used; out.inferencesDroppedNearChange = dropped400;
  const votes = withVotes.map((p) => { const top = argmax(p.votes); return [p.y, top]; });
  out.perImage = confusion(votes, labels);
  out.perInference = confusion(perInf, labels);
  const refd = withVotes.filter((p) => manifest.images[p.index].python_crop_probs);
  if (refd.length) {
    const py = (p) => argmax(manifest.images[p.index].python_crop_probs);
    out.pythonCropReference = { n: refd.length, accuracy: r2(refd.filter((p) => py(p) === p.y).length / refd.length, 3),
      browserAgreement: r2(refd.filter((p) => py(p) === argmax(p.votes)).length / refd.length, 3) };
  }
  out.wrongImages = withVotes.filter((p) => argmax(p.votes) !== p.y).map((p) => ({ index: p.index, label: labels[p.y], voted: labels[argmax(p.votes)], votes: p.votes, source: manifest.images[p.index].source }));
  if (out.coverage.withInference < n * 0.9) out.notes.push(`only ${out.coverage.withInference}/${n} images got a usable inference (restarts: app reopened the camera, or the run was too short)`);
  return out;
}

// ---------------------------------------------------------------- classify mode
async function runClassify(base) {
  if (opt.stub) return { mode: 'classify', skipped: 'not applicable to the stub (its classify() returns uniform probabilities)' };
  const listFile = `${opt.fixtures}/classify/classify.json`;
  if (!fs.existsSync(listFile)) return { mode: 'classify', skipped: `no ${listFile} (run make_fixtures.py first)` };
  const list = JSON.parse(fs.readFileSync(listFile, 'utf8'));
  const per = {}; const items = list.items.filter((it) => (per[it.class_index] = (per[it.class_index] || 0) + 1) <= opt.classifyN);
  const { browser, close } = await launch();
  const page = await browser.newPage();
  const w = watch(page);
  const res = { mode: 'classify', url: base + opt.path.replace(/[&?]autostart=1/, '').replace(/#.*$/, ''), images: items.length };
  try {
    await page.goto(res.url, { waitUntil: 'load' });
    const ok = await page.waitForFunction(() => window.__trifusion?.face?.classify, { timeout: 30000 }).then(() => true, () => false);
    if (!ok) { res.fatal = 'window.__trifusion.face.classify is missing'; return res; }
    const t0 = Date.now();
    const got = await page.evaluate(async (files) => {
      const out = [];
      for (const f of files) {
        try {
          const bmp = await createImageBitmap(await (await fetch(`/__e2e/fixtures/classify/${f}`)).blob());
          const t = performance.now(); const r = await window.__trifusion.face.classify(bmp);
          out.push({ probs: r.probs, labels: r.labels, ms: performance.now() - t });
        } catch (e) { out.push({ error: String(e.message || e) }); }
      }
      return out;
    }, items.map((it) => it.file));
    res.wallSeconds = r2((Date.now() - t0) / 1000, 1);
    const errs = got.filter((g) => g.error);
    if (errs.length) res.classifyErrors = { count: errs.length, first: errs[0].error };
    const good = got.map((g, i) => [g, items[i]]).filter(([g]) => !g.error);
    if (good.length && good[0][0].labels.join() !== list.labels.join()) res.notes = [`labels differ from the model order: ${good[0][0].labels.join(',')}`];
    res.msPerImage = { p50: r2(q(good.map(([g]) => g.ms), 0.5), 1), p95: r2(q(good.map(([g]) => g.ms), 0.95), 1) };
    res.browser = confusion(good.map(([g, it]) => [it.class_index, argmax(g.probs)]), list.labels);
    const ref = good.filter(([, it]) => it.python_probs);
    if (ref.length) {
      res.python = confusion(ref.map(([, it]) => [it.class_index, argmax(it.python_probs)]), list.labels);
      res.parity = { n: ref.length, argmaxAgreement: r2(ref.filter(([g, it]) => argmax(g.probs) === argmax(it.python_probs)).length / ref.length, 3),
        meanAbsProbDiff: r2(ref.reduce((a, [g, it]) => a + g.probs.reduce((s, p, k) => s + Math.abs(p - it.python_probs[k]), 0) / 7, 0) / ref.length, 4),
        reference: list.python_reference };
    }
  } catch (e) { res.fatal = `runner exception: ${e.message}`; } finally { res.errors = w.summary(); await close(); }
  return res;
}

// ---------------------------------------------------------------- denied mode
async function runDenied(base) {
  const { browser, close } = await launch({ fakeUi: false });
  const res = { mode: 'denied' };
  try {
    const origin = new URL(base).origin;
    const cdp = await browser.target().createCDPSession();
    for (const name of ['camera', 'microphone']) await cdp.send('Browser.setPermission', { origin, permission: { name }, setting: 'denied' });
    const page = await browser.newPage();
    const w = watch(page);
    await page.goto(base + opt.path, { waitUntil: 'load' });
    const state = await page.waitForFunction(() => window.__trifusion?.session?.phase === 'error' && window.__trifusion.session, { timeout: 20000 })
      .then((h) => h.jsonValue(), async () => page.evaluate(() => window.__trifusion?.session ?? null));
    const visible = await page.evaluate(() => {
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      for (let n; (n = walker.nextNode());) {
        if (!/Camera is blocked/.test(n.textContent)) continue;
        const el = n.parentElement, r = el.getBoundingClientRect(), cs = getComputedStyle(el);
        if (r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && !el.closest('[hidden]')) return true;
      }
      return false;
    });
    Object.assign(res, { phase: state?.phase ?? null, error: state?.error ?? null, visibleText: visible, errors: w.summary() });
  } catch (e) { res.fatal = `runner exception: ${e.message}`; } finally { await close(); }
  return res;
}

// ---------------------------------------------------------------- verdicts and reports
function verdict(r) {
  const fails = [];
  const check = (cond, msg) => { if (!cond) fails.push(msg); };
  if (r.skipped) return fails;
  if (r.fatal) return [r.fatal];
  if (r.errors) check(r.errors.pageErrors.length <= opt.maxPageErrors, `${r.errors.pageErrors.length} page errors (max ${opt.maxPageErrors})`);
  if (r.mode === 'live') {
    check((r.previewFps.median ?? 0) >= opt.min.fps, `preview median ${r.previewFps.median} fps < ${opt.min.fps}`);
    check((r.inferencePerSec ?? 0) >= opt.min.ips, `inference ${r.inferencePerSec}/s < ${opt.min.ips}/s`);
    if (r.perImage) {
      check((r.detection.entryHitRate ?? 0) >= opt.min.detect, `detection ${pct(r.detection.entryHitRate)} < ${pct(opt.min.detect)}`);
      check((r.perImage.accuracy ?? 0) >= opt.min.acc, `per-image accuracy ${pct(r.perImage.accuracy)} < ${pct(opt.min.acc)}`);
    }
  } else if (r.mode === 'classify') {
    check((r.browser?.accuracy ?? 0) >= opt.min.classifyAcc, `classify accuracy ${pct(r.browser?.accuracy)} < ${pct(opt.min.classifyAcc)}`);
  } else if (r.mode === 'denied') {
    check(r.phase === 'error', `session.phase is ${r.phase}, expected 'error'`);
    check(r.error === 'denied', `session.error is ${r.error}, expected 'denied'`);
    check(r.visibleText, 'no visible "Camera is blocked" text');
  }
  return fails;
}

function markdown(results) {
  const L = [`# TriFusion live e2e report`, '', `${new Date().toISOString()} · target ${opt.url || opt.dir} · Chrome ${results.chrome}`, ''];
  for (const r of results.runs) {
    L.push(`## ${r.mode}${r.clip ? ` · ${r.clip}` : ''} — ${r.skipped ? 'SKIPPED' : r.fails.length ? 'FAIL' : 'PASS'}`, '');
    if (r.skipped) { L.push(r.skipped, ''); continue; }
    if (r.fails.length) L.push(...r.fails.map((f) => `- FAIL: ${f}`), '');
    if (r.mode === 'live' && !r.fatal) {
      L.push('| metric | value |', '|---|---|',
        `| ready (navigation -> face running) | ${r.readyMs} ms |`, `| live seconds measured / app restarts | ${r.liveSeconds} s / ${r.restarts} |`,
        `| detector hit rate (all entries) | ${pct(r.detectorHitRate)} |`,
        ...(r.detection ? [`| detector hit rate on matched images (entries / images) | ${pct(r.detection.entryHitRate)} / ${pct(r.detection.imageHitRate)} |`,
          `| coverage (images seen / with inference / total) | ${r.coverage.seen} / ${r.coverage.withInference} / ${r.coverage.images} |`,
          `| per-image majority-vote accuracy (n) | ${pct(r.perImage.accuracy)} (${r.perImage.n}) |`, `| per-image macro-F1 | ${r2(r.perImage.macroF1, 3)} |`,
          `| per-inference accuracy (n) | ${pct(r.perInference.accuracy)} (${r.perInference.n}) |`, `| sad -> happy (per image) | ${pct(r.perImage.sadToHappy)} |`,
          ...(r.pythonCropReference ? [`| Python app-crop reference on the same frames: accuracy / agreement with browser votes | ${pct(r.pythonCropReference.accuracy)} / ${pct(r.pythonCropReference.browserAgreement)} (n ${r.pythonCropReference.n}) |`] : []),
          `| inferences dropped within ${opt.guardMs} ms of a change | ${r.inferencesDroppedNearChange} |`] : []),
        `| inference rate | ${r.inferencePerSec}/s (${r.inferences} fresh of ${r.entries} entries; ${r.inferenceDetection}) |`,
        `| inferMs p50 / p95 | ${r.inferMs.p50} / ${r.inferMs.p95} |`, `| detectMs p50 / p95 | ${r.detectMs.p50} / ${r.detectMs.p95} |`,
        `| lag t - capturedAt p50 / p95 / max | ${r.lagMs.p50} / ${r.lagMs.p95} / ${r.lagMs.max} ms |`,
        `| preview fps p5 / median / min (${r.previewFps.windows} windows) | ${r.previewFps.p5} / ${r.previewFps.median} / ${r.previewFps.min} |`,
        `| dropped video frames | ${r.droppedFrames.dropped} of ${r.droppedFrames.total} |`,
        `| long tasks: count / total / longest | ${r.longTasks.count} / ${r.longTasks.totalMs} ms / ${r.longTasks.maxMs} ms |`,
        `| rAF interval p50 / p95 / p99 / max, gaps > 50 ms | ${r.rafMs.p50} / ${r.rafMs.p95} / ${r.rafMs.p99} / ${r.rafMs.max} ms, ${r.rafMs.over50} |`,
        `| raw label switches per minute / top-label share | ${r.stability.rawSwitchesPerMin} / ${pct(r.stability.topLabelShare)} |`,
        `| raw label share | ${Object.entries(r.labelShare).map(([k, v]) => `${k} ${pct(v)}`).join(', ')} |`,
        `| JS heap start / end / growth | ${r.heapMB.start} / ${r.heapMB.end} / ${r.heapMB.growth} MB |`,
        `| fake microphone peak RMS (rig stream) | ${r.fakeMicPeakRms ?? 'no audio track'} |`, '');
      if (r.perImage) L.push('Per-image confusion (rows = truth):', '', mdMatrix(r.perImage.matrix, results.labels), '', `Recall: ${Object.entries(r.perImage.recall).map(([k, v]) => `${k} ${v ?? 'n/a'}`).join(', ')}`, '');
    }
    if (r.mode === 'classify' && r.browser) {
      L.push(`Browser (window.__trifusion.face.classify) on ${r.browser.n} FER2013 test images: accuracy ${pct(r.browser.accuracy)}, macro-F1 ${r2(r.browser.macroF1, 3)}, sad->happy ${pct(r.browser.sadToHappy)}, ${r.msPerImage.p50} ms/image p50.`, '');
      if (r.python) L.push(`Python reference (${r.parity.reference}): accuracy ${pct(r.python.accuracy)}; argmax agreement browser vs Python ${pct(r.parity.argmaxAgreement)}, mean |dp| ${r.parity.meanAbsProbDiff}.`, '');
      L.push(mdMatrix(r.browser.matrix, results.labels), '', `Recall: ${Object.entries(r.browser.recall).map(([k, v]) => `${k} ${v}`).join(', ')}`, '');
    }
    if (r.mode === 'denied') L.push(`session.phase=${r.phase}, session.error=${r.error}, visible "Camera is blocked": ${r.visibleText}`, '');
    if (r.notes?.length) L.push(...r.notes.map((n) => `- note: ${n}`), '');
    if (r.errors) {
      const e = r.errors;
      L.push(`Errors: ${e.pageErrors.length} page errors, ${e.consoleErrors.length} console errors, ${e.consoleWarnings.length} warnings, ${e.failedRequests.length} failed requests, ${e.expectedNoise} expected no-backend/telemetry messages.`, '');
      for (const x of [...e.pageErrors.map((m) => `pageerror: ${m}`), ...e.consoleErrors.map((c) => `console.error: ${c.text}`), ...e.consoleWarnings.slice(0, 5).map((c) => `console.warn: ${c.text}`), ...e.failedRequests.map((f) => `request: ${f.url} ${f.status || f.error}`)].slice(0, 15)) L.push(`    ${x}`);
      L.push('');
    }
  }
  return L.join('\n');
}

// ---------------------------------------------------------------- main
const modes = opt.mode === 'all' ? ['live', 'classify', 'denied'] : [opt.mode];
const manifest = opt.manifest && fs.existsSync(opt.manifest) ? JSON.parse(fs.readFileSync(opt.manifest, 'utf8')) : null;
if (opt.stub && !argv.path && manifest) opt.path = opt.path.replace('?', `?manifest=/__e2e/fixtures/${encodeURIComponent(path.relative(opt.fixtures, opt.manifest))}&`);
const server = opt.url ? null : await serve(opt.dir);
const base = opt.url ? opt.url.replace(/\/$/, '') : `http://127.0.0.1:${server.address().port}`;
const chrome = await (async () => { const { browser, close } = await launch({ video: null, audio: null }); const v = await browser.version(); await close(); return v; })();
console.log(`target ${opt.url || opt.dir} at ${base}${opt.path} · ${chrome}`);
const results = { chrome, labels: manifest?.labels ?? ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised'], runs: [] };
try {
  for (const m of modes) {
    console.log(`\n== ${m} ...`);
    const r = m === 'live' ? await runLive(base, manifest) : m === 'classify' ? await runClassify(base) : m === 'denied' ? await runDenied(base) : { mode: m, fatal: `unknown mode ${m}` };
    r.fails = verdict(r);
    results.runs.push(r);
  }
} finally { server?.close(); }
fs.mkdirSync(opt.reports, { recursive: true });
const stamp = `${opt.stub ? 'stub' : 'app'}-${opt.mode}-${new Date().toISOString().replace(/[:.]/g, '-')}`;
const md = markdown(results);
fs.writeFileSync(`${opt.reports}/${stamp}.json`, JSON.stringify(results, null, 1));
fs.writeFileSync(`${opt.reports}/${stamp}.md`, md);
console.log('\n' + md);
console.log(`reports: ${opt.reports}/${stamp}.{json,md}`);
const failed = results.runs.some((r) => r.fails.length);
process.exit(failed ? 1 : 0);
