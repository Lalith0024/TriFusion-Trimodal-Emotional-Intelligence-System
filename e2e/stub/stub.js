// Rig self-test: a minimal page with the app's debug contract (window.__trifusion) and a real getUserMedia
// <video>. Its fake "classifier" decodes the fixture marker from the frame it was handed and reports the
// manifest label, so any accuracy loss measured on this page is the rig's fault (time sync, matching, metrics).
// Query: ?debug=1&autostart=1&session=45&rate=6&latency=60&manifest=/__e2e/fixtures/fer_live.json
const q = new URLSearchParams(location.search);
const SESSION_S = Number(q.get('session') || 45);    // the app ends a session after 45 s; so does the stub
const RATE = Number(q.get('rate') || 6);              // fake inferences per second
const LATENCY = Number(q.get('latency') || 60);       // fake inference time, ms
const MANIFEST = q.get('manifest') || '/__e2e/fixtures/fer_live.json';
const LABELS = ['angry', 'disgusted', 'fearful', 'happy', 'neutral', 'sad', 'surprised'];
const UNIFIED = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'surprised', 'disgusted', 'calm'];

const video = document.getElementById('cam'), out = document.getElementById('out');
const face = { status: 'idle', last: null, log: [], classify: async () => ({ labels: LABELS, probs: LABELS.map(() => 1 / 7) }) };
const session = { get route() { return location.hash; }, phase: 'idle', error: null };
if (q.get('debug') === '1') window.__trifusion = { face, session };

let manifest = null, stream = null, timer = null, running = false;
const canvas = Object.assign(document.createElement('canvas'), { width: 8, height: 128 });
const ctx = canvas.getContext('2d', { willReadFrequently: true });

// Same marker layout as make_fixtures.py: 16 cells, 1 0 | 10 data bits | 2 parity | 0 1.
function decode() {
  const m = manifest.marker, s = video.videoWidth / manifest.width;
  ctx.drawImage(video, m.x * s, m.y * s, m.cell * s, m.cell * m.cells * s, 0, 0, 8, 128);
  const d = ctx.getImageData(0, 0, 8, 128).data, cell = [];
  for (let k = 0; k < 16; k++) { let sum = 0; for (let y = 2; y < 6; y++) for (let x = 2; x < 6; x++) sum += d[((k * 8 + y) * 8 + x) * 4 + 1]; cell.push(sum / 16); }
  const white = Math.min(cell[0], cell[15]), black = Math.max(cell[1], cell[14]);
  if (white - black < 60) return -1;
  const bits = cell.map((v) => (v > (white + black) / 2 ? 1 : 0)), data = bits.slice(2, 12);
  if (bits[12] !== (data.filter((b, i) => i % 2 === 0 && b).length & 1) || bits[13] !== (data.filter((b, i) => i % 2 === 1 && b).length & 1)) return -2;
  return data.reduce((a, b) => a * 2 + b, 0);
}

function log(entry) {
  face.last = entry;
  if (face.log.push(entry) > 3000) face.log.shift();
  out.textContent = `${session.phase} · entries ${face.log.length} · last ${entry.faceDetected ? LABELS[entry.raw ? entry.raw.indexOf(Math.max(...entry.raw)) : 4] : 'no face'}`;
}

function loop() {
  let lastDetect = 0, lastInfer = 0, raw = null;
  const step = (now) => {
    if (!running) return;
    if (now - lastDetect >= 1000 / 15) {
      lastDetect = now;
      const idx = decode(), img = manifest.images[idx];
      const t0 = performance.now();
      if (!img) log({ t: performance.now(), capturedAt: now, faceDetected: false, box: null, raw: null, smoothed: {}, quality: 0, inferMs: LATENCY, detectMs: performance.now() - t0 });
      else {
        log({ t: performance.now(), capturedAt: now, faceDetected: true, box: { x: 0.3, y: 0.23, w: 0.4, h: 0.54 }, raw, smoothed: {}, quality: 1, inferMs: LATENCY, detectMs: performance.now() - t0 });
        if (now - lastInfer >= 1000 / RATE) {
          lastInfer = now;
          const probs = LABELS.map((l) => (l === img.label ? 0.94 : 0.01));
          setTimeout(() => {
            if (!running) return;
            raw = probs;
            log({ t: performance.now(), capturedAt: now, inferred: true, faceDetected: true, box: { x: 0.3, y: 0.23, w: 0.4, h: 0.54 }, raw: probs,
              smoothed: Object.fromEntries(UNIFIED.map((e) => [e, e === img.label ? 0.94 : 0.01])), quality: 1, inferMs: LATENCY, detectMs: 1 });
          }, LATENCY);
        }
      }
    }
    video.requestVideoFrameCallback(step);
  };
  video.requestVideoFrameCallback(step);
}

function stop() {
  running = false; clearTimeout(timer);
  stream?.getTracks().forEach((t) => t.stop());
  video.srcObject = stream = null;
  face.status = 'idle';
}

async function start() {
  stop();
  session.phase = 'permission'; session.error = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } } });
  } catch (e) {
    session.phase = 'error'; session.error = e.name === 'NotFoundError' ? 'no_camera' : 'denied';
    document.getElementById('panel-title').textContent = session.error === 'denied' ? 'Camera is blocked' : 'No camera found';
    document.getElementById('panel').hidden = false;
    return;
  }
  session.phase = 'loading'; face.status = 'loading';
  video.srcObject = stream;
  await video.play();
  manifest ||= await (await fetch(MANIFEST)).json();
  await new Promise((r) => setTimeout(r, 500)); // pretend to load models
  face.status = 'ready';
  running = true; session.phase = 'live'; face.status = 'running';
  loop();
  timer = setTimeout(() => { stop(); session.phase = 'results'; location.hash = '#/results/stub'; }, SESSION_S * 1000);
}

function route() {
  if (location.hash.startsWith('#/live') && q.get('autostart') === '1') start();
  else if (!location.hash.startsWith('#/results')) { stop(); session.phase = 'idle'; }
}
addEventListener('hashchange', route);
route();
