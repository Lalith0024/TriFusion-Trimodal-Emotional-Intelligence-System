// Live view: camera session on the shared stage. The session logic lives in session.js; this file maps its
// callbacks onto the stage (panel, HUD, face box) and the readouts.
import { FLAGS, SESSION_SECONDS } from './config.js';
import { announce } from './dom.js';
import { Session } from './session.js';
import { setPhase } from './debug.js';
import { el, readouts, overlay, setMode, hud, countdown, hint, panel, step, run, halt, setText } from './studio.js';

const REASONS = {
  no_microphone: 'No microphone', server_offline: 'Full version only', warming_up: 'Warming up',
  silence: 'Listening', no_speech: 'No speech heard', low_confidence: 'Not sure yet',
};
const SAMPLE = { label: 'Watch the demo instead', href: '#/demo' };
const LOAD_STEPS = [
  { key: 'camera', label: 'Camera and microphone', size: 'waiting for you' },
  { key: 'server', label: 'Voice and words models (server)', size: 'Wav2Vec2 · Whisper · RoBERTa' },
  { key: 'detector', label: 'Face detector (BlazeFace)', size: '15 MB runtime, first visit' },
  { key: 'model', label: 'Emotion model (EfficientNet-B0)', size: '9 MB + 15 MB runtime' },
];
const ERRORS = {
  denied: ['Camera is blocked', 'Allow the camera in the address bar and try again, or watch the demo, which needs no camera.'],
  nocamera: ['No camera found', 'Connect a camera and try again, or watch the demo.'],
  unsupported: ['Camera unavailable here', 'This browser cannot open the camera on this page (it needs HTTPS). The demo still works.'],
  busy: ['The demo server is busy', 'Try again in a minute, or watch the demo in the meantime.'],
  model: ['The face model did not load', 'Check your connection and try again, or watch the demo.'],
};

let session = null, mode = 'live';

function intro() {
  setPhase('idle');
  hud(null); hint(null);
  panel({
    title: 'Ready when you are',
    points: [
      { icon: 'lock', text: 'Your video stays in this browser' },
      { icon: 'mic', text: 'Short audio clips are read on the server, then deleted' },
      { icon: 'clock', text: '45 seconds, then your results open' },
    ],
    actions: [{ label: 'Start camera and mic', primary: true, onClick: () => start('live') }, SAMPLE],
  });
  setText(el.sub, 'Your face is read in this browser. Voice and words are read on the server.');
}

function onFace(r) {
  if (mode === 'sample') overlay.sample(r.probabilities);
  else overlay.update(r);
  const ready = r.faceDetected && r.probabilities;
  readouts.setModality('face', {
    available: !!ready, dominant: ready ? r.dominant : null, confidence: ready ? r.confidence : 0, probabilities: ready ? r.probabilities : null,
    status: !r.faceDetected ? 'No face in view' : 'Warming up', scripted: mode === 'sample',
  });
  if (mode === 'sample') return;
  const msg = r.faceDetected ? r.hint : session && session.startedAt !== null ? 'Face the camera' : 'Looking for your face';
  hint(msg);
}

function onState(s) {
  const scripted = mode === 'sample' || (s.backend && s.backend.kind === 'mock' && s.backend.mode === 'sample');
  const a = s.audio, x = s.text;
  readouts.setModality('voice', { available: a.available, dominant: a.dominant, confidence: a.confidence, probabilities: a.available ? a.probabilities : null, status: s.micSilent ? 'Listening' : REASONS[a.reason] || 'Unavailable', scripted });
  readouts.setModality('words', { available: x.available, dominant: x.dominant, confidence: x.confidence, probabilities: x.available ? x.probabilities : null, status: s.micSilent && x.reason !== 'no_microphone' ? 'Listening' : REASONS[x.reason] || 'Unavailable', scripted });
  readouts.setHeard(x.transcript);
  const t = s.lastTick;
  if (!t) return;
  readouts.setFusion(t.fusion);
  readouts.setAgent(t.agent, scripted);
}

function onPhase(phase) {
  setPhase({ requesting: 'permission', warming: 'loading', running: 'live' }[phase]);
  if (phase === 'requesting') {
    if (mode === 'live') panel({ title: 'Allow camera and microphone', text: 'Choose Allow in the browser prompt.', steps: LOAD_STEPS });
    return;
  }
  if (phase === 'warming') {
    el.cam.hidden = mode === 'sample';
    if (mode === 'live') { step('camera', 'done', 'allowed'); setText(el.panelTitle, 'Getting the models ready'); el.panelText.hidden = true; }
    return;
  }
  // running
  panel(null);
  el.cam.hidden = mode === 'sample';
  const b = session.backend;
  const badge = mode === 'sample' ? 'Scripted sample · 3× speed' : b.kind === 'server' ? '' : b.mode === 'offline' ? 'Face-only version · voice and words run in the full app' : 'Mock server · scripted voice';
  hud({ label: mode === 'sample' ? 'Sample' : 'Live', badge, timer: true, end: true });
  countdown(session.planned, session.planned);
  readouts.setIdle(mode === 'sample' ? 'Scripted sample: no camera, no server.' : 'Talk naturally. Readings appear within a few seconds.');
  setText(el.sub, mode === 'sample' ? 'A scripted sample. Nothing here comes from a real person.' : 'Talk about your day. The session ends by itself and opens your results.');
  announce('Session started. It ends by itself and then shows your results.');
}

function onLoad(key, state) {
  const note = { camera: 'allowed', server: state === 'done' ? 'connected' : session?.backend?.mode === 'sample' ? 'scripted (mock)' : 'offline: face only', detector: 'ready', model: 'ready' }[key];
  step(key, state, note);
}

function start(m) {
  leave();
  mode = m;
  setMode('live');
  readouts.reset();
  readouts.setClock(() => (session ? session.elapsed() : 0));
  run();
  session = new Session(m, el.cam, {
    onPhase, onFace, onState, onLoad,
    onTime: (left) => countdown(left, session ? session.planned : SESSION_SECONDS),
    onError: (kind) => {
      session = null; halt(); hud(null); hint(null); el.cam.hidden = true; overlay.clear();
      const [title, text] = ERRORS[kind] || ERRORS.model;
      panel({ title, text, actions: kind === 'unsupported' ? [SAMPLE] : [{ label: 'Try again', primary: true, onClick: () => start('live') }, SAMPLE], focus: true });
      announce(`${title}. ${text}`);
      setPhase('error', kind === 'nocamera' ? 'no_camera' : kind);
    },
    onEnd: (summary) => {
      session = null;
      announce('Session ended. Showing results.');
      location.replace(`#/results/${summary.id}`);
    },
  });
  session.start();
}

el.end.addEventListener('click', () => {
  if (!session || el.stage.dataset.mode === 'demo') return;
  if (session.startedAt === null) { leave(); setMode('live'); intro(); } else session.end('ended_early');
});

export function enter(arg) {
  setMode('live');
  readouts.reset();
  if (arg === 'sample') start('sample');
  else if (FLAGS.debug && FLAGS.autostart) start('live'); // test rigs only: skips the explainer click
  else { mode = 'live'; intro(); run(); } // the readouts draw their empty state (compass, lanes) before the session
}
export function leave() {
  session?.abort();
  session = null;
  halt();
  overlay.clear();
  el.cam.hidden = true;
  setPhase('idle');
}
