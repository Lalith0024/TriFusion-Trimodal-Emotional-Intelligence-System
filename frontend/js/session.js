// One demo session: media, face pipeline, mic clips, backend ticks, auto-stop, summary.
import { FLAGS, SESSION_SECONDS, TICK_MS, SAMPLE_SPEED } from './config.js';
import { HttpBackend, MockBackend, sampleFaceAt } from './api.js';
import { FacePipeline } from './face.js';
import { MicRecorder } from './audio.js';
import { summarise, tickRecord } from './summary.js';
import * as store from './store.js';

const NO_FACE_START_MS = 8000; // start the clock anyway if no face shows up
const OFF = (reason) => ({ available: false, dominant: null, confidence: 0, probabilities: null, reason, transcript: '' });

export class SessionError extends Error {
  constructor(kind) { super(kind); this.kind = kind; } // denied | nocamera | unsupported | busy | model
}

async function openMedia(withMic) {
  if (!navigator.mediaDevices?.getUserMedia) throw new SessionError('unsupported');
  const video = { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } };
  const audio = { echoCancellation: true, noiseSuppression: true, channelCount: 1 };
  if (withMic) {
    try { return await navigator.mediaDevices.getUserMedia({ video, audio }); } catch { /* retry without the mic */ }
  }
  try { return await navigator.mediaDevices.getUserMedia({ video }); } catch (e) {
    throw new SessionError(e && (e.name === 'NotFoundError' || e.name === 'OverconstrainedError') ? 'nocamera' : 'denied');
  }
}

export class Session {
  // handlers: onPhase(phase), onFace(result), onState({audio, text, tick}), onTime(secondsLeft), onEnd(summary), onError(kind),
  //           onLoad(step, state) with step camera | server | detector | model and state done | offline
  constructor(mode, video, handlers) {
    Object.assign(this, { mode, video, on: handlers, speed: mode === 'sample' ? SAMPLE_SPEED : 1, ticks: [], messages: [], fails: 0, done: false, startedAt: null, planned: SESSION_SECONDS });
    this.audio = this.text = OFF('warming_up');
    this.timers = [];
  }

  elapsed() { return this.startedAt === null ? 0 : ((performance.now() - this.startedAt) / 1000) * this.speed; }

  async start() {
    try {
      this.on.onPhase('requesting');
      if (this.mode === 'sample') {
        this.backend = new MockBackend('sample');
      } else {
        this.backend = FLAGS.mock ? new MockBackend('sample') : new HttpBackend();
        if (!(await this.backend.health().then(() => true, () => false))) this.backend = new MockBackend('offline');
        const offline = this.backend.mode === 'offline';
        this.stream = await openMedia(!offline); // no mic prompt when nothing could listen to it
        this.on.onLoad?.('camera', 'done');
        if (this.done) return this.cleanup();
        this.video.srcObject = this.stream;
        await this.video.play().catch(() => {});
        this.hasMic = this.stream.getAudioTracks().length > 0;
        if (offline) this.audio = this.text = OFF('server_offline');
        else if (!this.hasMic) this.audio = this.text = OFF('no_microphone');
      }
      this.backend.clock = () => this.elapsed();
      this.on.onPhase('warming');
      this.on.onState(this);

      if (this.mode === 'sample') {
        await this.backend.createSession();
      } else {
        this.face = new FacePipeline(this.video, (r) => this.onFace(r));
        const [created] = await Promise.all([
          this.backend.createSession().then(
            (c) => { this.on.onLoad?.('server', this.backend.kind === 'server' ? 'done' : 'offline'); return c; },
            (e) => { if (e.status === 429) throw new SessionError('busy'); this.on.onLoad?.('server', 'offline'); return null; },
          ),
          this.face.load((step, state) => this.on.onLoad?.(step, state)).catch(() => { throw new SessionError('model'); }),
        ]);
        if (this.done) return this.cleanup();
        if (created) this.planned = created.max_seconds;
        else { // server went away between health and session: carry on face-only
          this.backend = new MockBackend('offline');
          this.backend.clock = () => this.elapsed();
          this.stream.getAudioTracks().forEach((t) => t.stop());
          this.hasMic = false;
          this.audio = this.text = OFF('server_offline');
        }
        this.face.start();
        this.timers.push(setTimeout(() => this.begin(), NO_FACE_START_MS));
        if (this.hasMic) {
          this.mic = new MicRecorder((clip) => this.onClip(clip));
          this.mic.start(this.stream).catch(() => { this.audio = this.text = OFF('no_microphone'); this.on.onState(this); });
        }
      }
      if (this.done) return this.cleanup();
      this.on.onState(this);
      if (this.mode === 'sample') {
        this.begin();
        this.timers.push(setInterval(() => this.onFace(sampleFaceAt(this.elapsed())), 150));
      }
    } catch (e) {
      this.done = true;
      this.cleanup();
      this.on.onError(e instanceof SessionError ? e.kind : 'model');
    }
  }

  // The clock starts at the first detected face (or after NO_FACE_START_MS).
  begin() {
    if (this.startedAt !== null || this.done) return;
    this.startedAt = performance.now();
    this.on.onPhase('running');
    this.timers.push(setInterval(() => this.tick(), TICK_MS / this.speed));
    this.timers.push(setInterval(() => {
      const left = this.planned - this.elapsed();
      this.on.onTime(left);
      if (left <= 0) this.end('completed');
    }, 200));
  }

  onFace(r) {
    if (this.done) return;
    this.latestFace = r;
    if (r.faceDetected && r.probabilities) this.begin();
    this.on.onFace(r);
  }

  async onClip(clip) {
    if (this.done || this.startedAt === null) return;
    this.micSilent = clip.silent;
    if (clip.silent) { this.on.onState(this); return; }
    try {
      const r = await this.backend.sendAudio(clip.pcm);
      if (this.done) return;
      this.adopt(r);
      this.on.onState(this);
    } catch { /* ticks decide whether the connection is lost */ }
  }

  // The server's view of voice and words wins, except that a missing mic stays "No microphone".
  adopt(r) {
    if (this.backend.kind === 'server' && !this.hasMic) return;
    if (r.audio) this.audio = r.audio;
    if (r.text) this.text = r.text.transcript || !this.text.transcript ? r.text : { ...r.text, transcript: this.text.transcript };
  }

  async tick() {
    if (this.tickBusy || this.done) return;
    this.tickBusy = true;
    const f = this.latestFace, t = this.elapsed();
    const seen = !!(f && f.faceDetected && f.probabilities);
    const vision = { probabilities: seen ? f.probabilities : null, confidence: seen ? f.confidence : 0, quality: seen ? f.quality : 0, face_detected: seen, captured_at: f ? f.capturedAt : Date.now() / 1000 };
    try {
      const r = await this.backend.tick(vision);
      if (this.done) return;
      this.fails = 0;
      this.adopt(r);
      this.lastTick = r;
      this.ticks.push(tickRecord(t, r.fusion, seen ? { dominant: f.dominant, confidence: f.confidence, probabilities: f.probabilities } : null, this.audio, this.text));
      // Only real agent runs are kept (they carry a trace); the idle placeholder is not a reply.
      if (r.agent.message && r.agent.trace.length && !this.messages.some((m) => m.message === r.agent.message)) {
        this.messages.push({ t: Math.round(t), message: r.agent.message, source: r.agent.source, escalated: r.agent.escalated });
        if (this.messages.length > 6) this.messages.shift();
      }
      this.on.onState(this);
    } catch (e) {
      // 404/410: the server dropped the session. Otherwise allow two retries before giving up.
      if (!this.done && (e.status === 404 || e.status === 410 || ++this.fails >= 3)) this.end('connection_lost');
    } finally { this.tickBusy = false; }
  }

  // Ends the session and hands over the summary. reason: completed | ended_early | connection_lost
  end(reason) {
    if (this.done) return;
    this.done = true;
    const duration = Math.min(this.planned, this.elapsed());
    this.backend?.end?.().catch(() => {});
    this.cleanup();
    const summary = summarise(this.ticks, {
      id: Array.from(crypto.getRandomValues(new Uint8Array(4)), (b) => b.toString(16).padStart(2, '0')).join(''), at: Date.now(), mode: this.mode, backend: this.backend.kind === 'mock' ? this.backend.mode : 'server',
      reason, duration, planned: this.planned, messages: this.messages, micAvailable: this.mode === 'sample' || !!this.hasMic,
    });
    store.save(summary);
    this.on.onEnd(summary);
  }

  // Leaves without results (navigation away).
  abort() { if (!this.done) { this.done = true; this.backend?.end?.().catch(() => {}); this.cleanup(); } }

  cleanup() {
    this.timers.forEach((t) => { clearTimeout(t); clearInterval(t); });
    this.timers = [];
    this.face?.stop();
    this.mic?.stop();
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.video) this.video.srcObject = null;
    this.face = this.mic = this.stream = null;
  }
}
