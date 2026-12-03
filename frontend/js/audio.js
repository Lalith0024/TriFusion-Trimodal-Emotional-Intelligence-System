// Microphone capture: AudioWorklet -> rolling 3 s buffer -> 16 kHz int16 clips. Audio is never stored.
import { AUDIO_CLIP_S, AUDIO_RATE, SILENCE_RMS } from './config.js';

// Averaging decimation (also handles non-integer ratios such as 44.1 kHz -> 16 kHz).
export function resample(input, fromRate, toRate = AUDIO_RATE) {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate, out = new Float32Array(Math.floor(input.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const a = Math.floor(i * ratio), b = Math.max(a + 1, Math.min(input.length, Math.floor((i + 1) * ratio)));
    let s = 0;
    for (let j = a; j < b; j++) s += input[j];
    out[i] = s / (b - a);
  }
  return out;
}

export function toInt16LE(float32) {
  const view = new DataView(new ArrayBuffer(float32.length * 2));
  for (let i = 0; i < float32.length; i++) {
    const v = Math.max(-1, Math.min(1, float32[i]));
    view.setInt16(i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
  }
  return view.buffer;
}

export class MicRecorder {
  // onClip({ silent, rms, pcm }) is called every AUDIO_CLIP_S seconds; pcm is an ArrayBuffer (int16 LE, 16 kHz mono) or null when silent.
  constructor(onClip) { this.onClip = onClip; }

  async start(stream) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new Ctx({ latencyHint: 'interactive' });
    await this.ctx.audioWorklet.addModule(new URL('./pcm-worklet.js', import.meta.url).href);
    const clipLen = Math.round(this.ctx.sampleRate * AUDIO_CLIP_S);
    let buf = new Float32Array(clipLen), n = 0;
    this.source = this.ctx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
    this.node = new AudioWorkletNode(this.ctx, 'pcm-tap', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, channelCountMode: 'explicit' });
    this.node.port.onmessage = ({ data }) => {
      for (let i = 0; i < data.length; i++) {
        buf[n++] = data[i];
        if (n === clipLen) {
          const clip = resample(buf, this.ctx.sampleRate);
          let sq = 0;
          for (let j = 0; j < clip.length; j++) sq += clip[j] * clip[j];
          const rms = Math.sqrt(sq / clip.length), silent = rms < SILENCE_RMS;
          this.onClip({ silent, rms, pcm: silent ? null : toInt16LE(clip) });
          buf = new Float32Array(clipLen); n = 0;
        }
      }
    };
    this.mute = this.ctx.createGain();
    this.mute.gain.value = 0; // keeps the graph pulling without playing the mic back
    this.source.connect(this.node).connect(this.mute).connect(this.ctx.destination);
    if (this.ctx.state === 'suspended') await this.ctx.resume();
  }

  stop() {
    if (this.node) this.node.port.onmessage = null;
    this.source?.disconnect(); this.node?.disconnect(); this.mute?.disconnect();
    this.ctx?.close().catch(() => {});
    this.ctx = this.node = this.source = null;
  }
}
