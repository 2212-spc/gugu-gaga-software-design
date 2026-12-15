// 栖光 · 流式 PCM 播放 + 音频包络
// 后端以 pcm_s16le 流式推送，前端按时间轴排程播放，并从采样点计算 RMS 包络驱动口型。

export class StreamingPlayer {
  constructor({ sampleRate = 24000 } = {}) {
    this.sampleRate = sampleRate;
    this.speed = 1;
    this.ctx = null;
    this.gain = null;
    this.nextTime = 0;
    this.firstTime = 0;
    this.sources = new Set();
    this.env = [];          // [{ t, v }]
    this.envCursor = 0;
    this.volume = 0.9;
    this.playing = false;
    this.onEnd = null;
  }

  ensure() {
    if (this.ctx) return this.ctx;
    const AC = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AC({ latencyHint: 'interactive' });
    this.gain = this.ctx.createGain();
    this.gain.gain.value = this.volume;
    this.gain.connect(this.ctx.destination);
    return this.ctx;
  }

  async resume() {
    const ctx = this.ensure();
    if (ctx.state === 'suspended') await ctx.resume();
  }

  setVolume(v) {
    this.volume = Math.max(0, Math.min(1, v));
    if (this.gain) this.gain.gain.value = this.volume;
  }

  reset() {
    this.stop();
    this.firstTime = 0;
    this.nextTime = 0;
    this.env.length = 0;
    this.envCursor = 0;
  }

  stop() {
    for (const s of this.sources) {
      try { s.stop(); } catch { /* noop */ }
    }
    this.sources.clear();
    this.nextTime = 0;
    this.playing = false;
    this.env.length = 0;
    this.envCursor = 0;
  }

  // pcm: Int16Array（24kHz 单声道）
  pushPCM(pcm, sampleRate = this.sampleRate, lead = 0) {
    const ctx = this.ensure();
    const n = pcm.length;
    if (!n) return;
    const buf = ctx.createBuffer(1, n, sampleRate);
    const ch = buf.getChannelData(0);
    let peak = 0;
    for (let i = 0; i < n; i++) {
      const v = pcm[i] / 32768;
      ch[i] = v;
      if (Math.abs(v) > peak) peak = Math.abs(v);
    }

    // Reserve an initial jitter buffer only once. Schedule contiguous packets sample-to-sample.
    const start = this.firstTime
      ? Math.max(this.nextTime, ctx.currentTime + 0.005)
      : ctx.currentTime + Math.max(0.13, lead);
    if (!this.firstTime) this.firstTime = start;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = this.speed;
    src.connect(this.gain);
    src.start(start);
    this.sources.add(src);
    src.onended = () => this.sources.delete(src);

    // 包络：每 20ms 一帧
    const frame = Math.max(1, Math.round(sampleRate * 0.02));
    for (let i = 0; i < n; i += frame) {
      let sum = 0;
      const end = Math.min(n, i + frame);
      for (let j = i; j < end; j++) sum += ch[j] * ch[j];
      const rms = Math.sqrt(sum / (end - i));
      const norm = Math.min(1, rms * 3.4);
      this.env.push({ t: start + i / sampleRate / this.speed, v: norm });
    }

    this.nextTime = start + buf.duration / this.speed;
    this.env.push({t:this.nextTime,v:0});
    this.playing = true;
    return start;
  }

  amplitude(now) {
    const t = now ?? (this.ctx ? this.ctx.currentTime : 0);
    const env = this.env;
    let v = 0;
    while (this.envCursor + 1 < env.length && env[this.envCursor + 1].t <= t) this.envCursor++;
    const cur = env[this.envCursor];
    if (cur) {
      const next = env[this.envCursor + 1];
      if (cur.t <= t) {
        if (next && t > next.t) v = next.v;
        else v = cur.v;
      }
    }
    return v;
  }

  /** Report playback only once the first scheduled sample has started. */
  get audible() {
    return this.active && this.ctx.currentTime >= this.firstTime;
  }

  get active() {
    return this.ctx && this.sources.size > 0;
  }
}
