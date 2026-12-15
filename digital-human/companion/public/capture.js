// This processor has a silent output. Port packets stay in the current page.
class CallCapture extends AudioWorkletProcessor {
  /** Allocate a 20 ms mono frame for the mic and a synchronous playback reference. */
  constructor() {
    super();
    this.frame = new Float32Array(640);
    this.position = 0;
    this.phase = 0;
    this.micSum = 0;
    this.refSum = 0;
    this.count = 0;
  }

  /** Average each source interval into 16 kHz samples without per-block clock drift. */
  process(inputs, outputs) {
    const mic = inputs[0][0], reference = inputs[1][0];
    const silent = outputs[0][0];
    silent.fill(0);
    for (let index = 0; index < silent.length; index++) {
      this.micSum += mic?.[index] ?? 0;
      this.refSum += reference?.[index] ?? 0;
      this.count++;
      this.phase += 16000;
      if (this.phase < sampleRate) continue;
      this.phase -= sampleRate;
      this.frame[this.position] = this.micSum / this.count;
      this.frame[320 + this.position] = this.refSum / this.count;
      this.count = this.micSum = this.refSum = 0;
      if (++this.position === 320) {
        this.port.postMessage(this.frame, [this.frame.buffer]);
        this.frame = new Float32Array(640);
        this.position = 0;
      }
    }
    return true;
  }
}
registerProcessor("qiguang-call", CallCapture);
