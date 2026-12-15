// Local endpoint detector. All timing parameters count 20 ms frames at 16 kHz.
const FRAME = 320;
const PRE_ROLL = 13;
const MAX_FRAMES = 1420;

/** Compare residual playback with the microphone across up to 200 ms of room delay. */
function playbackMatch(samples, reference) {
  let power = 0;
  for (let index = 0; index < FRAME; index += 6) power += samples[index] ** 2;
  if (power < .0001) return false;
  // Subsample the dot product but search each possible delay, including inverted phase.
  for (let offset = reference.length - FRAME; offset >= 0; offset--) {
    let product = 0, energy = 0;
    for (let index = 0; index < FRAME; index += 6) {
      const value = reference[offset + index];
      energy += value * value;
      product += samples[index] * value;
    }
    if (energy > .00015 && product * product > .83 * power * energy) return true;
  }
  return false;
}

export class TurnDetector {
  /** Accept callbacks for tentative ducking, confirmed onset, metering and final PCM. */
  constructor(events) {
    this.events = events;
    this.reference = new Float32Array(FRAME * 11);
    this.floor = .002;
    this.tail = 0;
    this.reset();
  }

  /** Drop only this utterance; keep ambient noise and speaker delay history. */
  reset() {
    this.frames = [];
    this.speaking = false;
    this.candidate = 0;
    this.voiced = 0;
    this.quiet = 0;
    this.ducked = false;
  }

  /** Read one paired mic/reference packet. Never send reference samples to ASR. */
  push(packet, playing = false) {
    const mic = packet.subarray(0, FRAME);
    const output = packet.subarray(FRAME);
    this.reference.copyWithin(0, FRAME);
    this.reference.set(output, this.reference.length - FRAME);
    let power = 0, outputPower = 0, difference = 0, sum = 0;
    for (let index = 0; index < FRAME; index++) {
      power += mic[index] ** 2;
      sum += mic[index];
      outputPower += output[index] ** 2;
      if (index) difference += (mic[index] - mic[index - 1]) ** 2;
    }
    const rms = Math.sqrt(Math.max(0, power / FRAME - (sum / FRAME) ** 2));
    if (outputPower > .0001) this.tail = 11;
    else if (this.tail) this.tail--;
    const overlap = playing || this.tail > 0;
    const gate = Math.max(overlap ? .011 : .007, this.floor * (overlap ? 3.2 : 2.45));
    // Reject DC, high-frequency clicks and delayed copies of our own speech.
    const echo = this.tail > 0 && rms > .004 && playbackMatch(mic, this.reference);
    const voice = !echo && rms >= gate && difference < power * 1.28 &&
      difference > power * .00065;
    if (!overlap && !this.speaking && !voice) {
      this.floor += .04 * (Math.min(.018, rms) - this.floor);
    }
    this.events.level(Math.min(1, rms * 9), voice);
    const stored = new Int16Array(FRAME);
    if (!echo) {
      for (let index = 0; index < FRAME; index++) {
        stored[index] = Math.round(Math.max(-1, Math.min(1, mic[index])) * 32767);
      }
    }
    this.frames.push(stored);
    if (!this.speaking) {
      if (this.frames.length > PRE_ROLL) this.frames.shift();
      this.candidate = voice ? this.candidate + 1 : Math.max(0, this.candidate - 1);
      const duck = this.candidate >= 2 && playing;
      if (duck !== this.ducked) {
        this.ducked = duck;
        this.events.duck(duck);
      }
      if (this.candidate < (overlap ? 5 : 4)) return;
      this.speaking = true;
      this.voiced = this.candidate;
      this.events.start();
      this.events.duck(false);
      this.ducked = false;
    } else if (voice) {
      this.voiced++;
      this.quiet = 0;
    } else {
      this.quiet++;
    }
    // Give short phrases extra room for hesitation; keep brief intra-sentence pauses.
    const wait = this.voiced < 32 ? 48 : 37;
    if (this.quiet < wait && this.frames.length < MAX_FRAMES) return;
    const count = this.frames.length - Math.max(0, this.quiet - 8);
    const pcm = new Int16Array(count * FRAME);
    for (let index = 0; index < count; index++) pcm.set(this.frames[index], index * FRAME);
    const accepted = this.voiced >= 8;
    this.reset();
    this.events.end(accepted ? pcm.buffer : null);
  }
}
