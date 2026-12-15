import {TurnDetector} from "./turns.js?v=24";

let loaded = null;

/** Own one opt-in conversation and keep the existing hold-to-talk path independent. */
export class HandsFree {
  /** Bind only user-initiated access, explicit mute and teardown events. */
  constructor(player, events) {
    this.player = player;
    this.events = events;
    this.live = null;
    this.button = document.getElementById("call");
    this.mute = document.getElementById("mute-mic");
    this.label = document.getElementById("call-label");
    this.timer = document.getElementById("call-time");
    this.strip = document.getElementById("call-strip");
    this.form = document.getElementById("composer");
    this.button.onclick = () => this.live ? this.close() : this.open();
    this.mute.onclick = () => this.toggleMute();
    window.addEventListener("pagehide", () => this.close());
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && this.live) {
        this.close();
        this.events.notify("已离开通话页面，麦克风已关闭");
      }
    });
  }

  /** Toggle the call controls without changing the draft or the read-aloud preference. */
  paint(visible) {
    this.form.classList.toggle("calling", visible);
    this.strip.hidden = !visible;
    document.dispatchEvent(new CustomEvent("call-layout",{detail:visible}));
    const name = visible ? "结束通话" : "开启连续语音通话";
    this.button.title = name;
    this.button.setAttribute("aria-label", name);
    this.button.setAttribute("aria-pressed", String(visible));
    this.button.querySelector("span").textContent = visible ? "挂断" : "通话";
  }

  /** Return the microphone to live listening after the previous turn. */
  ready() {
    if (!this.live?.stream) return;
    this.label.textContent = this.live.muted ? "麦克风已静音" : "正在听你说";
    this.strip.dataset.mode = this.live.muted ? "muted" : "ready";
  }

  /** Display model activity without concealing the persistent microphone indicator. */
  waiting(speaking) {
    if (!this.live?.stream || this.live.muted) return;
    this.label.textContent = speaking ? "开口即可打断" : "正在接话";
    this.strip.dataset.mode = "reply";
  }

  /** Silence microphone tracks and discard any partial utterance immediately. */
  toggleMute() {
    const session = this.live;
    if (!session?.stream) return;
    session.muted = !session.muted;
    for (const track of session.stream.getAudioTracks()) track.enabled = !session.muted;
    this.mute.setAttribute("aria-pressed", String(session.muted));
    this.mute.title = session.muted ? "恢复麦克风" : "麦克风静音";
    this.mute.setAttribute("aria-label", this.mute.title);
    if (!this.events.busy()) this.events.muteState(session.muted);
    if (session.detector.speaking) this.events.discard();
    session.detector.reset();
    this.duck(false);
    this.ready();
    if (this.events.busy()) this.waiting(this.player.audible);
  }

  /** Ease the speaker down during a potential interruption and recover on a false start. */
  duck(lower) {
    const gain = this.player.gain?.gain;
    if (!gain) return;
    const now = this.player.ctx.currentTime;
    gain.cancelScheduledValues(now);
    gain.setValueAtTime(gain.value, now);
    gain.linearRampToValueAtTime(this.player.volume * (lower ? .22 : 1), now+.018);
  }

  /** Start a local capture graph after a deliberate click. Ignore late permission results. */
  async open() {
    if (this.live || !this.events.available()) return;
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
      this.events.notify("浏览器暂不支持连续通话，可按住麦克风说话");
      return;
    }
    const session = {muted:false};
    this.live = session;
    this.paint(true);
    this.label.textContent = "等待麦克风授权";
    this.timer.textContent = "00:00";
    this.mute.disabled = true;
    this.mute.setAttribute("aria-pressed","false");
    this.mute.title = "麦克风静音";
    this.mute.setAttribute("aria-label",this.mute.title);
    try {
      await this.player.resume();
      if (this.live !== session) return;
      const context = this.player.ctx;
      if (context.state !== "running" || context.sampleRate < 16000) throw Error("Audio unavailable");
      if (!loaded) {
        loaded = context.audioWorklet.addModule(new URL("./capture.js?v=24",import.meta.url))
          .catch(error => { loaded = null; throw error; });
      }
      await loaded;
      if (this.live !== session) return;
      const stream = await navigator.mediaDevices.getUserMedia({audio:{
        channelCount:1, echoCancellation:true, noiseSuppression:true, autoGainControl:true
      }});
      if (this.live !== session) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      session.stream = stream;
      session.detector = new TurnDetector({
        duck: lower => this.duck(lower),
        level: (level, voiced) => {
          if (session.detector.speaking) {
            this.strip.style.setProperty("--level", String(Math.max(.16, level)));
            this.events.hear(voiced);
          }
        },
        start: () => {
          this.events.start();
          this.label.textContent = "你在说话";
          this.strip.dataset.mode = "talking";
        },
        end: pcm => {
          this.ready();
          if (pcm) this.events.submit(pcm);
          else this.events.discard();
        }
      });
      session.source = context.createMediaStreamSource(stream);
      session.node = new AudioWorkletNode(context,"qiguang-call",{
        numberOfInputs:2, numberOfOutputs:1, outputChannelCount:[1],
        channelCount:1, channelCountMode:"explicit"
      });
      /** Release the stream if the device or capture processor fails. */
      const lost = () => {
        if (this.live !== session) return;
        this.close();
        this.events.notify("麦克风已断开，通话已结束");
      };
      stream.getAudioTracks()[0].onended = lost;
      session.node.onprocessorerror = lost;
      session.node.port.onmessage = event => {
        if (this.live === session && !session.muted) {
          session.detector.push(event.data, Boolean(this.player.audible));
        }
      };
      session.source.connect(session.node,0,0);
      this.player.gain.connect(session.node,0,1);
      session.tapped = true;
      session.node.connect(context.destination);
      this.mute.disabled = false;
      session.since = performance.now();
      session.clock = setInterval(() => {
        const seconds = Math.floor((performance.now() - session.since)/1000);
        this.timer.textContent = String(Math.floor(seconds/60)).padStart(2,"0")+
          ":"+String(seconds%60).padStart(2,"0");
      },1000);
      this.ready();
      if (this.events.busy()) this.waiting(this.player.audible);
      this.events.notify("开始通话，说完稍停即可 · 建议佩戴耳机");
    } catch (error) {
      if (this.live !== session) return;
      this.close(false);
      this.events.notify(error.name === "NotAllowedError" ?
        "未获得麦克风权限，仍可文字聊天" : "麦克风暂不可用，请检查设备");
    }
  }

  /** Invalidate callbacks before disconnecting only this call's nodes and tracks. */
  close(interrupt=true) {
    const session = this.live;
    if (!session) return;
    this.live = null;
    clearInterval(session.clock);
    session.stream?.getTracks().forEach(track => track.stop());
    session.source?.disconnect();
    if (session.tapped) this.player.gain.disconnect(session.node);
    session.node?.port.close();
    session.node?.disconnect();
    session.detector?.reset();
    this.duck(false);
    this.paint(false);
    if (interrupt && session.stream) this.events.stop();
  }
}
