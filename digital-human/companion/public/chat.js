import {loadPreferences,savePreference} from "./preferences.js?v=32";
import * as lake from "./lake.js?v=32";
import {HandsFree} from "./call.js?v=29";
import {monitorReady,monitorEvent,monitorStart,monitorEnd} from "./inspector.js?v=29";
import {Otter,nightLevel,praisesOtter} from "./rig.js?v=31";
import {createRenderer,loadArt} from "./render.js?v=31";
import {backdrop,lighting,contact} from "./scene.js?v=31";
import {StreamingPlayer} from "./audio.js?v=29";

/** Resolve one companion control by ID. */
function element(id){return document.getElementById(id)}
const otter=new Otter(), player=new StreamingPlayer();
const stage=element("stage"),actor=element("actor"),water=element("water"),lights=element("lights");
const reflection=water.getContext("2d"),brush=lights.getContext("2d");
const field=element("text"),mic=element("mic"),panel=element("panel");
const voice=element("voice"),send=element("send"),stop=element("stop");
const decoder=new TextDecoder(),encoder=new TextEncoder();
let socket,rate=16000,online=false,canRecord=false,canSpeak=false;
const preferences=loadPreferences();
let active="",done=false,readAloud=preferences.readAloud,answer=null,noticeTimer,recording=null;
const messages=element("messages"),latest=element("latest");
const preview=element("preview"),sample=new Audio();
let joyStart=0,started=false,following=true;
let praised=false,allowPraise=false;
let speechFailed=false,receivedSpeech=false;
const motionPreference=matchMedia("(prefers-reduced-motion: reduce)");

let reply="",last=performance.now();

let takeSerial=0;
const call=new HandsFree(player,{
 notify,
 available:()=>{
  if(recording||!online||!canRecord||!canSpeak)return false;
  stopPreview();takeSerial++;
  if(otter.phase==="typing")otter.rest();
  return true;
 },
 busy:()=>Boolean(active),
 muteState:muted=>state(muted?"麦克风已静音":"我在听"),
 start:()=>{
  // Silence this tab immediately, then signal cancellation using the old turn ID.
  if(active)finish(true);
  otter.listen();state("在听你说",true);
 },
 hear:voiced=>otter.hear(voiced),
 submit:pcm=>submit(pcm),
 discard:()=>{otter.rest();state("我在听")},
 stop:()=>finish(true)
});

/** Update the status without changing subtitles or driving a new pose. */
function state(label,busy=false){
 element("state").textContent=label;
 document.body.dataset.state=busy?"busy":"idle";
}
/** Show a transient, non-blocking interaction hint. */
function notify(message){
 const box=element("notice");
 box.textContent=message;box.hidden=false;
 clearTimeout(noticeTimer);
 noticeTimer=setTimeout(()=>{box.hidden=true},2400);
}
/** Keep the newest bubble visible unless the reader scrolled up. */
function follow(force=false){
 if(force)following=true;
 if(following)messages.scrollTop=messages.scrollHeight;
 latest.hidden=following;
}
let previousHeight=0;
messages.onscroll=()=>{
 // Resizing the viewport also emits a scroll event on some browsers.
 if(messages.clientHeight!==previousHeight){
  previousHeight=messages.clientHeight;follow();return;
 }
 following=messages.scrollHeight-messages.clientHeight-messages.scrollTop<26;
 latest.hidden=following;
};
latest.onclick=()=>follow(true);
new ResizeObserver(()=>{
 previousHeight=messages.clientHeight;follow();
}).observe(messages);
/** Append a local-only message and return the streaming text node. */
function remember(name,text){
 const row=document.createElement("p"),who=document.createElement("b");
 const content=document.createElement("span");
 if(name==="我")row.className="user";
 who.textContent=name;content.textContent=text;
 row.append(who,content);messages.append(row);
 follow(name==="我");
 return content;
}
/** Put the player and controls back in sync after natural or forced completion. */
function finish(interrupted=false){
 const previous=active;
 // Wait until all scheduled samples finish and suppress obsolete or muted errors.
 if(previous&&!interrupted&&readAloud&&speechFailed){
  notify(receivedSpeech?"部分语音未能合成，可查看完整文字":"语音未能合成，可查看文字");
 }
 speechFailed=false;receivedSpeech=false;
 praised=false;allowPraise=false;
 active="";player.reset();done=false;otter.speaking=false;otter.level=0;
 if(interrupted&&previous&&socket.readyState===WebSocket.OPEN){
  socket.send(JSON.stringify({type:"stop",id:previous}));
  answer?.parentElement.classList.add("interrupted");
 }
 if(previous){lake.ended(interrupted);}
 if(previous)monitorEnd(interrupted?"stop":"complete");
 answer?.parentElement.classList.remove("speaking");
 answer=null;stop.hidden=true;send.hidden=false;

 state(!online?"连接中…":call.live?.muted?"麦克风已静音":"我在听");
 started=false;
 if(interrupted)otter.rest();
 else otter.settle();
 call.ready();
}
/** Start a fresh request and tag both text and binary messages with its UUID. */
function submit(value){
 if(!online){notify("正在连接，请稍候");return}
 takeSerial++;
 stopPreview();player.speed=+element("speed").value;
 finish(true);active=crypto.randomUUID();reply="";
 lake.resetCaptions();
 praised=typeof value==="string"&&praisesOtter(value);
 monitorStart(typeof value!=="string");
 stop.hidden=false;send.hidden=true;
 const voiced=readAloud&&canSpeak;
 if(voiced)player.resume().catch(()=>notify("播放不可用，已保留文字"));
 otter.think();call.waiting(false);
 if(typeof value==="string"){
  lake.liveText("我",value);remember("我",value);state("想一想",true);
  socket.send(JSON.stringify({type:"user_message",id:active,text:value,voice:voiced}));
 }else{
  state("识别中",true);
  socket.send(new Blob([encoder.encode(active+(voiced?"1":"0")),value]));
 }
}
/** Route only the current turn, including queued PCM arriving after an interrupt. */
function receive(event){
 if(typeof event.data!=="string"){
  if(!active||!readAloud||event.data.byteLength<=36)return;
  if(decoder.decode(new Uint8Array(event.data,0,36))!==active)return;
  const samples=new Int16Array(event.data,36);
  // Let the smile settle before the first syllable without blocking text.
  const lead=otter.celebrating?(joyStart+950-performance.now())/1000:0;
  lake.scheduled(player.pushPCM(samples,rate,lead));
  receivedSpeech=true;
  return;
 }
 const item=JSON.parse(event.data);
 if(item.type==="ready"){
  online=true;canRecord=item.asr;canSpeak=item.tts;rate=item.rate;
  preview.disabled=!item.expressive;
  element("engine").textContent=item.expressive?"Qwen3-TTS":"未连接";
  element("hint").textContent=item.expressive?"音色已锁定，语速调整从下一次回复生效":"语音暂不可用，已保留文字";
  send.disabled=false;mic.disabled=!canRecord;voice.disabled=!canSpeak;
  call.button.disabled=!canRecord||!canSpeak;
  state("我在听");
  monitorReady(item,data=>socket.send(JSON.stringify(data)),notify);
  if(!canSpeak)notify("本地语音未就绪，暂用文字");
  return;
 }
 if(item.type==="memory_mode"){
  if(!item.error){
   if(item.action==="erase"){otter.reserved=false;lake.support({level:0});lake.resetCaptions()}
   if(item.changed||["erase","basic","delete","edit"].includes(item.action))otter.clearTone();
   if(item.welcome?.caring&&!active)otter.carry({care:.34,joy:0});
  }
  monitorEvent(item);return;
 }
 if(!active||item.id!==active)return;
 monitorEvent(item);
 if(item.type==="trace"&&item.step==="safety"){
  lake.support(item);
  otter.reserved=item.level>0||Boolean(item.boundaries?.length);
  allowPraise=!otter.reserved&&!item.direct&&!item.exact_memory;
 }
 switch(item.type){
  case "cue":lake.subtitle(item.content);break;
  case "transcript":
   praised=praisesOtter(item.content);
   lake.liveText("我",item.content);
   remember("我",item.content);state("想一想",true);break;
  case "emotion":{
   otter.react(item.avatar_expression,Math.min(.9,item.intensity??.65),item.motion,item.presence);
   if(praised&&allowPraise&&["neutral","warm","soft","calm","shy","joy"].includes(item.avatar_expression)){
    otter.appreciate();
   }
   if(otter.celebrating){
    joyStart=performance.now();
    state("替你开心",true);
   }
   break;
  }
  case "listening":finish(false);break;
  case "speech_error":speechFailed=true;break;
  case "text":
   if(!answer){answer=remember("栖光","");if(!otter.celebrating)state("在回应你",true)}
   reply+=item.content;lake.liveText("栖光",reply);answer.textContent=reply;follow();break;
  case "done":done=true;break;
  case "error":notify(item.content);finish(true);break;
 }
}
/** Reconnect locally without replaying any user message. */
function connect(){
 socket=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/ws");
 socket.binaryType="arraybuffer";socket.onmessage=receive;
 socket.onclose=()=>{
  online=false;send.disabled=true;mic.disabled=true;call.button.disabled=true;
  call.close(false);takeSerial++;
  if(recording)endRecording(true);
  otter.clearTone();finish(true);monitorEnd("offline");state("正在重连");setTimeout(connect,2000);
 };
}
/** Render the V9 layers at a bounded pixel density. */
function resizeStage(){
 const scale=Math.min(stage.clientWidth*devicePixelRatio/1800,1.25);
 if(actor.width===Math.round(1800*scale)&&actor.height===Math.round(1100*scale))return;
 for(const canvas of [water,actor,lights]){
  canvas.width=Math.round(1800*scale);canvas.height=Math.round(1100*scale);
 }
 for(const context of [reflection,brush])context.setTransform(scale,0,0,scale,0,0);
}
/** Repaint the static lake on viewport changes, independently of panel toggles. */
function resize(){
 resizeStage();
 backdrop(element("sky"));
}
/** Convert a pointer location to the V9 reference space. */
function point(event){
 const rect=stage.getBoundingClientRect();
 return [(event.clientX-rect.left)*1800/rect.width,(event.clientY-rect.top)*1100/rect.height];
}
/** Hit-test ears in local head space, then check the fixed tail and lamp. */
function hit(left,top){
 if(Math.hypot(left-otter.lampX,(top-otter.lampY)*.66)<96)return "lamp";
 const dx=left-otter.faceX,dy=top-otter.faceY;
 const cosine=Math.cos(otter.headAngle),sine=Math.sin(otter.headAngle);
 const localX=dx*cosine+dy*sine,localY=dy*cosine-dx*sine;
 if(Math.hypot(Math.abs(localX)-260,localY+47)<54)return "ear";
 if(Math.hypot(dx,dy*1.12)<282)return "head";
 if(Math.hypot(left-1298,(top-876)*1.65)<103)return "tail";
 return "";
}
/** Load the local rig, follow the playback clock and paint each frame. */
async function animate(){
 resize();
 const art=await loadArt();
 let renderer=createRenderer(actor,art);
 actor.onwebglcontextlost=event=>event.preventDefault();
 actor.onwebglcontextrestored=()=>{renderer=createRenderer(actor,art)};
 let checkClockAt=0;
 /** Advance the mouth envelope using scheduled PCM, including gaps between sentences. */
 function frame(now){
  const delta=Math.min(.12,(now-last)/1000);last=now;
  const playing=Boolean(player.audible);
  if(active&&done&&!player.active)finish();
  const level=playing?Math.min(1,player.amplitude()*2.35):0;
  otter.level+=(level-otter.level)*(1-Math.exp(-delta*(level>otter.level?40:19)));
  otter.speaking=playing;
  // Read only the active recording. Playback and idle states never use the microphone.
  if(recording?.meter)sampleVoice(recording);
  // Keep the response expression through PCM gaps and the last scheduled sample.
  if(playing&&!started){
   started=true;monitorEnd("playing");state("正在说话",true);call.waiting(true);
   answer?.parentElement.classList.add("speaking");
  }
  // Read the same UTC+8 clock used by the calendar, at most once per minute.
  if(now>=checkClockAt){
   otter.night=nightLevel((Date.now()/3600000+8)%24);checkClockAt=now+60000;
  }
  lake.showCaption(now);
  otter.quiet=document.body.classList.contains("still");
  otter.reduced=motionPreference.matches;
  otter.step(delta);otter.paint(renderer,art);
  contact(reflection,actor,otter.time);
  lighting(brush,otter.time,otter.lampX,otter.lampY,otter.light,otter.time-otter.fireAt,otter.sparkle,otter.visitor);
  requestAnimationFrame(frame);
 }
 requestAnimationFrame(frame);
}
new ResizeObserver(resizeStage).observe(stage);
window.addEventListener("resize",()=>{resize();follow()});
stage.onpointermove=event=>{
 const [left,top]=point(event);
 otter.lookX=Math.tanh((left-otter.faceX)/720);
 otter.lookY=Math.tanh((top-otter.faceY)/690);
 otter.focusUntil=otter.time+2.1;
 stage.style.cursor=hit(left,top)?"pointer":"default";
};
stage.onpointerleave=()=>{otter.focusUntil=0};
stage.onpointerdown=event=>{
 const [left,top]=point(event);
 const target=hit(left,top);
 if(!target)return;
 otter.touch(target,left<otter.faceX?-1:1);
 if(target==="lamp"&&!otter.subdued)notify("送你一盏小小的星光");
};
element("composer").onsubmit=event=>{
 event.preventDefault();
 if(field.value.trim()&&online&&!recording&&!call.live){submit(field.value.trim());field.value=""}
};
field.oninput=()=>{
 // Give immediate visual feedback without transmitting the user's draft.
 if(!active&&!recording&&online){
  if(field.value.trim())otter.typeInput();
  else otter.rest();
 }
 send.hidden=Boolean(active&&!field.value.trim());
 stop.hidden=!send.hidden;
};
field.onblur=()=>{
 if(otter.phase==="typing")otter.rest();
};
stop.onclick=()=>finish(true);
/** Persist one deliberate change; private sessions can continue without storage. */
function rememberSetting(key,value){
 const saved=savePreference(key,value);
 const note=element("preference-note");
 note.textContent=saved?"设置已保存在此浏览器":"无法保存设置，当前页面仍可使用";
 note.hidden=false;
 note.classList.toggle("unavailable",!saved);
 if(!saved&&!element("panel").open)notify(note.textContent);
}
/** Reflect the current read-aloud preference without starting any playback. */
function paintVoice(){
 voice.setAttribute("aria-pressed",String(readAloud));
 voice.title=readAloud?"关闭朗读":"开启朗读";voice.setAttribute("aria-label",voice.title);
}
paintVoice();
voice.onclick=()=>{
 readAloud=!readAloud;
 paintVoice();
 if(!readAloud){
  player.reset();lake.resetCaptions();if(reply)lake.liveText("栖光",reply);answer?.parentElement.classList.remove("speaking");
  if(active&&reply){state("在回应你",true)}
 }
 else player.resume().catch(()=>notify("暂时无法播放声音"));
 notify(readAloud?"已开启朗读":"已关闭朗读");
 rememberSetting("readAloud",readAloud);
};
/** Stop the approved sample before a turn or when closing settings. */
function stopPreview(){
 sample.pause();preview.textContent="试听";
}
sample.onended=stopPreview;
preview.onclick=async()=>{
 if(!sample.paused){stopPreview();return}
 if(player.active||active){element("hint").textContent="等这条回复结束后再试听";return}
 element("hint").textContent="音色已锁定，语速调整从下一次回复生效";
 sample.src="/puff.wav";
 sample.volume=player.volume;sample.playbackRate=1;
 try{await sample.play();preview.textContent="停止"}
 catch{element("hint").textContent="试听暂时不可用"}
};
for(const id of ["history","settings"]){
 element(id).onclick=()=>{
  if(call.live)call.close();
  element("heading").textContent=element(id).title;
  element("controls").hidden=id!=="settings";
  element("expanded").hidden=id!=="history";
  if(id==="history")element("expanded").append(messages);
  panel.showModal();if(id==="history")follow(true);
 };
}
panel.onclose=()=>{
 stopPreview();
 if(messages.parentNode===element("expanded")){
  element("feed").prepend(messages);follow(true);
 }
};
element("close").onclick=()=>panel.close();
panel.onclick=event=>{if(event.target===panel&&event.clientX<panel.getBoundingClientRect().left)panel.close()};
/** Restore real playback and rig controls before the first frame, then save edits. */
function bindPreference(key,apply){
 const input=element(key);
 const checkbox=input.type==="checkbox";
 if(checkbox)input.checked=preferences[key];
 else input.value=String(preferences[key]);
 /** Update the live control and accessible value without altering a queued speech rate. */
 function update(){
  const value=checkbox?input.checked:input.valueAsNumber;
  apply(value);
  if(!checkbox){
   const label=key==="speed"?value+"×":Math.round(value)+"%";
   element(key+"-value").textContent=label;
   input.setAttribute("aria-valuetext",label);
  }
  return value;
 }
 update();
 input.addEventListener(checkbox?"change":"input",()=>rememberSetting(key,update()));
}
bindPreference("volume",value=>{player.setVolume(value/100);sample.volume=player.volume});
// The submit handler freezes the speed for each reply, including queued packets.
bindPreference("speed",value=>{if(!active)player.speed=value});
bindPreference("autonomous",value=>{otter.autonomous=value});
bindPreference("track",value=>{otter.follow=value});
/** Tap the authorised stream for local energy only. Never route it to speakers. */
function attachMeter(take){
 try{
  const context=player.ensure();
  const meter=context.createAnalyser();
  meter.fftSize=1024;
  take.samples=new Float32Array(meter.fftSize);
  take.floor=.003;
  take.source=context.createMediaStreamSource(take.stream);
  take.source.connect(meter);
  take.meter=meter;
 }catch{
  take.source?.disconnect();
  // An unavailable analyser should never cancel recording.
 }
}
/** Estimate voice activity from the frame RMS and a slowly varying noise floor. */
function sampleVoice(take){
 take.meter.getFloatTimeDomainData(take.samples);
 let power=0;
 for(const value of take.samples)power+=value*value;
 const rms=Math.sqrt(power/take.samples.length);
 const threshold=Math.max(.009,take.floor*2.6);
 if(rms<threshold)take.floor+=.06*(rms-take.floor);
 otter.hear(rms>=threshold);
}
/** Ask for microphone access only while the user holds the record button. */
async function beginRecording(){
 if(recording||call.live||!online||!canRecord)return;
 if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder){
  notify("当前浏览器不支持录音，请使用文字");return;
 }
 if(active)finish(true);
 else otter.rest();
 const take={chunks:[],cancelled:false,serial:++takeSerial};
 recording=take;document.dispatchEvent(new Event("capture-change"));
 // Resume on the user gesture even in text mode. The analyser has no speaker output.
 try{player.resume().catch(()=>{})}catch{/* MediaRecorder can work without a meter. */}
 try{
  const stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,channelCount:1}});
  if(recording!==take){stream.getTracks().forEach(track=>track.stop());return}
  take.stream=stream;
  const recorder=new MediaRecorder(stream);
  take.recorder=recorder;
  recorder.ondataavailable=event=>take.chunks.push(event.data);
  recorder.onstop=async()=>{
   if(take.cancelled)return;
   try{
    const bytes=await new Blob(take.chunks).arrayBuffer();
    const decoder=new OfflineAudioContext(1,1,16000);
    const decoded=await decoder.decodeAudioData(bytes);
    const samples=decoded.getChannelData(0);
    if(samples.length<5600)throw Error("short recording");
    const pcm=Int16Array.from(samples,value=>Math.round(32767*Math.max(-1,Math.min(1,value))));
    if(take.serial===takeSerial&&!active&&!recording&&!call.live&&online)submit(pcm.buffer);
   }catch{if(take.serial!==takeSerial)return;notify("请按住麦克风说完一句话再松开");if(!active&&!recording)state("我在听")}
  };
  recorder.start();take.start=performance.now();
  attachMeter(take);
  mic.classList.add("on");otter.listen();state("松开发送",true);
  take.timer=setTimeout(()=>endRecording(false),29000);
 }catch{
  if(recording===take)endRecording(true);
  notify("无法使用麦克风，可继续文字聊天");
 }
}
/** Stop the recorder and release every device track, including cancellation paths. */
function endRecording(cancelled){
 const take=recording;
 if(!take)return;
 recording=null;document.dispatchEvent(new Event("capture-change"));take.cancelled=cancelled;
 clearTimeout(take.timer);mic.classList.remove("on");
 if(take.recorder?.state==="recording")take.recorder.stop();
 take.source?.disconnect();take.meter?.disconnect();
 take.stream?.getTracks().forEach(track=>track.stop());
 if(!take.recorder&&!cancelled)notify("按住麦克风说话，松开发送");
 state("我在听");otter.rest();
}
mic.onpointerdown=event=>{
 if(event.button!==0)return;
 event.preventDefault();mic.setPointerCapture(event.pointerId);beginRecording();
};
mic.onpointerup=()=>endRecording(false);
mic.onpointercancel=()=>endRecording(true);
mic.oncontextmenu=event=>event.preventDefault();
mic.onkeydown=event=>{if(event.code==="Space"&&!event.repeat){event.preventDefault();beginRecording()}};
mic.onkeyup=event=>{if(event.code==="Space")endRecording(false)};
window.addEventListener("blur",()=>endRecording(true));
window.addEventListener("keydown",event=>{
 if(event.key==="Escape"&&!document.querySelector("dialog[open]")){
  if(call.live)call.close();
  else if(recording)endRecording(true);
  else if(active)finish(true);
 }
});
// Never keep listening or playing a preview behind the memory editor.
document.addEventListener("book-opening",()=>{
 if(call.live)call.close();
 if(recording)endRecording(true);
 stopPreview();
 if(panel.open)panel.close();
});
lake.initLake({
 mix:preferences.mix,saveMix:values=>rememberSetting("mix",values),
 player,actor:otter,notify,busy:()=>Boolean(active),capturing:()=>Boolean(recording||call.live),
 stop:()=>{stopPreview();takeSerial++;if(recording)endRecording(true);if(call.live)call.close();if(active)finish(true)}
});
/** Refresh voice availability after an independent service restart, without resending turns. */
async function refreshVoice(){
 if(!online||active||recording||call.live||document.hidden)return;
 const current=socket;
 try{
  const response=await fetch("/health",{cache:"no-store",signal:AbortSignal.timeout(5200)});
  if(!response.ok)return;
  const health=await response.json();
  if(current!==socket||!online||active||recording||call.live)return;
  if(canSpeak===health.tts&&canRecord===health.asr)return;
  canSpeak=health.tts;canRecord=health.asr;
  mic.disabled=!canRecord;voice.disabled=!canSpeak;preview.disabled=!health.expressive;
  call.button.disabled=!canRecord||!canSpeak;
  element("engine").textContent=health.expressive?"Qwen3-TTS":"未连接";
  element("hint").textContent=canSpeak?"音色已锁定，语速调整从下一次回复生效":"语音暂不可用，已保留文字";
  notify(canSpeak?"本地语音已就绪":"本地语音恢复中，可继续文字聊天");
 }catch{/* The socket reconnects independently. */}
}
setInterval(refreshVoice,8000);
document.addEventListener("visibilitychange",refreshVoice);
connect();
animate().catch(error=>{console.error(error);notify("角色加载失败，请刷新重试")});
