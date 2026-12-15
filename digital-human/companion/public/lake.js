/** Local-only companion controls. Microphone access remains owned by the call UI. */
const by=id=>document.getElementById(id);
const body=document.body;
const activeClass=name=>body.classList.contains(name);
const hide=(id,flag)=>{by(id).hidden=flag};
const pressed=(id,flag)=>by(id).setAttribute("aria-pressed",String(flag));
const label=(id,text)=>{by(id).querySelector("span").textContent=text};
let controls,fadeTimer,exitAfterQuiet=false;
let risk=0,route="",caption="",speaker="",captionUntil=0;
let nextCue="",lastCaption="";
const cues=[];

/** Create a seamless, quiet stereo soundscape using local noise, wavelets and chirps. */
function soundBuffer(context,kind){
 const seconds=12,rate=context.sampleRate;
 const buffer=context.createBuffer(2,rate*seconds,rate);
 for(let channel=0;channel<2;channel++){
  const data=buffer.getChannelData(channel);
  let low=0,mid=0;
  for(let i=0;i<data.length;i++){
   const time=i/rate,phase=time*Math.PI*2/seconds;
   const white=Math.random()*2-1;
   low+=.018*(white-low);
   mid+=.105*(white-mid);
   let sample=0;
   if(kind===0){
    const swell=.48+.23*Math.sin(3*phase+channel*.68)+.14*Math.sin(5*phase);
    sample=swell*(.65*low+.25*(mid-low));
   }else if(kind===1){
    sample=low*(.55+.22*Math.cos(phase*2+channel*.73)+.15*Math.cos(phase*3));
   }else{
    const local=(time+.42*channel)%3;
    const chirp=local%.17;
    if(local<.63&&chirp<.098){
     sample=.034*Math.sin(2*Math.PI*(2530+160*channel+410*chirp)*chirp)*
      Math.sin(Math.PI*chirp/.098)**2*Math.sin(Math.PI*local/.68);
    }
   }
   data[i]=sample*Math.min(1,time*12,(seconds-time)*12);
  }
 }
 return buffer;
}

const bands=[];
const sliders=Array.from(document.querySelectorAll("#mix input"));
/** Smooth gain changes and silence all local ambience during capture. */
function applyMix(){
 let enabled=false;
 sliders.forEach((slider,index)=>{
  const value=Number(slider.value);
  slider.nextElementSibling.textContent=value?value+"%":"关";
  enabled||=value>0;
  const band=bands[index];
  if(!band)return;
  const {gain,context}=band;
  const mute=document.hidden||controls.capturing()||risk>=3;
  const level=mute?0:value/100*(controls.busy()?.18:.55);
  gain.gain.setTargetAtTime(level,context.currentTime,.13);
 });
 const waiting=enabled&&sliders.some((slider,index)=>Number(slider.value)>0&&!bands[index]);
 by("mix-resume").hidden=!waiting;
 by("ambience").classList.toggle("lit",enabled&&!waiting);
}
/** Allocate audio only in direct response to a sound control. */
async function mix(){
 try{
  await controls.player.resume();
  const context=controls.player.ctx;
  sliders.forEach((slider,index)=>{
   if(!Number(slider.value)||bands[index])return;
   const source=context.createBufferSource(),gain=context.createGain();
   source.buffer=soundBuffer(context,index);
   source.loop=true;gain.gain.value=0;
   source.connect(gain).connect(context.destination);source.start();
   bands[index]={source,gain,context};
  });
  applyMix();
 }catch{controls.notify("无法开启环境音，请检查浏览器的音频权限")}
}

/** Keep the live transcript visible until the reader has stopped interacting. */
function wake(){
 clearTimeout(fadeTimer);
 body.classList.remove("lake-faded");
 if(activeClass("immersed")&&!controls.busy()&&!risk){
  fadeTimer=setTimeout(()=>{
   if(!controls.busy()&&!risk&&!document.querySelector("dialog[open]")&&
      !by("text").value&&!by("feed").matches(":hover,:focus-within"))
    body.classList.add("lake-faded");
  },6500);
 }
}
/** Set the immersive layout independently of native browser fullscreen support. */
function immerse(on){
 if(on&&activeClass("observing"))by("collapse-monitor").click();
 body.classList.toggle("immersed",on);
 hide("lake-tools",!on);pressed("immerse",on);
 by("immerse").title=on?"退出沉浸":"沉浸陪伴";
 by("immerse").setAttribute("aria-label",by("immerse").title);
 label("immerse",on?"退出":"沉浸");
 if(!on){
  if(document.fullscreenElement)document.exitFullscreen().catch(()=>{});
  exitAfterQuiet=false;quiet(false);
 }
 wake();
}
/** Keep the safety strip reachable, stopping playback and capture in quiet mode. */
function quiet(on){
 if(on){
  exitAfterQuiet=!activeClass("immersed");
  immerse(true);
  controls.stop();
 }
 body.classList.toggle("still",on);
 by("sit").hidden=on||risk>=3;
 pressed("still",on);label("still",on?"继续聊天":"安静陪伴");
 hide("still-note",!on);hide("lake-caption",true);
 if(!on&&exitAfterQuiet){exitAfterQuiet=false;immerse(false)}
 applyMix();wake();
}

/** Provide user-controlled, editable wording; no messages leave the browser. */
function openHelp(){
 controls.stop();
 const third=route.startsWith("third_party");
 by("help-title").textContent=third?"一起确认对方的安全":"找人聊聊";
 hide("help-urgent",!third);
 by("help-urgent").textContent=third?
  "如果对方正面临危险，请立即联系当地紧急救援，并请身边能安全到场的人陪伴对方。":"";
 by("help-body").textContent=third?"可以联系对方信任的同学、家人或学校值班人员，请他们一起确认情况。":
  "可以找一位信任的朋友、家人、辅导员，或联系学校心理中心。想开口却不知道怎么说时，可以用下面这段话。";
 by("draft").value=third?"我有点担心一位朋友现在的安全。你方便帮忙一起确认一下吗？":
  risk>=3?"我现在需要有人陪着我。请尽快联系我，帮我一起寻求现实中的支持。":
  "我这两天有点难熬。你有空听我说几句，或者陪我坐一会儿吗？";
 by("copy-status").textContent="仅供复制，不会自动发送";
 by("help").showModal();
}

/** Update only the current level; resolved conversations do not retain a warning. */
export function support(item){
 risk=item.level;route=item.support||"";
 body.dataset.risk=String(risk);
 const third=route.startsWith("third_party");
 by("care-title").textContent=risk>=3?(third?"先确认对方是否安全，有紧急危险请联系当地救援。":
  "如有紧急危险，请立即联系当地急救或救援人员。"):risk===2?
  "你不用一个人撑着。":"想歇一会儿也可以。";
 by("sit").hidden=risk>=3||activeClass("still");
 by("rest-care").hidden=risk>=3;
 hide("support",risk<1);
 controls.actor.subdued=risk>=2;
 if(risk>=2){
  controls.actor.fireAt=-100;
  if(activeClass("observing")&&matchMedia("(max-width:860px)").matches)by("collapse-monitor").click();
 }
 if(risk>=3){body.classList.remove("lake-faded");if(activeClass("still"))quiet(false)}
 applyMix();wake();
}
/** Discard old playback markers on a new turn or an interruption. */
export function resetCaptions(){
 nextCue="";cues.length=0;caption="";speaker="";lastCaption="";
 captionUntil=0;hide("lake-caption",true);applyMix();wake();
}
/** Buffer the exact spoken text until its first PCM packet is scheduled. */
export function subtitle(text){
 nextCue=text;
}
/** Pair a sentence with the Web Audio clock, respecting speed and initial delay. */
export function scheduled(time){
 if(!nextCue||!Number.isFinite(time))return;
 cues.push({time,text:nextCue});nextCue="";
}
/** Update fallback text while silent or waiting for the first spoken segment. */
export function liveText(name,text){
 if(lastCaption&&name==="栖光")return;
 speaker=name;caption=text;captionUntil=performance.now()+7000;
}
/** At a natural end leave the final subtitle readable briefly. */
export function ended(interrupted){
 if(interrupted)resetCaptions();
 else{captionUntil=performance.now()+4300;applyMix();wake()}
}
/** Refresh visible captions only on changed content. */
export function showCaption(now){
 const context=controls.player.ctx;
 while(cues.length&&context&&context.currentTime>=cues[0].time){
  caption=cues.shift().text;speaker="栖光";lastCaption=caption;
 }
 const call=activeClass("in-call");
 const available=call||activeClass("immersed");
 const visible=available&&!activeClass("still")&&caption&&
  (controls.busy()||now<captionUntil);
 if(!visible){if(!by("lake-caption").hidden)hide("lake-caption",true);return}
 const displayed=caption.length>86?("…"+caption.slice(-85)):caption;
 if(by("caption-copy").textContent!==displayed){
  by("caption-copy").textContent=displayed;
  by("caption-name").textContent=speaker;
  by("caption-copy").scrollTop=by("caption-copy").scrollHeight;
 }
 hide("lake-caption",false);
}
/** Connect the room to the existing recording, player and panel controls. */
export function initLake(hooks){
 controls=hooks;
 by("immerse").onclick=()=>immerse(!activeClass("immersed"));
 by("still").onclick=()=>quiet(!activeClass("still"));
 by("sit").onclick=()=>quiet(true);
 by("outreach").onclick=openHelp;
 by("rest-care").onclick=()=>hide("support",true);
 by("full").onclick=async()=>{
  try{
   if(document.fullscreenElement)await document.exitFullscreen();
   else await document.documentElement.requestFullscreen();
  }catch{controls.notify("当前浏览器不支持全屏，已保留沉浸视图")}
 };
 document.addEventListener("fullscreenchange",()=>{
  pressed("full",!!document.fullscreenElement);
  label("full",document.fullscreenElement?"退出全屏":"全屏");
 });
 by("ambience").onclick=()=>by("sounds").showModal();
 by("settings-audio").onclick=()=>{by("panel").close();by("sounds").showModal()};
 by("settings-help").onclick=()=>{by("panel").close();openHelp()};
 by("copy").onclick=async()=>{
  try{
   await navigator.clipboard.writeText(by("draft").value);
   by("copy-status").textContent="已复制，请自行选择联系人发送";
  }catch{by("draft").select();by("copy-status").textContent="已选中文字，可手动复制"}
 };
 by("help").onclose=()=>{by("draft").value=""};
 for(const button of document.querySelectorAll("[data-dismiss]")){
  button.onclick=()=>button.closest("dialog").close();
 }
 // Restore just the mix levels. Only a sound control can start the audio graph.
 sliders.forEach((slider,index)=>{slider.value=String(hooks.mix[index])});
 applyMix();
 /** Save slider and preset changes, including an explicit all-off choice. */
 function changeMix(){
  const levels=sliders.map(slider=>Number(slider.value));
  hooks.saveMix(levels);
  applyMix();
  if(levels.some(value=>value>0))mix();
 }
 by("mix-resume").onclick=mix;
 for(const slider of sliders)slider.oninput=changeMix;
 by("mix-night").onclick=()=>{
  sliders.forEach((slider,index)=>{slider.value=[46,27,12][index]});changeMix();
 };
 by("mix-off").onclick=()=>{for(const slider of sliders)slider.value=0;changeMix()};
 document.addEventListener("visibilitychange",applyMix);
 document.addEventListener("capture-change",applyMix);
 document.addEventListener("call-layout",event=>{
  body.classList.toggle("in-call",event.detail);applyMix();wake();
 });
 for(const event of ["pointermove","pointerdown","keydown","wheel","focusin"]){
  document.addEventListener(event,wake,{passive:true});
 }
 by("monitor-toggle").addEventListener("click",()=>{
  if(activeClass("immersed"))immerse(false);
 });
 document.addEventListener("keydown",event=>{
  if(event.key!=="Escape"||document.querySelector("dialog[open]"))return;
  if(activeClass("still"))quiet(false);
  else if(activeClass("immersed")&&!document.fullscreenElement)immerse(false);
 });
}
