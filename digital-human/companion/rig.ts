import type {Art,Renderer} from "./render.js";
const {sin,cos,exp}=Math;
export const moods=[
 ["自然","open","smile",0],["开心","happy","laugh",.11],["倾听","open","part",-.12],
 ["关切","sad","down",.15],["惊讶","alert","oh",.19],["困倦","soft","press",-.08],
] as const;

/** Clamp to unit interval. */
function unit(value:number){return Math.min(1,Math.max(0,value))}
/** Analytical damped oscillation for a one-shot impulse. */
function kick(age:number,speed:number){return sin(age*speed)*exp(-age*3.8)}
/** Smoothly enter and leave a single gesture, with an optional plateau. */
function gesture(age:number,attack:number,hold:number,release:number){
 const amount=unit(Math.min(age/attack,(attack+hold+release-age)/release));
 return amount*amount*(3-2*amount);
}
/** The night ramp uses Shanghai wall time, including the midnight crossover. */
export function nightLevel(hour:number){
 const clock=hour<12?hour+24:hour;
 const amount=unit(Math.min((clock-22.5)/3,(30.5-clock)/2));
 return amount*amount*(3-2*amount);
}
/** Recognize direct praise locally. Ignore quotations, negation and third-person reports. */
export function praisesOtter(input:string):boolean{
 const text=input.replace(/\s+/g,"");
 if(!text||/不是|不太|一点也不|并不|根本不|才不|别以为|别人说|他说|她说|你说|夸我|[？?]|吗|个鬼|才怪|一点都不|我朋友|我同学|我的猫|别人的|[“”「」"]/.test(text))return false;
 return /(?:^|[，。！？!?,、~～呀啊哇])(?:我觉得|我发现|感觉)?(?:你|栖光|小海獭|小栖|小海懒)(?:呀|啊)?[，,]?(?:你)?(?:真是|真的|也太|好|太|特别|真|很|超|超级|实在|非常|最|有点|这么|这么的|真心|是个|是|小|的){0,5}(?:可爱|温柔|贴心|治愈|聪明|好看|漂亮|萌|暖心|棒|乖|懂我|善解人意|好暖|真好|真不错)/.test(text)||
  /(?:栖光[，,]?我好喜欢你|谢谢你[，,]?你(?:真好|好温柔|好贴心))/.test(text);
}
type Presence={care:number;joy:number};
/** Keep deterministic rig time separate from browser time and interaction state. */
export class Otter{
 headX=0;headY=0;headAngle=0;
 // The same simulation clock drives the gaze target, head and the firefly on the light layer.
 autonomous=true;reduced=false;quiet=false;reserved=false;
 idleAction:"lamp"|"fly"|"sky"|"listen"|""="";
 lastAction="";actionAt=-100;nextAction=3.4;side=1;
 visitor={x:0,y:0,opacity:0,side:1};flyLook=0;lampLook=0;skyLook=0;curiosity=0;
 blush=0;praiseAt=-100;bashful=0;shySide=1;shySmile=0;
 touchSide=0;earSide=0;earFlickAt=-100;tailAt=-100;
 accentSide=1;phraseLean=0;anticipation=0;typingStart=0;
 /** Start one bounded action in the seated pose, with a quiet interval before another. */
 beginAction(action:"lamp"|"fly"|"sky"|"listen",side:number){
  if(this.subdued||this.reserved||this.reduced||!this.autonomous||this.phase!=="idle")return;
  this.idleAction=action;this.lastAction=action;this.actionAt=this.time;
  this.side=side<0?-1:1;
  this.nextAction=this.time+(action==="fly"?5:3.2)+(this.quiet?8:4.8)+Math.random()*4.4;
 }
 /** Keep leisure gestures out of conversation, even if the last utterance was very short. */
 turnBack(){
  this.idleAction="";
  this.nextAction=Math.max(this.nextAction,this.time+(this.quiet?8:4.2));
 }
 /** Accept a compliment only after the local safety and response strategy have passed. */
 appreciate(){
  if(!this.autonomous||this.subdued||this.reserved||this.phase!=="reply")return;
  this.praiseAt=this.time;this.shySide*=-1;
  this.earFlickAt=this.time+.25;this.earSide=this.shySide;
 }
 /** Route a touch to one local action without overriding a reply or moving the torso. */
 touch(target:string,side:number){
  if(target==="lamp"){if(!this.subdued)this.lampAt=this.time;return}
  if(this.reduced||this.subdued||this.reserved||(this.phase!=="idle"&&this.phase!=="linger")||this.speaking)return;
  this.turnBack();
  this.lastWake=this.time;
  if(target==="head"){
   this.touchSide=side;this.pat();
  }else if(target==="ear"){
   this.earSide=side;this.earFlickAt=this.time;this.blink();
  }else if(target==="tail")this.tailAt=this.time;
 }
 /** Select a different idle event; leave long quiet spaces, especially at night. */
 chooseAction(){
  const options=["lamp","fly","sky","listen"] as const;
  const pool=options.filter(name=>name!==this.lastAction&&
   !(this.quiet&&name==="listen")&&!(this.gentle>.2&&name==="fly"));
  const action=!this.lastAction?"lamp":
   this.lastAction==="lamp"&&this.gentle<=.2?"fly":pool[Math.floor(Math.random()*pool.length)];
  this.beginAction(action,action==="sky"?-1:Math.random()<.5?-1:1);
 }
 /** Ease a single gaze target in and out. Hands, ears and eyelids trail the eyes. */
 updateLife(delta:number,pointer:boolean){
  const now=this.time;
  const calm=this.subdued||this.reserved;
  const available=this.autonomous&&!this.reduced&&!calm;
  const engaged=this.phase!=="idle"||this.speaking||pointer||now-this.tapAt<2||
   now-this.lampAt<1.65||now-this.tailAt<2||this.drowsy>.34||this.gentle>.35;
  if(!available||engaged)this.turnBack();
  else if(!this.idleAction&&now>=this.nextAction)this.chooseAction();
  const age=now-this.actionAt;
  const action=this.idleAction;
  const ease=1-exp(-delta*10);
  const lamp=action==="lamp"?gesture(age,.52,1.08,.95):0;
  const sky=action==="sky"?gesture(age,.57,1.26,.84):0;
  const listen=action==="listen"?gesture(age,.34,.67,.66):0;
  const fly=action==="fly"?gesture(age-.38,.43,2.53,.92):0;
  this.lampLook+=(lamp-this.lampLook)*ease;
  this.skyLook+=(sky-this.skyLook)*ease;
  this.curiosity+=(listen-this.curiosity)*ease;
  this.flyLook+=(fly-this.flyLook)*ease;
  // A small rising arc, a hover by the ear, then an outward turn into the dark.
  if(action==="fly"){
   const approach=gesture(age,.98,1.36,1.88);
   const rise=gesture(age,2.45,.8,3.8);
   this.visitor.x=900+this.side*(545-176*approach+23*sin(age*4.6));
   this.visitor.y=445-306*rise+21*sin(age*4.35+.32)+9*cos(age*6.6);
   this.visitor.side=this.side;
   this.visitor.opacity=gesture(age,.58,2.82,.92);
  }else this.visitor.opacity*=exp(-delta*8);
  if(age>(action==="fly"?4.36:2.84))this.idleAction="";
  const elapsed=now-this.praiseAt;
  const shy=available?gesture(elapsed,.45,.97,1.21):0;
  const tint=available?gesture(elapsed,.46,1.82,1.1):0;
  const smile=available?gesture(elapsed-.36,.28,.38,.42):0;
  this.bashful+=(shy-this.bashful)*ease;
  this.shySmile+=(smile-this.shySmile)*ease;
  this.blush+=(tint-this.blush)*ease;
  const drafting=available&&this.phase==="typing"&&now-this.lastInput<.52;
  const interest=drafting?unit((now-this.typingStart-.44)/1.24):0;
  this.anticipation+=(interest-this.anticipation)*(1-exp(-delta*4.2));
  const phrase=available&&this.phase==="reply"?
   this.accentSide*gesture(now-this.emphasisAt,.26,.28,.54):0;
  this.phraseLean+=(phrase-this.phraseLean)*ease;
 }

 // Turn gestures can finish independently of the longer-lived emotional posture.
 care=0; joy=0; cradle=0; gentle=0; radiant=0; night=0; drowsy=0;
 fireAt=-100; sparkle=0; lastWake=0; nextYawn=24; yawnAt=-100;
 /** Apply the server's current tone without snapping the visible pose. */
 carry(tone:Presence){
  this.care=unit(tone.care);this.joy=unit(tone.joy);
 }
 /** Clear private carry-over after a disconnect or a memory reset. */
 clearTone(){
  this.carry({care:0,joy:0});this.fireAt=-100;
  this.lastWake=this.time;this.praiseAt=-100;this.reserved=false;this.turnBack();
 }
 /** Relax toward rest, preserving subtle eye contact through the next input. */
 updatePresence(delta:number){
  const now=this.time;
  if(this.phase!=="reply"){
   this.care*=exp(-delta/68);this.joy*=exp(-delta/52);
  }
  const attentive=this.subdued||this.phase!=="idle"||this.speaking||now-this.tapAt<3||now-this.lampAt<2;
  if(attentive)this.lastWake=now;
  const quiet=unit((now-this.lastWake-3)/15);
  const sleep=this.night*quiet*(1-this.care)*(1-this.joy);
  this.drowsy+=(sleep-this.drowsy)*(1-exp(-delta*(attentive?9:.64)));
  if(this.drowsy>.6&&now>=this.nextYawn&&!attentive){
   this.yawnAt=now;this.nextYawn=now+44+Math.random()*30;
  }
  if(attentive){
   this.yawnAt=-100;this.nextYawn=Math.max(this.nextYawn,now+23);
  }
  this.gentle+=(this.care-this.gentle)*(1-exp(-delta*3.4));
  this.radiant+=(this.joy-this.radiant)*(1-exp(-delta*(this.care>.2?10:3.1)));
  const arm=unit((this.care-.065)/.76);
  const hold=arm*arm*(3-2*arm);
  const squeeze=Math.max(hold*(.96+.04*sin(now*1.96)),this.lampLook*.54,this.bashful*.88);
  this.cradle+=(squeeze-this.cradle)*(1-exp(-delta*(squeeze>this.cradle?2.45:1.7)));
  const wave=gesture(now-this.fireAt,.45,3.15,2.4);
  this.sparkle=wave*unit(this.radiant*1.6);
 }
 subdued=false; celebrating=false; level=0; responseStrength=1; nodAt=-10;
 // Use simulation seconds for visible pose transitions. The player owns reply completion.
 phase:"idle"|"typing"|"listening"|"thinking"|"reply"|"linger"="idle";
 entered=0; lastInput=-10; lastSound=-10; phraseStart=-10; speechStart=-10;
 nodSize=0; earAt=-10; emphasisAt=-10; glanceAt=-10;
 attentive=0; speakingBeat=0; nextAccent=0; pausePending=false;
 typedSincePause=0; replyStyle="neutral"; heardSpeech=false; holdFor=0;
 /** Change pose without resetting the current blend or moving the feet. */
 setPose(index:number,weight:number){
  this.mood=index;this.responseStrength=unit(weight);
 }
 /** Cancel gestures belonging to an old turn while easing the face back to rest. */
 rest(){
  this.turnBack();
  this.praiseAt=-100;this.tailAt=-100;this.earFlickAt=-100;this.tapAt=-10;
  this.phase="idle";this.entered=this.time;
  this.pausePending=false;this.typedSincePause=0;
  this.heardSpeech=false;this.speechStart=-10;this.lastSound=-10;this.phraseStart=-10;
  this.glanceAt=-10;this.emphasisAt=-10;this.earAt=-10;
  this.celebrating=false;this.replyStyle="neutral";this.speakingBeat=0;
  this.setPose(0,1);
 }
 /** Make a single, rate-limited acknowledgment with a slightly delayed eyelid dip. */
 nod(size:number){
  if(this.time-this.nodAt<1.65)return;
  this.nodAt=this.time;this.nodSize=size;
  if(this.nextBlink-this.time<.65&&this.time-this.blinkAt>.85)this.blink();
 }
 /** A text edit draws a brief downward glance. No draft text enters the rig. */
 typeInput(){
  if(this.phase!=="typing"){
   this.rest();this.phase="typing";this.typingStart=this.time;this.setPose(2,.55);
   this.glanceAt=this.earAt=this.time;
  }else if(this.time-this.glanceAt>3.4)this.glanceAt=this.time;
  this.lastInput=this.time;this.typedSincePause++;
 }
 /** Start listening only after recording has actually begun. */
 listen(){
  this.rest();this.phase="listening";this.earAt=this.time;
  this.setPose(2,.78);
 }
 /** Track sustained local voice activity. Ignore noise bursts and nod in pauses. */
 hear(voiced:boolean){
  if(this.phase!=="listening")return;
  if(voiced){
   if(this.time-this.lastSound>.25)this.phraseStart=this.time;
   this.lastSound=this.time;
   if(this.time-this.phraseStart>.36)this.pausePending=true;
   if(this.time-this.phraseStart>3.2&&this.time-this.nodAt>3.7)this.nod(.68);
  }else if(this.pausePending&&this.time-this.lastSound>.22){
   this.nod(.93);this.pausePending=false;
  }
 }
 /** Keep eye contact through the transition from input to the first reply event. */
 think(){
  this.rest();this.phase="thinking";this.setPose(2,.64);
 }
 /** Use the server's chosen response rather than copying the user's expression. */
 react(style:string,weight:number,motion:string|null,tone?:Presence){
  this.rest();this.phase="reply";this.replyStyle=style;
  this.celebrating=style==="joy"||style==="proud";
  this.carry(tone??{care:style==="concern"?.85:0,joy:this.celebrating?.85:0});
  this.earAt=this.time;this.nextAccent=this.time+1.65;
  if(this.celebrating){
   this.setPose(1,1);this.lampAt=this.fireAt=this.time;
  }else if(style==="concern")this.setPose(3,weight);
  else if(style==="surprise")this.setPose(4,weight);
  else if(style==="warm"||style==="shy"||style==="neutral")this.setPose(0,1);
  else this.setPose(2,weight);
  if(motion==="nod"||style==="listen"||style==="encourage")this.nod(.82);
 }
 /** Hold the response through its last syllable, or long enough to see a silent reply. */
 settle(){
  if(this.phase!=="reply"){this.rest();return}
  this.phase="linger";this.entered=this.time;
  this.holdFor=this.heardSpeech?(this.celebrating?1.65:1.18):(this.celebrating?2.85:1.9);
  this.holdFor=Math.max(this.holdFor,3.22-(this.time-this.praiseAt));
  if(this.celebrating&&this.heardSpeech)this.nod(.72);
 }
 /** Advance attention, expression accents and phrase boundaries without starting timers. */
 updateActing(delta:number){
  const now=this.time;
  // A short pause in a draft gets one nod. Leaving the draft restores idle motion.
  if(this.phase==="typing"){
   if(now-this.lastInput>.62&&this.typedSincePause>=2){
    this.nod(.72);this.typedSincePause=0;
   }
   if(now-this.lastInput>4.2)this.rest();
  }
  if(this.phase==="linger"&&now-this.entered>this.holdFor)this.rest();
  const attending=this.phase==="typing"||this.phase==="listening"||this.phase==="thinking";
  this.attentive+=((attending?1:0)-this.attentive)*(1-exp(-delta*5.5));
  // Follow slow changes in the real audio envelope, not every syllable.
  this.speakingBeat+=((this.speaking?this.level:0)-this.speakingBeat)*(1-exp(-delta*5));
  if(this.phase!=="reply"||(!this.speaking&&!this.heardSpeech))return;
  if(!this.heardSpeech){
   this.heardSpeech=true;this.speechStart=now;this.nextAccent=now+1.35;
  }
  if(this.speaking&&this.level>.125){
   if(now-this.lastSound>.21)this.phraseStart=now;
   this.lastSound=now;
   if(now-this.phraseStart>.43)this.pausePending=true;
  }
  if(this.pausePending&&now-this.lastSound>.17){
   this.pausePending=false;
   if(now>=this.nextAccent){
    this.nextAccent=now+2.05+Math.random()*.68;
    this.emphasisAt=now;this.accentSide*=-1;
    this.nod(this.celebrating?.83:this.subdued?.34:.45+unit(this.speakingBeat)*.24);
    if(!this.reduced&&now-this.blinkAt>2.85&&this.nextBlink-now<1.45)this.blink();
   }
  }
 }
 /** Select a mouth aperture from the current local audio envelope. */
 voiceShape():string{
  if(this.celebrating){
   if(this.level<.075)return "smile";
   if(this.level<.24)return "part";
   return this.level<.55?"talk":"laugh";
  }
  if(this.level<.058){
   if(this.replyStyle==="concern")return "down";
   if(this.replyStyle==="warm"||this.replyStyle==="shy"||this.replyStyle==="encourage")return "smile";
   return "press";
  }
  if(this.level<.23)return "part";
  if(this.level<.54)return "talk";
  if(this.level<.79)return "eh";
  return "aa";
 }
 time=0; gazeX=0; gazeY=0; lookX=0; lookY=0; focusUntil=0; mood=0;
 blend=[1,0,0,0,0,0]; speaking=false; blinkAt=-10; blinkScale=1; nextBlink=2; tapAt=-10; lampAt=-10;
 breath=1; drift=1; glow=1; follow=true; intensity=1; lipWidth=410;lipHeight=54;lipTime=0;
 faceX=900;faceY=296;lampX=900;lampY=682;light=1;
 /** Start an eyelid close-open cycle. */
 blink(){
  this.blinkAt=this.time;
  this.blinkScale=1+.65*this.blend[5];
  this.nextBlink=this.time+2.5+Math.random()*3.3;
 }
 /** Trigger immediate visible feedback for touching the head. */
 pat(){if(!this.subdued)this.tapAt=this.time;this.blink()}
 /** Advance smooth tracking and blend weights by elapsed simulation seconds. */
 step(delta:number){
  this.time+=delta;
  const now=this.time;
  this.updateActing(delta);
  const active=this.follow&&now<this.focusUntil;
  this.updateLife(delta,active);
  this.updatePresence(delta);
  if(now>=this.nextBlink)this.blink();
  const weight=1-exp(-delta*16);
  const followWeight=1-exp(-delta*4.3);
  // Briefly look toward the input, then face the speaker. Keep mouse tracking subtle.
  const glance=gesture(now-this.glanceAt,.18,.22,.43);
  const focus=this.attentive;
  const drift=this.phase==="idle"?1:.46;
  const movement=active?1-.7*focus:drift;
  const horizontal=active?this.lookX:sin(now*.76)*.21;
  const vertical=active?this.lookY:cos(now*.6)*.14;
  const flyX=(this.visitor.x-900)/410;
  const flyY=(this.visitor.y-281)/260;
  const away=Math.max(this.flyLook,this.skyLook,this.lampLook,this.curiosity,this.bashful);
  const eyeX=horizontal*movement*(1-away)+this.flyLook*flyX-.66*this.skyLook+
   .42*this.side*this.curiosity+.37*this.shySide*this.bashful+.12*this.phraseLean;
  const eyeY=vertical*movement*(1-away)+.49*glance-.12*focus+this.flyLook*flyY-
   .81*this.skyLook+.95*this.lampLook+.68*this.bashful+.14*this.anticipation;
  this.gazeX+=(Math.max(-1,Math.min(1,eyeX))-this.gazeX)*weight;
  this.gazeY+=(Math.max(-1,Math.min(1,eyeY))-this.gazeY)*weight;
  this.headX+=(this.gazeX-this.headX)*followWeight;
  this.headY+=(this.gazeY-this.headY)*followWeight;
  const restWeight=this.mood===0?1:1-this.responseStrength;
  const soft=this.gentle*.50,glad=this.radiant*.37;
  const sleep=this.drowsy*.68;
  const undertone=[Math.max(0,1-soft-glad-sleep),glad,0,soft,0,sleep];
  for(let index=0;index<this.blend.length;index++){
   const target=restWeight*undertone[index]+
    (index===this.mood&&index!==0?this.responseStrength:0);
   this.blend[index]+=(target-this.blend[index])*(1-exp(-delta*9));
  }
 }
 /** Position each layer with the head and lamp as child anchors of the seated body. */
 paint(renderer:Renderer,art:Art){
  const now=this.time, touch=now-this.tapAt, pulse=now-this.lampAt;
  const bounce=kick(touch,12)*.65, cheer=this.blend[1], sleepy=this.blend[5];
  const inhale=sin(now*1.58+.16*sin(now*.5))*this.breath;
  // Keep the foot contacts stationary and move the chest, head and hands relative to them.
  const focus=this.attentive;
  const sway=8*sin(now*.94)*this.drift*(1-.62*focus);
  const nod=this.nodSize*gesture(now-this.nodAt,.21,.045,.38);
  const accent=gesture(now-this.emphasisAt,.115,.1,.36);
  const warm=this.replyStyle==="warm"||this.replyStyle==="shy";
  const beat=this.speakingBeat;
  const bob=-3.6*cheer*sin(now*3.8)*(this.celebrating?1:.12)-10*bounce;
  const lift=gesture(now-this.entered,.23,.12,.45);
  const cheek=gesture(touch,.16,.27,.47);
  const earTime=now-this.earFlickAt;
  const flick=gesture(earTime,.08,.03,.16)+.64*gesture(earTime-.24,.07,.02,.16);
  const cling=this.bashful,inspect=this.lampLook,fly=this.flyLook,stargaze=this.skyLook;
  const lean=this.side*(.126*fly+.122*this.curiosity+.059*inspect)-.084*stargaze;
  const chest=inhale*6-bob*.48;
  this.lampX=900;this.lampY=671-chest-25*this.cradle;
  // The pulse has a short attack and a soft fade, independent of pose and breathing.
  const flare=(1-exp(-pulse*16))*exp(-pulse*1.85);
  const shimmer=this.sparkle*(.96+.24*cos((now-this.fireAt)*4.1));
  this.light=(.91+.09*sin(now*2.3)+flare*2.25+shimmer+.22*this.cradle+.19*inspect+.18*this.blush)*this.glow;
  renderer.start();
  renderer.draw("rock",900,963,1365,348,0);
  // Keep secondary motion at the tip and let the root stay pinned behind the haunch.
  const tailAge=now-this.tailAt;
  const wag=gesture(tailAge,.15,.62,.63)*sin(10.6*tailAge)*32;
  const tailLift=gesture(tailAge,.22,.36,.65)*20+19*cling+11*fly;
  const tail=(this.subdued||this.reserved||this.reduced?4:18)*sin(now*1.8)*this.drift;
  renderer.draw("tail",1193,880,422,180,.12,1,tail+wag-tailLift);
  renderer.draw("embrace",900,701,838,620,0,1,0,chest,undefined,this.cradle);
  let tilt=-.018+.028*sin(now*1.1)*this.drift+.026*this.headX+.106*bounce;
  for(let index=0;index<moods.length;index++)tilt+=this.blend[index]*moods[index][3]*this.intensity;
  // Keep nods in head space. The torso, lamp and rock do not rise with them.
  tilt+=.024*nod-.019*focus*sin(now*1.48)+.034*cheer*accent;
  const warmth=warm?gesture(now-this.earAt,.36,60,.7)*
   (this.phase==="linger"?1-unit((now-this.entered)/this.holdFor):1):0;
  tilt+=.055*warmth+lean+.126*this.shySide*cling+.063*this.phraseLean+
   .065*this.anticipation+.082*cheek*this.touchSide+.045*this.earSide*gesture(earTime,.19,.1,.43);
  if(this.replyStyle==="thinking")tilt-=.034*lift;
  this.headAngle=tilt;
  this.faceX=900+sway+5*this.headX+this.side*(16*fly+7*this.curiosity)-11*stargaze+
   9*cling*this.shySide+10*cheek*this.touchSide+4*this.phraseLean;
  this.faceY=305+bob-7*inhale+4*this.headY+sleepy*11;
  this.faceY+=this.cradle*9+nod*17+focus*4-5.8*beat-8*this.blend[4]*lift;
  // The head tips toward the lantern; do not translate the seated body or feet.
  this.faceY+=23*inspect+15*cling-11*stargaze+7*fly*this.headY+4*this.anticipation;
  const scale=.456*(1+.013*focus+.012*this.anticipation);
  const blinkAge=(now-this.blinkAt)/this.blinkScale;
  // Accelerate gently into contact and take a little longer to open again.
  const phase=unit(Math.min(blinkAge/.088,(.265-blinkAge)/.14));
  const close=phase*phase*(3-2*phase);
  const yawnPhase=this.speaking?0:gesture(now-this.yawnAt,.65,.50,.96);
  const yawn=this.drowsy*yawnPhase;
  const squeeze=gesture(touch,.10,.40,.31);
  // Attach the muzzle and mouth to the very same head-space transform as the painted nose.
  const yaw=renderer.kind==="Canvas 2D"?0:13*this.headX;
  const pitch=renderer.kind==="Canvas 2D"?0:8*this.headY+6*nod+4*inspect+2*cling;
  // The opening smile unfolds into eye contact. Pauses and the ending bring it back.
  const firstSmile=this.phase==="linger"&&this.heardSpeech?0:
   1-unit((now-this.entered-1.17)/.38);
  const spokenSmile=this.heardSpeech?gesture(now-this.speechStart,.19,.37,.35):0;
  const closingSmile=this.phase==="linger"&&this.heardSpeech
   ?gesture(now-this.entered,.22,.54,.45):0;
  const smile=Math.max(cheer,squeeze,.35*warmth,.31*this.radiant,.92*this.blush,.26*inspect);
  const happyLids=cheer*(.105+.895*Math.max(firstSmile,spokenSmile,closingSmile,accent));
  const softLids=.065*focus+.085*nod+.13*warmth+.11*this.cradle;
  // Ease into a full close as the yawn opens and back to the relaxed resting pose.
  const yawnClose=unit(yawnPhase/.72);
  const relaxed=this.drowsy*(.45+.55*yawnClose*yawnClose*(3-2*yawnClose));
  const resting=Math.max(happyLids,squeeze,relaxed,softLids,.38*inspect,.17*cling,this.shySmile);
  const closed=resting+(1-resting)*close;
  renderer.draw("face3",this.faceX,this.faceY,1448*scale,1086*scale,tilt,1,0,0,{
   yaw,pitch,closed,smile,sleepy,concern:unit(this.blend[3]*(.86+.14*cos(now*2))+.13*focus+.17*this.gentle),
   surprise:this.blend[4]*(.58+.42*lift),
   irisX:this.gazeX*(8+5*fly+3*stargaze),
   irisY:(this.gazeY*(5+8*inspect+6*fly+5*stargaze)+nod*1.6)*(1-.65*sleepy),
   blush:this.blush,earBias:this.side*(8*this.curiosity+6*fly)+this.earSide*flick*21,
   twitch:6*kick(touch,29)+4*kick(now%6.6,21)+9*kick(now-this.earAt,18)+
    6*this.anticipation+4*this.curiosity+8*flick-6*cling
  });
  // Only one mouth is visible. Ease its bounds around the stationary upper lip.
  const target=this.speaking?this.voiceShape():
   squeeze>.5?"laugh":yawn>.43?"yawn":this.blush>.25?"smile":
   this.gentle>.32&&!this.celebrating&&this.mood!==3?"press":
   this.drowsy>.48?"press":
   this.phase==="typing"||this.phase==="listening"?"smile":
   this.celebrating&&happyLids<.65?"smile":
   this.replyStyle==="encourage"||this.replyStyle==="soft"?"smile":moods[this.mood][2];
  const position=art.regions[target].position!;
  const goalWidth=position[2]*(target==="smile"?1.09:1);
  const response=1-exp(-(now-this.lipTime)*(this.speaking?26:17));
  this.lipTime=now;
  this.lipWidth+=(goalWidth-this.lipWidth)*response;
  this.lipHeight+=(position[3]-this.lipHeight)*response;
  // During closure keep a narrow opening until the lip line can take over.
  const closing=position[3]<60&&this.lipHeight>69;
  const visible=closing?"part":target;
  /** Draw a muzzle feature around its top-center anchor in the rotating head space. */
  const feature=(id:string,top:number,width:number,height:number)=>{
   const localX=(750-724)*scale+yaw;
   const localY=(top+height/2-543)*scale+pitch;
   renderer.draw(id,this.faceX+localX*cos(tilt)-localY*sin(tilt),
    this.faceY+localX*sin(tilt)+localY*cos(tilt),width*scale,height*scale,tilt,1);
  };
  feature("bridge",652,36,84);
  feature(visible,723,this.lipWidth,this.lipHeight);
 }
}
