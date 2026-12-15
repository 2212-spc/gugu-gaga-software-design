/** Run life-like behavior at different frame rates without models or a microphone. */
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {Otter,praisesOtter} from "../public/rig.js";

const art=JSON.parse(readFileSync(new URL("../public/art/registration.json",import.meta.url),"utf8"));
for(const text of ["栖光，你也太可爱了吧","你真好！","小海獭真棒","我觉得你真的很温柔","你好贴心啊","谢谢你，你真懂我"])
 assert(praisesOtter(text),text);
for(const text of ["你好","你好呀！","你可爱吗？","你真的好棒个鬼","你说我可爱吗","你不是很可爱","我朋友说你很可爱","我考上了","我的小猫真可爱","我觉得自己很羞愧"])
 assert(!praisesOtter(text),text);

/** Advance fixed frames and check face, mouth and stage anchoring invariants. */
function advance(actor,seconds,fps){
 let face=null;
 const renderer={kind:"WebGL 2",start(){},draw(name,...parameters){
  if(name==="face3")face=parameters.at(-1);
  if(name==="rock")assert.deepEqual(parameters.slice(0,2),[900,963]);
  if(name==="embrace")assert.deepEqual(parameters.slice(0,2),[900,701]);
  for(const value of parameters)if(typeof value==="number")assert(Number.isFinite(value));
 }};
 for(let i=0;i<Math.round(seconds*fps);i++){
  actor.step(1/fps);actor.paint(renderer,art);
  assert(face.closed>=0&&face.closed<=1&&face.blush>=0&&face.blush<=1);
  assert(Math.abs(face.irisX)<=13.01&&Math.abs(face.irisY)<15);
  assert(actor.cradle>=0&&actor.cradle<=1);
 }
 return face;
}

for(const fps of [24,30,60,120]){
 const actor=new Otter();
 advance(actor,4.6,fps);
 assert.equal(actor.idleAction,"lamp");
 assert(actor.headY>.65&&actor.cradle>.25);
 assert(advance(actor,.05,fps).irisY>10);
 advance(actor,1.8,fps);
 assert.equal(actor.idleAction,"");
 actor.beginAction("fly",-1);advance(actor,2.1,fps);
 assert(actor.visitor.opacity>.9&&actor.headX<-.6&&actor.headY<0);
 actor.typeInput();advance(actor,.61,fps);
 assert(actor.visitor.opacity<.02&&actor.flyLook<.015&&actor.phase==="typing");
 for(let i=0;i<12;i++){actor.typeInput();advance(actor,.18,fps)}
 assert(actor.anticipation>.78);
 actor.think();actor.react("warm",.8,null);actor.appreciate();actor.settle();
 const shy=advance(actor,.88,fps);
 assert(shy.blush>.93&&shy.closed>.96&&actor.cradle>.55);
 actor.listen();advance(actor,.55,fps);
 assert(actor.bashful<.03&&actor.blush<.03);
 actor.rest();actor.beginAction("sky",-1);advance(actor,.84,fps);
 assert(actor.headY<-.45);
 actor.focusUntil=actor.time+2;actor.lookX=.9;advance(actor,.7,fps);
 assert(actor.headX>.62&&!actor.idleAction);
 for(const field of ["subdued","reserved","reduced","autonomous"]){
  const protectedActor=new Otter();
  protectedActor[field]=field!=="autonomous";
  advance(protectedActor,18,fps);
  assert(!protectedActor.idleAction&&!protectedActor.visitor.opacity);
  protectedActor.react("warm",.8,null);protectedActor.appreciate();advance(protectedActor,.8,fps);
  assert.equal(protectedActor.blush,0);
 }
 const awake=new Otter();awake.touch("ear",1);
 assert(advance(awake,.11,fps).earBias>14);
 awake.touch("tail",1);assert(awake.tailAt>=0);
 awake.touch("lamp",1);advance(awake,.12,fps);assert(awake.light>1.45);
 const reference=new Otter();advance(reference,awake.time,fps);
 assert(Math.abs(reference.faceY-awake.faceY)<.6);
 const longIdle=new Otter();
 const seen=new Set();
 for(let i=0;i<160;i++){advance(longIdle,.5,fps);if(longIdle.idleAction)seen.add(longIdle.idleAction)}
 assert(seen.has("lamp")&&seen.has("fly"));
 console.log(fps,"fps: idle gestures, attention, touch, compliment, protection and recovery passed");
}
