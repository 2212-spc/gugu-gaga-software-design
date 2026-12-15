import {strict as assert} from "node:assert";
import {readFileSync} from "node:fs";
import {Otter} from "../public/rig.js";

const art=JSON.parse(readFileSync(new URL("../public/art/registration.json",import.meta.url),"utf8"));
let face,mouth;
const renderer={
 kind:"WebGL 2",
 /** Reset observed sprite names at the start of each frame. */
 start(){mouth="";},
 /** Check relevant draw commands against actual sprite data and fixed anchors. */
 draw(name,...values){
  if(name==="face3")face=values.at(-1);
  if(name==="rock")assert.deepEqual(values.slice(0,2),[900,963]);
  if(art.regions[name]?.src==="mouth")mouth=name;
  for(const value of values)if(typeof value==="number")assert(Number.isFinite(value));
 }
};
/** Advance simulated frames, optionally driving voice activity at the given rate. */
function advance(actor,seconds,fps,voice=null){
 for(let index=0;index<Math.round(seconds*fps);index++){
  if(voice!==null)actor.hear(voice);
  actor.step(1/fps);
  actor.paint(renderer,art);
  assert(face.closed>=0&&face.closed<=1);
  assert(mouth);
 }
}
for(const fps of [24,30,60,120]){
 const actor=new Otter();
 actor.nextBlink=1000;
 actor.typeInput();advance(actor,.3,fps);assert(actor.gazeY>.23);
 actor.typeInput();advance(actor,.85,fps);assert(actor.nodAt>0);
 const firstNod=actor.nodAt;
 advance(actor,4,fps);assert.equal(actor.phase,"idle");
 actor.listen();advance(actor,1,fps,false);assert.equal(actor.nodAt,firstNod);
 advance(actor,.12,fps,true);advance(actor,.32,fps,false);
 assert.equal(actor.nodAt,firstNod);
 advance(actor,.78,fps,true);advance(actor,.31,fps,false);
 assert(actor.nodAt>firstNod);
 const voiceNod=actor.nodAt;
 advance(actor,2,fps,false);assert.equal(actor.nodAt,voiceNod);
 actor.think();actor.react("joy",.8,"bounce");advance(actor,.58,fps);
 assert(face.closed>.97&&face.smile>.97);
 actor.speaking=true;actor.level=.68;advance(actor,1.65,fps);
 assert.equal(mouth,"laugh");assert(face.closed<.25);
 actor.level=0;advance(actor,.27,fps);
 assert.equal(mouth,"smile");assert(actor.nodAt>voiceNod);
 actor.speaking=false;advance(actor,.8,fps);assert.equal(actor.phase,"reply");
 actor.speaking=true;actor.level=.44;advance(actor,7.5,fps);
 assert.equal(actor.mood,1);assert(face.smile>.97);assert.equal(mouth,"talk");
 actor.speaking=false;actor.level=0;actor.settle();advance(actor,.5,fps);
 assert(face.closed>.94);advance(actor,2.1,fps);assert.equal(actor.phase,"idle");
 actor.react("joy",.85,null);advance(actor,.1,fps);actor.settle();advance(actor,1,fps);
 assert.equal(actor.mood,1);advance(actor,2,fps);assert.equal(actor.phase,"idle");
 actor.react("joy",.85,null);advance(actor,.38,fps);actor.rest();actor.react("concern",.9,"tiltLeft");
 actor.speaking=true;advance(actor,.7,fps);
 assert(face.concern>.56&&face.smile<.01);assert.equal(mouth,"down");
 actor.speaking=false;actor.rest();advance(actor,4,fps);
 assert.equal(actor.phase,"idle");assert.equal(actor.celebrating,false);
 console.log(fps+" fps: typing, silence, mic pauses, speech gap, 10s smile, ending, muted turn and interruption passed");
}
