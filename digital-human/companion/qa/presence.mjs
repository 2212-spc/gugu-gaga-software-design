import {strict as assert} from "node:assert";
import {Otter,nightLevel} from "../public/rig.js";

/** Step one actor at a fixed test rate and check bounded expression blending. */
function run(actor,seconds,fps){
 for(let i=0;i<Math.round(seconds*fps);i++){
  actor.step(1/fps);
  assert(Math.abs(actor.blend.reduce((sum,value)=>sum+value,0)-1)<.001);
 }
}
assert.equal(nightLevel(12),0);
assert.equal(nightLevel(2),1);
assert(nightLevel(23)<nightLevel(0)&&nightLevel(0)<nightLevel(1));
assert(nightLevel(5)>nightLevel(6)&&nightLevel(6)>nightLevel(7));
for(const fps of [24,30,60,120]){
 const actor=new Otter();
 actor.night=nightLevel(2);
 run(actor,22,fps);assert(actor.drowsy>.92);
 run(actor,3,fps);assert(actor.yawnAt>20);
 actor.typeInput();run(actor,.5,fps);assert(actor.drowsy<.025&&actor.yawnAt<0);
 actor.react("concern",.8,null,{care:.91,joy:0});
 run(actor,1.5,fps);assert(actor.cradle>.87);
 actor.settle();run(actor,5,fps);assert(actor.phase==="idle"&&actor.cradle>.76);
 actor.listen();run(actor,.3,fps);assert(actor.gentle>.6);
 actor.think();run(actor,.5,fps);assert(actor.cradle>.7);
 actor.react("joy",.9,null,{care:0,joy:.9});
 run(actor,2,fps);assert(actor.sparkle>.8&&actor.cradle<.08);
 actor.settle();run(actor,6,fps);assert(actor.sparkle===0&&actor.radiant>.6);
 actor.clearTone();run(actor,3,fps);assert(actor.radiant<.01);
 console.log(fps,"fps: night, wake, comfort, carry, fireflies and release passed");
}
