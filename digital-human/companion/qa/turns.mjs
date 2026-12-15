import {strict as assert} from "node:assert";
import {readFileSync} from "node:fs";
import {TurnDetector} from "../public/turns.js";

const wav=readFileSync(new URL("../public/puff.wav",import.meta.url));
assert.equal(wav.readUInt32LE(24),24000);
const sampleCount=wav.readUInt32LE(40)/2;
const processorTypes=new Map();
globalThis.registerProcessor=(name,constructor)=>processorTypes.set(name,constructor);
globalThis.AudioWorkletProcessor=class { port={}; };
await import("../public/capture.js");

/** Send resampled real speech, a delayed reference and silence through the production capture code. */
function scenario(rate,kind){
 globalThis.sampleRate=rate;
 const Processor=processorTypes.get("qiguang-call");
 const processor=new Processor();
 let frames=0;
 const starts=[],ends=[],ducks=[];
 const detector=new TurnDetector({
  start:()=>starts.push(frames*20),
  end:buffer=>ends.push([frames*20,buffer?.byteLength??0]),
  level:()=>{},
  duck:flag=>ducks.push([frames*20,flag])
 });
 /** Pass mic and reference frames through the same gate as a live call. */
 processor.port.postMessage=packet=>{
  frames++;
  detector.push(packet,kind==="barge" && !starts.length);
 };
 /** Sample the 24 kHz local voice at the requested offset in seconds. */
 function read(seconds){
  const index=Math.floor(seconds*24000);
  return index<0||index>=sampleCount?0:wav.readInt16LE(44+2*index)/32768;
 }
 const mic=new Float32Array(128),ref=new Float32Array(128),out=new Float32Array(128);
 for(let position=0;position<rate*8;position+=128){
  for(let index=0;index<128;index++){
   const elapsed=(position+index)/rate;
   const delay=.060;
   const overlap=["echo","barge"].includes(kind);
   ref[index]=overlap?read(elapsed):0;
   const echo=overlap ? .27*read(elapsed-delay):0;
   const speech=read(elapsed-.42);
   mic[index]=echo;
   if(kind==="barge"||kind==="voice")mic[index]+=.62*speech;
   if(kind==="click"&&elapsed>.32&&elapsed<.37)mic[index]=.3*Math.sin(2*Math.PI*440*elapsed);
   if(kind==="noise")mic[index]=.004*Math.sin(elapsed*1784);
  }
  out.fill(1);
  processor.process([[mic],[ref]],[[out]]);
  assert(out.every(value=>value===0));
 }
 console.log(rate,kind,JSON.stringify({starts,ends,ducks:ducks.slice(0,4)}));
 if(kind==="voice"||kind==="barge"){
  assert.equal(starts.length,1);
  if(kind==="barge")assert(starts[0]-420<=200);
  assert.equal(ends.length,1);
  assert(ends[0][1]>140000&&ends[0][1]<220000);
 }else assert.equal(starts.length,0);
}
for(const rate of [48000,44100]){
 for(const kind of ["click","noise","voice","echo","barge"])scenario(rate,kind);
}

/** Confirm a 400 ms pause stays internal, a real stop ends the turn and the next can start. */
function testPauses(){
 let clock=0;
 const starts=[],ends=[];
 const detector=new TurnDetector({
  start:()=>starts.push(clock),end:pcm=>ends.push([clock,pcm.byteLength]),
  level:()=>{},duck:()=>{}
 });
 for(const [duration,loud] of [[400,true],[400,false],[520,true],[1100,false],[420,true],[1200,false]]){
  for(let index=0;index<duration;index+=20){
   const packet=new Float32Array(640);
   if(loud)for(let sample=0;sample<320;sample++)packet[sample]=.12*Math.sin(sample*.08);
   clock+=20;
   detector.push(packet,!starts.length);
  }
 }
 console.log("simulated interruption and pauses",starts,ends);
 assert.equal(starts.length,2);
 assert(starts[0]<=160);
 assert.equal(ends.length,2);
 assert.equal(ends[0][0]-1320,740);
}
testPauses();
