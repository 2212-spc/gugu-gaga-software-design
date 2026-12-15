/** Exercise the real call layout and timed subtitles with a synthetic DOM, no devices. */
import assert from "node:assert/strict";

const widgets=new Map();
const bodyClasses=new Set();
const documentEvents=new EventTarget();
const widget=id=>{
 if(!widgets.has(id))widgets.set(id,{
  hidden:true,value:"",dataset:{},id,
  classList:{
   toggle(name,active){if(active)bodyClasses.add(name);else bodyClasses.delete(name)},
   contains(name){return bodyClasses.has(name)},
   remove(name){bodyClasses.delete(name)}
  },
  setAttribute(){},addEventListener(){},querySelector(){return widget(id+"-label")}
 });
 return widgets.get(id);
};
const body=widget("body");
globalThis.document=Object.assign(documentEvents,{
 body,getElementById:widget,querySelectorAll:()=>[],querySelector:()=>null
});
globalThis.window=new EventTarget();
globalThis.matchMedia=()=>({matches:false});

const lake=await import("../public/lake.js");
const {HandsFree}=await import("../public/call.js");
const player={ctx:{currentTime:0}};
const actor={};
let stops=0;
const call=new HandsFree(player,{});
lake.initLake({player,actor,notify(){},capturing:()=>false,busy:()=>true,stop:()=>stops++});

call.paint(true);
assert(bodyClasses.has("in-call"));
assert.equal(widget("call-strip").hidden,false);
lake.liveText("我","你好");
lake.showCaption(0);
assert.equal(widget("caption-copy").textContent,"你好");
lake.subtitle("第一段");
lake.scheduled(1.2);
lake.subtitle("第二段");
lake.scheduled(2.7);
for(const [time,expected] of [[1,"你好"],[1.2,"第一段"],[2.6,"第一段"],[2.8,"第二段"]]){
 player.ctx.currentTime=time;
 lake.showCaption(time*1000);
 assert.equal(widget("caption-copy").textContent,expected);
}
lake.subtitle("不可在打断之后显示");
lake.scheduled(3);
lake.ended(true);
player.ctx.currentTime=4;
lake.showCaption(4000);
assert(widget("lake-caption").hidden);
call.paint(false);
assert(!bodyClasses.has("in-call"));
lake.support({level:2});
assert(actor.subdued);
widget("sit").onclick();
assert(bodyClasses.has("still"));
assert.equal(stops,1);
widget("still").onclick();
assert(!bodyClasses.has("still"));
assert(!bodyClasses.has("immersed"));
lake.support({level:3,support:"third_party"});
assert(widget("sit").hidden&&widget("rest-care").hidden);
assert(widget("care-title").textContent.includes("对方"));
widget("help").showModal=()=>{};
widget("outreach").onclick();
assert(!widget("help-urgent").hidden&&widget("help-urgent").textContent.includes("对方"));
lake.support({level:0});
widget("outreach").onclick();
assert(widget("help-urgent").hidden&&!widget("help-urgent").textContent);
assert.equal(widget("help-title").textContent,"找人聊聊");
assert(!actor.subdued&&widget("support").hidden);
console.log("Call layout, subtitle clock, interruption, quiet mode and safety strip passed");
