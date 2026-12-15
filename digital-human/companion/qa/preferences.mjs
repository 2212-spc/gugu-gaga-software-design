/** Browser-free checks for zero values, damaged data and disabled storage. */
import assert from "node:assert/strict";
import {loadPreferences,savePreference,normalize} from "../public/preferences.js";

let raw=null;
const defaults={readAloud:true,volume:80,speed:1,autonomous:true,track:true,mix:[0,0,0]};
Object.defineProperty(globalThis,"localStorage",{configurable:true,value:{
 getItem(key){assert.equal(key,"qiguang.preferences.v1");return raw},
 setItem(key,data){assert.equal(key,"qiguang.preferences.v1");raw=data}
}});
assert.deepEqual(loadPreferences(),defaults);
assert.deepEqual(normalize({speed:1.1,track:false}),{...defaults,speed:1.1,track:false});
const chosen={readAloud:false,volume:0,speed:1.15,autonomous:false,track:false,mix:[0,31,72]};
for(const [key,value] of Object.entries(chosen))assert(savePreference(key,value));
assert.deepEqual(loadPreferences(),chosen);
assert(savePreference("mix",[0,0,0]));
assert.deepEqual(loadPreferences(),{...chosen,mix:[0,0,0]});
raw=JSON.stringify({...chosen,volume:25,glow:.3,unknown:"ignore"});
assert(savePreference("speed",1.4));
assert.deepEqual(JSON.parse(raw),{...chosen,volume:25,speed:1.4});
assert.deepEqual(normalize({track:"false",glow:-1,volume:101,speed:null,mix:[500,"10",0]}),defaults);
assert.deepEqual(normalize({glow:1.3,volume:0,speed:.8}),{...defaults,volume:0,speed:.8});
raw="broken";
assert.deepEqual(loadPreferences(),defaults);
assert(savePreference("readAloud",false));
assert.equal(loadPreferences().readAloud,false);
Object.defineProperty(globalThis,"localStorage",{configurable:true,get(){throw Error("storage blocked")}});
assert.deepEqual(loadPreferences(),defaults);
assert.equal(savePreference("volume",50),false);
console.log("Preferences: defaults, round trips, zeroes, invalid values, blocked storage passed");
