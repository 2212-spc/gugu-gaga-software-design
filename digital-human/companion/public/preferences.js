/** Only browser-local display and audio preferences. Never store conversation or device state. */
const storageKey="qiguang.preferences.v1";

/** Return the nearest allowed slider tick, using its normal default for invalid data. */
function sliderValue(value,minimum,maximum,step,initial){
 if(!Number.isFinite(value)||value<minimum||value>maximum)return initial;
 return Number((minimum+Math.round((value-minimum)/step)*step).toFixed(2));
}

/** Copy only approved keys and validate each field independently. */
export function normalize(source){
 const values=source&&typeof source==="object"?source:{};
 const mix=Array.isArray(values.mix)?values.mix:[];
 return {
  readAloud:typeof values.readAloud==="boolean"?values.readAloud:true,
  volume:sliderValue(values.volume,0,100,1,80),
  speed:sliderValue(values.speed,.8,1.4,.05,1),
  autonomous:typeof values.autonomous==="boolean"?values.autonomous:true,
  track:typeof values.track==="boolean"?values.track:true,
  mix:[0,1,2].map(index=>sliderValue(mix[index],0,100,1,0))
 };
}

/** Load settings without requesting audio permissions. Tolerate blocked or corrupt storage. */
export function loadPreferences(){
 try{return normalize(JSON.parse(localStorage.getItem(storageKey)))}
 catch{return normalize(null)}
}

/** Preserve unrelated changes in other tabs and report a failed save to the caller. */
export function savePreference(key,value){
 try{
  const settings=normalize({...loadPreferences(),[key]:value});
  localStorage.setItem(storageKey,JSON.stringify(settings));
  return true;
 }catch{return false}
}
