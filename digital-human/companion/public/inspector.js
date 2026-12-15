import {setupBook,syncBook,acknowledge,welcome,openBook} from "./book.js?v=26";
let extended=false;
/** Local, per-page view of completed server events. No inferred timings. */
const by=id=>document.getElementById(id);
export const names={joy:"开心",gratitude:"感激",relaxed:"放松",care:"关心",pride:"自豪",neutral:"中性",surprise:"惊讶",mixed:"混合",sadness:"悲伤",loneliness:"孤独",anxiety:"焦虑",anger:"愤怒",fear:"恐惧",disgust:"厌恶",shame:"羞愧",helplessness:"无助"};
const palette=["#ffda93","#cce7a7","#89e2c3","#98e0d9","#ffd098","#c0d3ed","#ffafb0","#dfbff7","#a4cbff","#d3bdfd","#ffbb8c","#ff9e98","#c1c1ff","#b2d1cf","#f7b4d6","#aacbee"];
const tone=key=>palette[Object.keys(names).indexOf(key)];
const panel=by("inspector"),toggle=by("monitor-toggle"),chart=by("chart");
const layers=[...panel.querySelectorAll(".layer-head")],rail=[...by("pipeline").children];
const emitText=(id,text)=>{by(id).textContent=text};
const greetedKey="qiguang.welcome.day";
/** Read a date only, with no text or mood cached on the device. */
function lastWelcome(){
 try{return localStorage.getItem(greetedKey)||""}catch{return ""}
}
const memoryKey="qiguang.private.v1";
let sid="", facts=[],points=[],journal=[],connected=false,persistent=false,modelUp=false;
let turn={},startedAt=0,post=null,alertUser=null,pendingKey="",inFlight=false;
const cache=new Map();
const local=()=>{try{return localStorage.getItem(memoryKey)||""}catch{return ""}};
const elapsed=value=>Number.isFinite(value)?value.toLocaleString("zh-CN",{maximumFractionDigits:2})+" ms":"—";

/** Collapse the panel without affecting playback, history or incoming events. */
function show(open){
 document.body.classList.toggle("observing",open);
 panel.inert=!open;
 toggle.setAttribute("aria-expanded",String(open));
 toggle.title=open?"收起四层架构":"展开四层架构";
 toggle.setAttribute("aria-label",toggle.title);
 if(open){refreshHealth();by("collapse-monitor").focus({preventScroll:true});draw()}
 else toggle.focus({preventScroll:true});
}
toggle.onclick=()=>show(panel.inert);
by("collapse-monitor").onclick=()=>show(false);
window.addEventListener("keydown",event=>{
 if(event.key==="Escape"&&!panel.inert&&!document.querySelector("dialog[open]")&&!by("notebook").open){
  event.preventDefault();event.stopImmediatePropagation();show(false);
 }
},true);
/** Reveal measured details for just one layer to preserve the overview. */
function expand(button,force=false){
 const opening=force||button.getAttribute("aria-expanded")!=="true";
 for(const other of layers){
  const on=opening&&button===other;
  other.setAttribute("aria-expanded",String(on));by(other.getAttribute("aria-controls")).hidden=!on;
 }
 if(opening)button.parentElement.scrollIntoView({block:"nearest",behavior:"smooth"});
}
layers.forEach(button=>button.onclick=()=>expand(button));
rail.forEach((button,index)=>{
 button.style.setProperty("--index",index);
 button.onclick=()=>expand(layers[[0,2,1,3,0][index]],true);
});
const mapToggle=by("emotion-view"),mapBox=by("mood-map"),picks=by("turn-picks");
let pinnedTurn=null;

/** Read one server rule score without treating the values as probabilities. */
function score(point,key){
 return Math.min(100,Math.max(0,Number(point.scores[key])||0));
}

/** Synchronize the summary, selected column and the two sets of eight values. */
function highlight(index){
 const point=points[index],latest=index===points.length-1;
 const mood=by("current-mood");
 mood.textContent=point?(latest?"":"第"+point.turn+"轮 · ")+names[point.label]+" "+score(point,point.label)+"/100":"待识别";
 mood.style.color=point?tone(point.label):"";
 emitText("map-turn",point?"第 "+point.turn+" 轮 · "+names[point.label]:"等待第一轮");
 by("mood-reset").hidden=pinnedTurn===null;
 for(const item of picks.children)item.setAttribute("aria-pressed",String(Number(item.dataset.index)===index));
 for(const row of by("heatmap").children){
  const value=point?score(point,row.dataset.key):0;
  row.classList.toggle("hit",value>0);
  row.lastElementChild.textContent=point?value:"–";
  for(const tile of row.querySelectorAll("[data-index]")){
   tile.classList.toggle("selected",Number(tile.dataset.index)===index);
  }
 }
}

/** Follow new turns automatically and restore the last clicked turn after hover. */
function restoreTurn(){
 const saved=points.findIndex(point=>point.turn===pinnedTurn);
 highlight(saved<0?points.length-1:saved);
}

/** Build paired heatmaps with the same column order as the trend. */
function drawMap(){
 // Use one fixed scale for all rows so a faint cell means the same in each row.
 const grid=by("heatmap");
 grid.replaceChildren();
 emitText("map-guide",points.length?"第 "+points[0].turn+" 至 "+points.at(-1).turn+" 轮 · 从左到右，点选查看":"每列代表一轮对话");
 for(const [key,title] of Object.entries(names)){
  const row=document.createElement("div");
  row.dataset.key=key;
  row.style.setProperty("--mood",tone(key));
  const name=document.createElement("span"),strip=document.createElement("div");
  name.textContent=title;
  for(const [index,point] of points.entries()){
   const tile=document.createElement("span"),value=score(point,key);
   tile.dataset.index=index;
   tile.title="第 "+point.turn+" 轮 · "+title+" "+value+"/100";
   tile.style.setProperty("--amount",value+"%");
   strip.append(tile);
  }
  row.append(name,strip,document.createElement("strong"));
  grid.append(row);
 }
}

/** Plot only the primary score at each turn. Keep type and turn as HTML labels. */
function draw(){
 // Scale geometry to the display, including the compact layout on phones.
 const svg=chart.querySelector("svg"),count=points.length;
 const width=chart.clientWidth||320,height=chart.clientHeight||66;
 const step=width/Math.max(1,count),bottom=height-22;
 const coordinates=points.map((point,index)=>[
  (index+.5)*step,bottom-(bottom-9)*score(point,point.label)/100
 ]);
 // Leave the area empty until a real emotion event arrives.
 by("chart-empty").hidden=count>0;
 let scene='<defs><linearGradient id="mood-fill" x2="0" y2="1"><stop stop-color="#ffcf85" stop-opacity=".24"/><stop offset="1" stop-color="#ffcf85" stop-opacity="0"/></linearGradient></defs>';
 for(const level of [9,(bottom+9)/2,bottom]){
  scene+='<path d="M0 '+level+'H'+width+'" stroke="#e7f1ff29" stroke-width="1" stroke-dasharray="3 5"/>';
 }
 if(count>1){
  const path="M"+coordinates.map(pair=>pair.join(" ")).join("L");
  scene+='<path d="'+path+'V'+bottom+'H'+coordinates[0][0]+'Z" fill="url(#mood-fill)"/>';
  scene+='<path d="'+path+'" stroke="#ffda99" stroke-width="2" stroke-linejoin="round"/>';
 }
 svg.innerHTML=scene;
 // A full-height target for each point supports keyboard and touch without tiny hit zones.
 picks.replaceChildren();
 for(const [index,point] of points.entries()){
  const button=document.createElement("button");
  button.dataset.index=index;
  button.style.setProperty("--mood",tone(point.label));
  button.style.setProperty("--top",coordinates[index][1]+"px");
  button.textContent=(step>=58?"T"+point.turn+" ":"")+names[point.label];
  button.title="第 "+point.turn+" 轮 · "+names[point.label]+" "+score(point,point.label)+"/100";
  button.setAttribute("aria-label",button.title);
  picks.append(button);
 }
 drawMap();
 restoreTurn();
}

/** Pin a selected turn on tap, or release it by tapping again. */
function selectPoint(event){
 const target=event.target.closest("[data-index]");
 if(!target)return;
 const point=points[Number(target.dataset.index)];
 if(!point)return;
 if(event.type==="click"){
  pinnedTurn=point.turn===pinnedTurn||point===points.at(-1)?null:point.turn;
  restoreTurn();
 }else if(event.pointerType==="mouse")highlight(Number(target.dataset.index));
}
for(const surface of [picks,by("heatmap")]){
 surface.addEventListener("pointerover",selectPoint);
 surface.addEventListener("pointerleave",restoreTurn);
 surface.addEventListener("click",selectPoint);
}
by("mood-reset").onclick=()=>{pinnedTurn=null;restoreTurn()};
mapToggle.onclick=()=>{
 mapBox.hidden=!mapBox.hidden;
 mapToggle.setAttribute("aria-expanded",String(!mapBox.hidden));
 if(!mapBox.hidden)mapBox.scrollIntoView({block:"nearest"});
};
new ResizeObserver(draw).observe(chart);

/** Preserve a jump link to the real input row, including earlier socket sessions. */
function locate(fact){
 const row=cache.get(fact.ref);
 if(!row?.isConnected){
  openBook([fact.uid]);
  return;
 }
 if(matchMedia("(max-width:860px)").matches)show(false);
 row.scrollIntoView({block:"center",behavior:"smooth"});
 row.classList.add("origin");
 setTimeout(()=>row.classList.remove("origin"),2200);
}
/** Populate the profile only from self-reports and the cards only from injected refs. */
function profile(){
 const tags=by("tags"),sources=by("sources"),hits=turn.safety?.memory_refs||[];
 tags.replaceChildren();sources.replaceChildren();
 if(!facts.length)tags.textContent="等待你分享兴趣、称呼或日程";
 for(const fact of facts.slice(-6)){
  const tag=document.createElement("span");tag.dataset.kind=fact.kind;
  tag.textContent=fact.value;tag.title=fact.kind+" · "+(fact.display||fact.value)+" · 第 "+fact.turn+" 轮";tags.append(tag);
 }
 emitText("recall-count",(persistent?"长期记忆":"会话记忆")+" · 召回 "+hits.length+" 条");
 if(!hits.length)sources.textContent=turn.safety?"本轮未引用历史记忆":"展开记忆层可设置长期记忆";
 const sourceGroups=new Map();
 for(const fact of hits){
  if(!sourceGroups.has(fact.ref))sourceGroups.set(fact.ref,[]);
  sourceGroups.get(fact.ref).push(fact);
 }
 sourceGroups.forEach(group=>{
  const fact=group[0];
  const card=document.createElement("button"),number=document.createElement("em"),label=document.createElement("span");
  card.className="source";card.title="memory_refs · "+fact.ref+" · 点击查看出处";
  number.textContent=(fact.session===sid?"":"历史 · ")+"第 "+fact.turn+" 轮";
  label.textContent="溯源 ↗";
  card.append(number,document.createTextNode(group.map(item=>item.display||item.value).join(" · ")),label);
  card.onclick=()=>locate(fact);sources.append(card);
 });
 const lines=["本轮记忆溯源"];
 if(hits.length)lines.push("memory_refs · "+hits.map(item=>item.ref+"「"+item.quote+"」").join("，"));
 if(turn.memory)lines.push("候选检索完成 "+elapsed(turn.memory.ms)+" · 命中 "+turn.memory.candidates+" 条");
 emitText("profile-details",lines.join("\n"));
 by("keep-profile").setAttribute("aria-checked",String(persistent));
 by("keep-profile").disabled=!connected||inFlight||!!pendingKey;
 emitText("privacy-status",extended?"本地推理 · 已开启生活记忆":persistent?"本地推理 · 已开启偏好记忆":"本地推理 · 仅保留本次对话");
 syncBook({persistent,extended,facts,sid,locked:!connected||inFlight||!!pendingKey});
}
/** Send the opaque browser key over the existing same-origin WebSocket. */
function memory(action,key,extra={}){
 if(!connected||pendingKey||inFlight)return;
 pendingKey=key||action;
 post({type:"memory_mode",action,key,...extra});
 profile();
}
/** Generate the local handle only after the user explicitly enables persistence. */
function changeMemory(action,extra={}){
 if(!connected||pendingKey||inFlight)return;
 let key=local();
 if(action==="enable"){
  key=[...crypto.getRandomValues(new Uint8Array(32))].map(byte=>byte.toString(16).padStart(2,"0")).join("");
  try{localStorage.setItem(memoryKey,key)}catch{alertUser("浏览器未允许保存记忆标识");return}
 }
 memory(action,key,extra);
}
setupBook(changeMemory);
by("keep-profile").onclick=()=>{
 if(persistent){
  if(confirm("关闭长期记忆并删除已保存的全部标签？本页气泡会保留，模型将从新上下文开始。"))changeMemory("erase");
 }else changeMemory("enable");
};
/** Render timing and status only once the corresponding event has arrived. */
function update(){
 const sense=turn.emotion,guard=turn.safety,check=turn.audit,first=turn.first;
 const num=sense?.turn;
 panel.dataset.ready=connected?"yes":"no";
 emitText("turn-count",!connected?"等待连接":num?"本次对话 · 第 "+num+" 轮":"等待第一轮对话");
 paintHealth();
 emitText("run-status",!connected?"连接中":turn.state||"待机");
 emitText("ttft",first?.ttft!=null?Math.round(first.ttft):"—");
 emitText("route-value",guard?.strategy||turn.route?.strategy||"等待路由");
 for(const [element,key,pass] of [["persona","persona","通过"],["repetition","repeat","无重复"]]){
  emitText(element,check?.[key]||(turn.cancelled?"中断":sense?"待校验":"—"));
  by(element).dataset.ok=check?check[key]===pass?"yes":"no":"";
 }
 emitText("guard-status",!guard?"等待检查":guard.boundaries.length?guard.boundaries[0]+(guard.boundaries.length>1?" 等":"")+" · 已响应":"边界检查通过");
 by("guard-status").style.color=guard?.boundaries.length?"#ffb49f":"";
 panel.querySelectorAll(".levels span").forEach((item,index)=>{
  item.classList.toggle("active",index===guard?.level);
  item.setAttribute("aria-current",index===guard?.level?"true":"false");
 });
 for(const button of rail){
  const event=turn[button.dataset.step],finished=!!event;
  button.classList.toggle("ok",finished);
  button.classList.toggle("ping",finished);
  button.querySelector("i").textContent=finished?"✓":Number(button.style.getPropertyValue("--index"))+1;
  let stamp=button.querySelector("small");
  if(!stamp){stamp=document.createElement("small");button.append(stamp)}
  stamp.textContent=finished?(event.ms<0.1?"<0.1":event.ms<10?event.ms.toFixed(1):Math.round(event.ms))+" ms":"—";
  button.title=finished?"收到输入后 "+elapsed(event.ms):"查看本层详情";
 }
 emitText("engine-info",[
  "本地 Qwen3-8B v1 · vLLM · 语音及驱动均在本地运行",
  guard?.exact_memory?"本轮根据本地记忆直接回答，未调用模型。":guard?.direct?"本轮由安全规则直接回应，未调用模型。":"模型 TTFT　"+elapsed(first?.ttft),
  "服务端收到文字至首字　"+elapsed(first?.ms),
  "浏览器发送至首字到达　"+elapsed(first?.client),
  "情绪识别完成　"+elapsed(sense?.ms),
  "近 10 轮 · 16 类规则匹配强度，非模型概率"
 ].join("\n"));
 emitText("route-info",[
  "初始策略　"+(turn.route?.strategy||"—")+"　"+elapsed(turn.route?.ms),
  "执行策略　"+(guard?.strategy||"—"),
  ...(guard?.presence?["栖光表现　"+guard.presence.tone+" · 关切 "+Math.round(guard.presence.care*100)+"% · 喜悦 "+Math.round(guard.presence.joy*100)+"%","数值仅表示角色动作强度。"]:[]),
  "逐轮核对身份与越界承诺，检查句内循环及近 "+(check?.compared??0)+" 条回复的相似度。结果为本地规则校验。"
 ].join("\n"));
 by("output-result").hidden=!check;
 emitText("output-result",check?"输出复核 · "+(check.blocked?"已拦截 / "+check.output:check.checked+" 段通过"):"");
 by("output-result").style.color=check?.blocked?"#ffd09e":"";
 emitText("guard-info",["输入边界检查　"+elapsed(guard?.ms),guard?"响应策略　"+guard.strategy+" · "+guard.reason:"四级信号由本地规则判定，仅供观察。",...journal.slice(-5).reverse()].join("\n"));
 profile();
}

/** Bind controls once and start a clean per-connection timeline. */
export function monitorReady(item,send,notify){
 connected=true;modelUp=item.llm;post=send;alertUser=notify;sid=item.sid;
 persistent=false;extended=false;pendingKey="";turn={};pinnedTurn=null;points=[];journal=[];facts=[];inFlight=false;
 update();draw();
 const saved=local();
 if(saved)memory("resume",saved,{greeted:lastWelcome()});
}
/** Start measuring the client path at input submission, including ASR when used. */
export function monitorStart(recorded){
 startedAt=performance.now();inFlight=true;turn={state:recorded?"语音识别中":"分析中"};
 update();
}
/** Track completed stages independently of the animation or audio playback clock. */
export function monitorEvent(item){
 if(item.type==="memory_mode"){
  const askedKey=pendingKey;pendingKey="";acknowledge(item);
  if(item.error){
   alertUser("记忆设置未生效，请在本轮结束后重试");
   profile();return;
  }
  persistent=item.persistent;extended=Boolean(item.extended);facts=item.profile;
  if(item.action==="resume"||item.changed||["edit","delete","erase","basic"].includes(item.action)){
   if(welcome(item.welcome)&&item.welcome?.day){
    try{localStorage.setItem(greetedKey,item.welcome.day)}catch{}
   }
   if(!extended){try{localStorage.removeItem(greetedKey)}catch{}}
   if(turn.safety)turn.safety.memory_refs=[];
  }
  if(!persistent&&item.action==="resume"&&local()===askedKey){
   try{localStorage.removeItem(memoryKey)}catch{}
  }
  if(item.action==="erase"){
   try{localStorage.removeItem(memoryKey)}catch{}
   if(turn.safety)turn.safety.memory_refs=[];
   alertUser("已清除长期记忆与模型上下文");
  }else if(item.action==="enable")alertUser(extended?"已开启生活记忆":"已开启偏好记忆");
  profile();return;
 }
 if(item.type==="trace"){
  turn[item.step]=item;
  if(item.step==="emotion"){
   pinnedTurn=null;points=[...points.slice(-9),item];draw();
   const rows=by("messages").querySelectorAll(".user");
   if(rows.length)cache.set(item.sid+"-"+String(item.turn).padStart(3,"0"),rows[rows.length-1]);
  }
  if(item.step==="safety"){
   turn.state=item.exact_memory?"本地记忆回应":item.direct?"本地安全回应":"推理中";
   persistent=item.persistent;extended=Boolean(item.extended);facts=item.profile;
   journal=[...journal.slice(-4),"T"+item.turn+" · "+item.reason+" · "+(item.boundaries.join("、")||"未触发边界")];
  }
  if(item.step==="audit")turn.state=item.direct?"安全回应完成":"文本已生成";
  update();
 }else if(item.type==="text"&&!turn.first){
  turn.first={ms:item.elapsed,ttft:item.ttft,client:performance.now()-startedAt};
  if(item.ttft!=null)modelUp=true;
  turn.state=turn.safety?.exact_memory?"本地记忆回应":turn.safety?.direct?"本地安全回应":"流式输出中";
  update();
 }else if(item.type==="error"){
  turn.state="本轮失败";turn.failure=true;if(turn.safety&&!turn.first)modelUp=false;update();refreshHealth();
 }
}
/** Mark playback or transport state without erasing the most recent measured values. */
export function monitorEnd(reason){
 if(reason==="offline"){connected=false;extended=false;pendingKey="";persistent=false;facts=[];turn={};pinnedTurn=null;points=[];journal=[];draw()}
 else if(reason==="playing"){
  turn.state="语音播放中";emitText("run-status",turn.state);return;
 }else{
  if(!inFlight)return;
  turn.cancelled=reason==="stop";
  if(!turn.failure)turn.state=turn.cancelled?"已打断":turn.safety?.direct?"安全回应完成":"本轮完成";
 }
 inFlight=false;update();
}
update();draw();

/** Update just the model indicator so health checks never disturb open details. */
function paintHealth(){
 emitText("offline",connected&&modelUp?"本地推理":connected?"模型未就绪":"未连接");
 by("offline").dataset.up=connected&&modelUp?"yes":"no";
 by("offline").title="模型、语音和角色驱动均使用本地服务。徽标表示推理方式，不检测物理断网。";
}
/** Refresh availability only for a visible inspector, from this application's API. */
async function refreshHealth(){
 if(panel.inert||document.hidden||!connected)return;
 const session=sid;
 try{
  const response=await fetch("/health",{cache:"no-store",signal:AbortSignal.timeout(4200)});
  const status=await response.json();
  if(sid===session)modelUp=Boolean(status.llm);
 }catch{if(sid===session)modelUp=false}
 paintHealth();
}
setInterval(refreshHealth,15000);
document.addEventListener("visibilitychange",refreshHealth);
