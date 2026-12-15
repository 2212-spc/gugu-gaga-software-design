/** Memory editor and greeting. All user labels enter the DOM as text. */
const find=id=>document.getElementById(id);
const modal=find("notebook"),list=find("book-list"),filters=find("book-filters");
const original=find("messages").querySelector("p span");
const initialGreeting=original.textContent;
const categories={
 "个人":["称呼","生日","性格","兴趣","沟通"],"日程":["日程"],"关系":["关系"],"心情":["心情"]
};
let category="全部",editing="",signature="",confirmAction=null;
let model={facts:[],persistent:false,extended:false,locked:true,sid:""};
let dispatch,focusIds=[];

/** Create an inert label or an accessible control using plain text. */
function part(tag,label,style=""){
 const element=document.createElement(tag);
 element.textContent=label;
 if(style)element.className=style;
 return element;
}

/** Make an action button for an individual fact. */
function button(label,handler,style=""){
 const element=part("button",label,style);
 element.type="button";
 element.onclick=handler;
 return element;
}

/** Keep state changes in the dialog visible to screen readers. */
function status(message){
 find("book-status").textContent=message;
}

/** Dismiss a confirmation without committing any changes. */
function cancel(){
 confirmAction=null;
 find("book-confirm").hidden=true;
 find("book-note").hidden=false;
}

/** Show the exact impact of a destructive operation before sending it. */
function request(message,label,action){
 status("");
 confirmAction=action;
 find("confirm-message").textContent=message;
 find("book-accept").textContent=label;
 find("book-confirm").hidden=false;
 find("book-note").hidden=true;
 find("book-cancel").focus({preventScroll:true});
}

/** Attach a labeled text or date field to the current editor. */
function input(parent,label,value,type="text"){
 const wrapper=part("label",label);
 const field=part("input","");
 field.type=type;field.value=value;field.maxLength=18;
 field.setAttribute("aria-label",label);
 wrapper.append(field);parent.append(wrapper);
 return field;
}

/** Keep changes local until the server validates and acknowledges the edit. */
function editor(card,fact){
 const label=fact.kind==="生日"?"生日（月日）":fact.kind==="关系"?"关系 · 称呼":"记忆内容";
 const field=input(card,label,fact.value);
 let day,phase;
 if(fact.kind==="日程"){
  day=input(card,"日期",fact.due,"date");
  phase=part("select","");phase.setAttribute("aria-label","日程状态");
  for(const name of ["计划","待定","已结束"])phase.add(new Option(name,name));
  phase.value=fact.status;
  card.append(phase);
 }
 const actions=part("div","","book-actions");
 actions.append(button("取消",()=>{editing="";status("");render()}),
  button("保存",()=>{
   if(model.locked)return;
   if(!field.value.trim()){status("请填写记忆内容");return}
   dispatch("edit",{uid:fact.uid,value:field.value.trim(),due:day?.value,status:phase?.value});
  },"primary"));
 card.append(actions);
}

/** Draw the memory rows in reverse order and keep source turns visible. */
function render(){
 list.replaceChildren();filters.replaceChildren();
 const all=[...model.facts].reverse();
 for(const name of ["全部",...Object.keys(categories)]){
  const filter=button(name,()=>{category=name;editing="";cancel();status("");render()});
  filter.setAttribute("aria-pressed",String(name===category));
  filters.append(filter);
 }
 const current=all.filter(fact=>category==="全部"||categories[category].includes(fact.kind));
 if(!current.length){
  const empty=part("div","","book-empty");
  empty.append(part("strong",all.length?"这类记忆还没有记录":"慢慢说，从一件小事开始"));
  if(all.length)empty.append(part("small","聊到时，栖光会在这里记下。"));
  list.append(empty);
 }
 for(const fact of current){
  const card=part("div","","entry");
  card.dataset.kind=fact.kind;card.dataset.uid=fact.uid;
  const life=fact.kind==="称呼"||fact.kind==="生日"||fact.kind==="心情"||fact.kind==="日程"||fact.kind==="关系";
  const saved=model.persistent&&(!life||model.extended);
  const content=part("div","","entry-content"),header=part("div","","entry-heading");
  header.append(part("span",fact.kind,"kind"),part("strong",fact.display||fact.value));
  const source=[saved?(fact.kind==="心情"?"保留 7 天":"长期"):"本次",fact.day,fact.session===model.sid?"本次对话":"历史 "+fact.session,
    "第 "+fact.turn+" 轮",fact.edited?"已编辑":"",fact.quiet?"不主动提起":""].filter(Boolean).join(" · ");
  content.append(header,part("small",source));
  card.append(content);
  if(fact.uid===editing)editor(card,fact);
  else{
   const actions=part("div","","book-actions");
   const edit=button("编辑",()=>{
    editing=fact.uid;cancel();status("");render();
    const field=list.querySelector("input");
    field?.focus();field?.scrollIntoView({block:"nearest"});
   });
   const forget=button("忘记",()=>request(
    "忘记「"+fact.value+"」并重置模型对话上下文？聊天气泡仍保留。","确认忘记",
    ()=>dispatch("delete",{uid:fact.uid})),"danger");
   edit.disabled=forget.disabled=model.locked;
   actions.append(edit,forget);card.append(actions);
  }
  if(focusIds.includes(fact.uid))card.classList.add("highlight");
  list.append(card);
 }
}

/** Reflect server acknowledgements without replacing an active editor on every token. */
export function syncBook(snapshot){
 model=snapshot;
 const {persistent,extended,locked,facts}=snapshot;
 find("book-summary").textContent=(extended?"生活记忆已开启":persistent?"仅长期保存偏好":"仅本次对话")+" · "+facts.length+" 条";
 for(const [id,checked] of [["book-basic",persistent],["book-life",extended]]){
  find(id).setAttribute("aria-checked",String(checked));
  find(id).disabled=locked;
 }
 find("book-accept").disabled=locked;
 const key=JSON.stringify([facts,locked,persistent,extended,model.sid]);
 if(modal.open&&signature!==key){
  if(!editing||!facts.some(item=>item.uid===editing)){editing="";render()}
  signature=key;
 }
}

/** Open the dialog, optionally positioning it at an earlier source. */
export function openBook(ids=[]){
 category="全部";editing="";focusIds=ids;cancel();status("");
 document.dispatchEvent(new Event("book-opening"));
 render();
 modal.showModal();
 find("book-body").scrollTop=0;
 if(ids.length)list.querySelector(".highlight")?.scrollIntoView({block:"nearest"});
 if(!model.locked&&model.persistent)dispatch("refresh");
}

/** Use personal details only on an untouched welcome row and expose the sources. */
export function welcome(data){
 const old=find("welcome-source");
 if(old)old.remove();
 original.textContent=initialGreeting;
 if(!data?.text||find("messages").querySelector(".user"))return;
 original.textContent=data.text;
 if(!data.refs?.length)return true;
 const source=button("来自记忆簿 ↗",()=>openBook(data.refs.map(fact=>fact.uid)));
 source.id="welcome-source";
 original.parentElement.append(source);
 return true;
}

/** Surface control results within the topmost dialog. */
export function acknowledge(item){
 if(item.error){
  if(modal.open)status(editing?"无法保存，请检查格式或稍后再试":"操作未完成，请稍后再试");
  return;
 }
 if(item.action!=="refresh"||item.changed){
  editing="";signature="";cancel();
  status(item.changed?"其他页面已更新记忆，请核对后重试":({
   enable:"已开启长期记忆",expand:"已开启生活记忆",basic:"已移除生活记忆",erase:"长期记忆已清除",
   delete:"这条记忆已忘记",edit:"已更新这条记忆"
  })[item.action]||"");
 }
}

/** Bind both user-facing settings and the architecture panel to one memory protocol. */
export function setupBook(send){
 dispatch=send;
 for(const trigger of document.querySelectorAll("[data-book]"))trigger.onclick=()=>openBook();
 find("book-close").onclick=()=>modal.close();
 modal.addEventListener("close",()=>{editing="";cancel();list.replaceChildren()});
 modal.onclick=event=>{
  if(event.target!==modal)return;
  const area=modal.getBoundingClientRect();
  if(event.clientX<area.left||event.clientX>area.right||event.clientY<area.top||event.clientY>area.bottom)modal.close();
 };
 find("book-basic").onclick=()=>{
  if(model.persistent)request("关闭后将删除所有长期记忆并重置模型上下文。本页气泡仍保留。","关闭并删除",()=>dispatch("erase"));
  else dispatch("enable",{expanded:false});
 };
 find("book-life").onclick=()=>{
  if(model.extended)request("删除已保存的生活记忆并重置模型上下文？性格、兴趣和沟通偏好会保留。","关闭并删除",()=>dispatch("basic"));
  else request("将本次及以后的偏好和生活标签保存在项目服务器，用于跨会话问候和回应。","同意开启",()=>dispatch(model.persistent?"expand":"enable",{expanded:true}));
 };
 find("book-cancel").onclick=cancel;
 find("book-accept").onclick=()=>{const action=confirmAction;cancel();action?.()};
}
