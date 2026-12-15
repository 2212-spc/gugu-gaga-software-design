


// Head-space paths from the tips to the brow roots on the 1448 × 1086 rig.
// Keep all four visibility masks above the V5 eyelids and away from the muzzle.
const browStrands=[
 "M 339 163 L 355 161 367 161 378 162 394 166 409 171 422 178 435 186 446 194 457 203 472 218 481 229 494 246 509 271 520 293 529 317 536 340 542 367",
 "M 290 203 L 310 206 330 210 353 217 375 225 395 235 414 246 432 258 454 276 470 290 489 311 507 333 520 351 533 372",
 "M 1206 80 L 1183 83 1166 88 1144 96 1124 106 1103 120 1082 134 1060 152 1040 172 1021 193 1004 216 989 240 972 274 964 296 957 319 950 356",
 "M 1262 171 L 1243 169 1226 168 1207 169 1181 173 1160 179 1137 189 1117 199 1098 210 1069 231 1053 245 1038 260 1023 275 1009 291 992 314 978 335 965 357"
]         ;

/** Render the short-brow variant once for both backends. Keep the original head for other poses. */
function shortBrowHead(head                 )                  {
 const layer=document.createElement("canvas");
 layer.width=head.width;
 layer.height=head.height;
 const brush=layer.getContext("2d") ;
 brush.drawImage(head,0,0);
 // Use narrow ribbons of the coat on either side of each hair in head coordinates.
 // Carry the original alpha across the silhouette where the two right tips leave the head.
 for(const [index,path] of browStrands.entries()){
  const left=index<2;
  const originX=left?272:930;
  const ribbon=document.createElement("canvas");
  ribbon.width=352;
  ribbon.height=324;
  const mask=ribbon.getContext("2d") ;
  mask.translate(-originX,-60);
  const strand=new Path2D(path);
  mask.lineCap="round";
  mask.lineJoin="round";
  for(const width of [12,9,6]){
   mask.lineWidth=width;
   mask.globalAlpha=width===6?1:.38;
   mask.stroke(strand);
  }
  brush.globalCompositeOperation="destination-out";
  brush.drawImage(ribbon,originX,60);
  // Blend opposite sides equally with premultiplied alpha, including the feathered rim.
  brush.globalCompositeOperation="lighter";
  brush.globalAlpha=.5;
  for(const offset of [-6,6]){
   const strip=document.createElement("canvas");
   strip.width=ribbon.width;
   strip.height=ribbon.height;
   const sample=strip.getContext("2d") ;
   sample.drawImage(ribbon,0,0);
   sample.globalCompositeOperation="source-in";
   sample.drawImage(head,offset-originX,(left?-offset:offset)-60);
   brush.drawImage(strip,originX,60);
  }
  brush.globalAlpha=1;
 }
 // Lift just the two brow shadows. Fall off to zero above the eye sockets.
 brush.globalCompositeOperation="source-atop";
 for(const center of [506,977]){
  brush.save();
  brush.translate(center,324);
  brush.scale(1,.56);
  const tint=brush.createRadialGradient(0,0,6,0,0,69);
  tint.addColorStop(0,"rgba(231,183,142,.17)");
  tint.addColorStop(1,"rgba(231,183,142,0)");
  brush.fillStyle=tint;
  brush.fillRect(-70,-70,140,140);
  brush.restore();
 }
 return layer;
}
/** Load and validate local textures and their source rectangles. Reject an incomplete atlas. */
export async function loadArt()             {
 const images                                ={};
 for(const id of ["face3","mouth","D-parts","rock","embrace"]){
  const texture=new Image();
  texture.src="art/"+(id==="face3"?"soft-eyes":id)+".png";
  images[id]=texture;
 }
 const [face,body]=await Promise.all([getJSON("registration"),getJSON("D-parts"),...Object.values(images).map(decode)]);
 const regions                      ={};
 for(const id in face.regions)if(face.regions[id].src==="mouth")regions[id]=face.regions[id];
 for(const id of ["face3"]){
  if(images[id].width!==1448||images[id].height!==1086)throw Error("Head registration mismatch");
  regions[id]={src:id,frame:[0,0,1448,1086]};
 }
 for(const id of ["rock","embrace"])regions[id]={src:id,frame:[0,0,images[id].width,images[id].height]};
 for(const id in body.frames){
  const {x:left,y:top,w:width,h:height}=body.frames[id].frame;
  regions[id]={src:"D-parts",frame:[left,top,width,height]};
 }
 for(const id in regions){
  const {src,frame:[left,top,width,height]}=regions[id];
  if(!images[src]||left<0||top<0||width<=0||height<=0||left+width>images[src].width||top+height>images[src].height) throw Error(id);
 }
 // A short pigmented arc is drawn in muzzle space, under both overlapping sprites.
 const bridge=document.createElement("canvas");
 bridge.width=96;bridge.height=192;
 const ink=bridge.getContext("2d") ;
 ink.lineCap="round";
 ink.beginPath();ink.moveTo(48,16);ink.bezierCurveTo(46,68,58,119,48,175);
 const pigment=ink.createLinearGradient(0,15,0,178);
 pigment.addColorStop(0,"#372019");pigment.addColorStop(1,"#643a26");
 ink.strokeStyle=pigment;
 ink.shadowBlur=7;ink.shadowColor="rgba(81,39,11,.60)";ink.lineWidth=32;ink.stroke();
 regions.bridge={src:"bridge",frame:[0,0,96,192],position:[732,652,36,84]};
 return {images:{...images,face3:shortBrowHead(images.face3),bridge},regions};
}
/** Decode one image before use by the GPU. */
function decode(texture                 ){return texture.decode()}
/** Read local JSON or fail with an identifiable atlas name. */
async function getJSON(name       ){
 const response=await fetch("art/"+name+".json");
 if(!response.ok) throw Error(name);
 return response.json();
}





/** Compute quadratic lid bounds in head pixels for both rendering paths, without changing the pose. */
function lidShape(face         )         {
 // Keep a relaxed blink curved down and a smile curved up, with the corners nearly fixed.
 const closed=face.closed;
 const opening=1-closed;
 const middle=17-32*face.smile;
 const bend=-15+37*face.smile;
 // At 45% closure, keep the lower lid just outside the round iris.
 // Fade the offset to zero as both lids meet on the normal blink curve.
 const droop=face.sleepy*Math.min(1,opening/.55);
 return {
  upper:closed*middle-78*opening+8*droop,
  upperBend:closed*bend+53*opening-9*droop,
  lower:closed*middle+76*opening+25*droop,
  lowerBend:closed*bend-51*opening+14*droop,
  ink:Math.max(.4*droop,smooth(.56,.97,closed))
 };
}





// The sternum and the lantern stay fixed. Horizontal displacement decays above the hind paws.
const shoulderGain=.067;
const vertex=`#version 300 es
precision highp float;
in vec2 grid;
uniform vec4 bounds,uv;
uniform vec2 rotation;
uniform float bend,breath,shoulder,cradle;
uniform bool isHead;
uniform vec2 turn;
uniform vec4 expression;
uniform float twitch,earBias;
out vec2 coord;
out vec2 world;
void main(){
 vec2 offset=(grid-0.5)*bounds.zw;
 float side=grid.x-.5;
 float shoulderWeight=smoothstep(.115,.26,abs(side))*(1.-smoothstep(.295,.645,grid.y));
 offset.x+=sign(side)*bounds.z*shoulder*shoulderWeight;
 // The paws curl in from the elbows, carrying the rigid central glass upward.
 // Ease the motion out before reaching the fixed hind paws and the shoulders.
 if(cradle>0.001){
  float reach=abs(side);
  float arm=smoothstep(.24,.455,grid.y)*(1.-smoothstep(.545,.68,grid.y));
  float paw=smoothstep(.052,.155,reach)*(1.-smoothstep(.244,.39,reach));
  float glass=smoothstep(.20,.32,grid.y)*(1.-smoothstep(.594,.70,grid.y));
  offset.x-=sign(side)*cradle*arm*paw*36.;
  offset.y-=cradle*(glass*25.*(1.-smoothstep(.205,.375,reach))+arm*paw*15.);
 }
 // Anchor the tail at its root. Inflate only the upper midsection of the belly.
 // The lantern changes light only. No click-dependent offset enters the body mesh.
 float torso=1.0-smoothstep(.54,.78,grid.y);
 offset.y+=bend*grid.x*grid.x-breath*torso;
 // Move the full cheek surface in depth, fixing the silhouette and keeping the muzzle rigid.
 if(isHead){
  vec2 texel=grid*vec2(1448.,1086.);
  vec2 depth=vec2(1.)-smoothstep(vec2(238.,295.),vec2(650.,530.),abs(texel-vec2(750.,545.)));
  offset+=turn*depth.x*depth.y;
  float ear=smoothstep(468.,613.,abs(texel.x-724.))*(1.-smoothstep(46.,190.,abs(texel.y-436.)));
  offset.y-=ear*(twitch+earBias*sign(texel.x-724.));
  float cheek=exp(-pow(abs(texel.y-670.)/145.,2.))*smoothstep(151.,360.,abs(texel.x-748.));
  offset.y-=cheek*expression.y*8.;
 }
 world=bounds.xy+mat2(rotation.x,rotation.y,-rotation.y,rotation.x)*offset;
 gl_Position=vec4(world.x/900.-1.,1.-world.y/550.,0.,1.);
 coord=uv.xy+grid*uv.zw;
}`;
const fragment=`#version 300 es
precision highp float;
uniform sampler2D atlas;
uniform float opacity;
uniform vec4 lids;
uniform float ink,sleepy,blush;
uniform bool isHead;
uniform vec4 expression;
uniform vec2 gaze;
in vec2 coord;
in vec2 world;
out vec4 pixel;
void main(){
 vec4 paint=texture(atlas,coord);
 if(isHead){
  // Warp only the interior of each iris. Leave the socket, lashes and surrounding fur fixed.
  vec2 resolution=vec2(1448.,1086.);
  vec2 texel=coord*resolution;
  float side=texel.x<731.?-1.:1.;
  vec2 center=vec2(side<0.?471.:1002.,497.);
  vec2 local=texel-center;
  float distanceEye=length(local);
  float socket=1.-smoothstep(78.,132.,distanceEye);
  vec2 samplePoint=texel-local*(.118*expression.w*socket);
  samplePoint-=gaze*(1.-smoothstep(24.,67.,distanceEye));
  // Lower the gaze within the eye, preserving the rim and the reflected light.
  samplePoint.y-=sleepy*17.*(1.-smoothstep(32.,64.,distanceEye));
  // Ease the inside of the brow up when listening with concern.
  float brow=1.-smoothstep(12.,113.,length(local-vec2(-side*45.,-82.)));
  samplePoint.y+=expression.z*brow*24.;
  vec4 opened=texture(atlas,samplePoint/resolution);
  // V4 already contains the eye rim and socket. Only draw fur where a lid covers the eye.
  paint=opened;
  vec2 gradientX=dFdx(coord),gradientY=dFdy(coord);
  if(distanceEye<110. && expression.x>.0){
   float warm=clamp(.53+local.x*side*.003+local.y*.0019,0.,1.);
   vec3 cream=mix(vec3(227.,185.,150.),vec3(249.,219.,193.),warm)/255.;
   vec2 grainPoint=vec2(732.+side*78.,835.)+vec2(local.x+.28*side*local.y,local.y*.78);
   vec3 grain=textureGrad(atlas,grainPoint/resolution,gradientX,gradientY).rgb;
   cream+=.69*clamp(grain.g-.792,-.065,.065);
   vec2 eye=local*(1.-.118*expression.w*socket);
   float lidZone=1.-smoothstep(74.,98.,length(eye));
   // Clip the iris between curved lids. Close the final slit before drawing a single seam.
   float along=eye.x/70.;
   float curve=along*along;
   float upper=lids.x+lids.y*curve+expression.z*15.*along*side*(1.-expression.x);
   float lower=lids.z+lids.w*curve;
   // Round the corners as the opening narrows. Avoid a flat cut across the pupil.
   float rounded=sqrt(max(0.,1.-curve));
   float pinch=(1.-rounded)*(.5*(lower-upper))*smoothstep(.04,.65,expression.x)*(1.-sleepy);
   float visible=smoothstep(-4.,5.,min(eye.y-upper,lower-eye.y)-pinch)*(1.-smoothstep(.92,.99,expression.x));
   float cover=(1.-visible)*lidZone*smoothstep(.0,.14,expression.x);
   paint.rgb=mix(opened.rgb,cream,cover);
   float taper=1.-smoothstep(.42,1.,abs(along));
   float stroke=1.-smoothstep(2.8*taper,2.8*taper+4.6,abs(eye.y-upper));
   float endFade=1.-smoothstep(.84,1.02,abs(along));
   paint.rgb=mix(paint.rgb,vec3(.325,.181,.119),ink*stroke*endFade*(.72+.26*taper));
  }
  // Tint the painted fur in texture coordinates, never the socket or the muzzle.
  if(blush>.001){
   vec2 spot=(local-vec2(side*59.,144.))/vec2(172.,96.);
   spot.y+=side*.19*spot.x;
   float warmth=blush*(1.-smoothstep(.08,1.,dot(spot,spot)));
   paint.rgb+=warmth*vec3(.038,-.055,-.044)*paint.a;
  }
 }
 float shaded=smoothstep(825.,1110.,world.y);
 paint.rgb*=mix(vec3(1.),vec3(.65,.75,.9),shaded);
 pixel=paint*opacity;
}`;
/** Build one shared indexed mesh. Canvas fallback is selected before allocation. */
export function createRenderer(canvas                  ,art    )         {
 const gl=canvas.getContext("webgl2",{alpha:true,antialias:true,premultipliedAlpha:true});
 if(!gl) return fallback(canvas,art);
 const program=gl.createProgram() ;
 for(const [type,code] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]         ){
  const shader=gl.createShader(type) ;
  gl.shaderSource(shader,code);
  gl.compileShader(shader);
  if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader)??"shader");
  gl.attachShader(program,shader);
 }
 gl.linkProgram(program);
 if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program)??"link");
 gl.useProgram(program);
 const vertices         =[],indices         =[];
 for(let row=0;row<=12;row++)for(let col=0;col<=24;col++){
  vertices.push(col/24,row/12);
  const index=row*25+col;
  if(row<12&&col<24)indices.push(index,index+1,index+25,index+25,index+1,index+26);
 }
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
 gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(vertices),gl.STATIC_DRAW);
 const attr=gl.getAttribLocation(program,"grid");
 gl.enableVertexAttribArray(attr); gl.vertexAttribPointer(attr,2,gl.FLOAT,false,0,0);
 gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
 gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(indices),gl.STATIC_DRAW);
 gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
 gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,true);
 const textures                            ={};
 for(const name in art.images){
  const texture=gl.createTexture() ;
  textures[name]=texture;gl.bindTexture(gl.TEXTURE_2D,texture);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,art.images[name]);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
  for(const param of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,param,gl.CLAMP_TO_EDGE);
 }

 const uniforms                                         ={};
 for(const key of ["lids","ink","sleepy","isHead","turn","gaze","expression","twitch","earBias","blush","bounds","rotation","uv","bend","breath","shoulder","cradle","opacity"])uniforms[key]=gl.getUniformLocation(program,key);
 return {kind:"WebGL 2",
 /** Clear the current frame without touching the background. */
 start(){gl.viewport(0,0,canvas.width,canvas.height);gl.clear(gl.COLOR_BUFFER_BIT)},
 /** Submit a transformed atlas part in stage coordinates, with optional deformation. */
 draw(id,centerX,centerY,width,height,angle,alpha=1,bend=0,breath=0,face,cradle=0){
  if(alpha<=.001)return;
  const {src,frame:[left,top,wide,tall]}=art.regions[id], image=art.images[src];
  gl.bindTexture(gl.TEXTURE_2D,textures[src]);
  gl.uniform1i(uniforms.isHead,face?1:0);
  if(face){
   const shape=lidShape(face);
   gl.uniform4f(uniforms.lids,shape.upper,shape.upperBend,shape.lower,shape.lowerBend);
   gl.uniform1f(uniforms.ink,shape.ink);
   gl.uniform1f(uniforms.sleepy,face.sleepy);
   gl.uniform2f(uniforms.turn,face.yaw,face.pitch);
   gl.uniform2f(uniforms.gaze,face.irisX,face.irisY);
   gl.uniform4f(uniforms.expression,face.closed,face.smile,face.concern,face.surprise);
   gl.uniform1f(uniforms.twitch,face.twitch);
   gl.uniform1f(uniforms.earBias,face.earBias??0);
   gl.uniform1f(uniforms.blush,face.blush??0);
  }
  gl.uniform4f(uniforms.bounds,centerX,centerY,width,height);
  gl.uniform2f(uniforms.rotation,Math.cos(angle),Math.sin(angle));
  gl.uniform4f(uniforms.uv,left/image.width,top/image.height,wide/image.width,tall/image.height);
  gl.uniform1f(uniforms.cradle,id==="embrace"?cradle:0);
  gl.uniform1f(uniforms.shoulder,id==="embrace"?shoulderGain:0);
  gl.uniform1f(uniforms.opacity,alpha); gl.uniform1f(uniforms.bend,bend); gl.uniform1f(uniforms.breath,breath);
  gl.drawElements(gl.TRIANGLES,indices.length,gl.UNSIGNED_SHORT,0);
 }};
}
/** Return a cubic easing weight for the shoulder-to-hip transition. */
function smooth(lower       ,upper       ,value       ){
 const fraction=Math.min(1,Math.max(0,(value-lower)/(upper-lower)));
 return fraction*fraction*(3-2*fraction);
}
/** Cache one horizontal mesh pass for devices using the software renderer. */
function shoulderMesh(image                                   ){
 const mesh=document.createElement("canvas");
 mesh.width=image.width;mesh.height=image.height;
 const brush=mesh.getContext("2d") ;
 // Pin the central glass, stretch the upper arm, and translate the outer shoulder.
 const inner=Math.round(image.width*.385),outer=Math.round(image.width*.24);
 for(let row=0;row<mesh.height;row++){
  const gain=Math.round(image.width*shoulderGain*(1-smooth(.295,.645,row/image.height)));
  if(gain===0){brush.drawImage(image,0,row,image.width,mesh.height-row,0,row,image.width,mesh.height-row);break}
  brush.drawImage(image,inner,row,image.width-2*inner,1,inner,row,image.width-2*inner,1);
  for(const leftSide of [true,false]){
   const edge=leftSide?0:image.width-outer;
   const joint=leftSide?outer:image.width-inner;
   brush.drawImage(image,edge,row,outer,1,edge+(leftSide?-gain:gain),row,outer,1);
   brush.drawImage(image,joint,row,inner-outer,1,joint-(leftSide?gain:0),row,inner-outer+gain,1);
  }
 }
 return mesh;
}
/** Composite the two lid curves over the original eyes in Canvas head coordinates. */
function drawCanvasEyes(context                         ,head                      ,face         )     {
 // Preserve the original V4 socket when no lid is covering it.
 if(face.closed<=0)return;
 const shape=lidShape(face);
 for(const center of [472,1003]){
  context.save();
  context.translate(center,496);
  // Limit the eyelid tint to the moving region, leaving the open eye unchanged.
  context.globalAlpha*=smooth(0,.14,face.closed);
  const coat=context.createRadialGradient(0,0,72,0,0,96);
  coat.addColorStop(0,"#eecbad");
  coat.addColorStop(.25,"rgba(238,203,173,.84)");
  coat.addColorStop(.75,"rgba(238,203,173,.16)");
  coat.addColorStop(1,"rgba(238,203,173,0)");
  context.fillStyle=coat;
  context.fillRect(-154,-154,308,308);
  const scale=1+.105*face.surprise;
  context.scale(scale,scale);
  const concern=face.concern*15*(center===472?-1:1)*(1-face.closed);
  const start=shape.upper+shape.upperBend;
  const end=shape.lower+shape.lowerBend;
  if(face.closed<.99){
   context.save();
   context.beginPath();
   context.ellipse(0,0,75,74,0,0,Math.PI*2);
   context.clip();
   context.beginPath();
   context.moveTo(-70,start-concern);
   context.quadraticCurveTo(0,shape.upper-shape.upperBend,70,start+concern);
   context.lineTo(70,end);
   context.quadraticCurveTo(0,shape.lower-shape.lowerBend,-70,end);
   context.closePath();
   context.clip();
   context.globalAlpha*=1-smooth(.92,.99,face.closed);
   context.drawImage(head,center-76,420,152,152,-76,-76,152,152);
   context.restore();
  }
  if(shape.ink>0){
   // A slim lens tapers to zero width at both ends.
   const control=shape.upper-shape.upperBend;
   context.globalAlpha*=shape.ink;
   context.fillStyle="#54301f";
   context.beginPath();
   context.moveTo(-70,start-concern);
   context.quadraticCurveTo(0,control-10,70,start+concern);
   context.quadraticCurveTo(0,control+10,-70,start-concern);
   context.fill();
  }
  context.restore();
 }
}
/** Keep the rig usable on devices without WebGL2 by approximating deformation with transforms. */
function fallback(canvas                  ,art    )         {
 const context=canvas.getContext("2d") ;
 const seatedBody=shoulderMesh(art.images.embrace);
 return {kind:"Canvas 2D",
 /** Reset logical scale and clear the frame. */
 start(){context.setTransform(canvas.width/1800,0,0,canvas.height/1100,0,0);context.clearRect(0,0,1800,1100)},
 /** Paint a layer with a linear approximation of its bending and breathing. */
 draw(id,centerX,centerY,width,height,angle,alpha=1,bend=0,breath=0,face,cradle=0){
  if(alpha<=.001)return;
  const sprite=art.regions[id];
  if(id==="embrace"){
   // Preserve foot placement in the fallback and ease toward the shoulders.
   const image=seatedBody;
   const top=centerY-height/2;
   if(cradle>.004){
    // A small strip mesh keeps the paw contacts and supports browsers without WebGL.
    const left=centerX-width/2;
    const cuts=[0,.21,.34,.42,.45,.55,.58,.66,.79,1];
    const rows=48;
    let prev=top-breath;
    for(let row=0;row<rows;row++){
     const y=(row+1)/rows;
     const gain=smooth(.21,.34,y)*(1-smooth(.59,.705,y));
     const next=top+height*y-breath*(1-smooth(.54,.78,y))-25*gain*cradle;
     const t=(row+.5)/rows;
     const pull=cradle*31*smooth(.24,.46,t)*(1-smooth(.545,.67,t));
     const sourceY=Math.round(row*image.height/rows);
     const size=Math.round(y*image.height)-sourceY;
     let offset=left;
     for(let column=1;column<cuts.length;column++){
      const side=cuts[column]-.5;
      const shift=pull*smooth(.05,.16,Math.abs(side))*(1-smooth(.235,.39,Math.abs(side)));
      const edge=left+width*cuts[column]-Math.sign(side)*shift;
      const from=cuts[column-1]*image.width;
      context.drawImage(image,from,sourceY,cuts[column]*image.width-from,size,
       offset,prev,edge-offset+.55,next-prev+.62);
      offset=edge;
     }
     prev=next;
    }
    return;
   }
   const cut=height*.655;
   const shift=breath;
   const split=Math.round(top+cut-shift);
   const sourceCut=Math.round(image.height*.655);
   context.drawImage(image,0,0,image.width,sourceCut,centerX-width/2,split-cut,width,cut);
   context.drawImage(image,0,sourceCut,image.width,image.height-sourceCut,centerX-width/2,split,width,top+height-split);
   return;
  }
  context.save();context.translate(centerX,centerY+bend*.5-breath*.5);
  context.rotate(angle+bend/width); context.globalAlpha=alpha;
  if(face){
   context.drawImage(art.images.face3,-width/2,-height/2,width,height);
   context.scale(width/1448,height/1086);
   context.translate(-724,-543);
   drawCanvasEyes(context,art.images.face3,face);
   if(face.blush>.001){
    for(const left of [412,1061]){
     context.save();context.translate(left,641);context.scale(1,.58);
     const tint=context.createRadialGradient(0,0,14,0,0,173);
     tint.addColorStop(0,"#fa705c");tint.addColorStop(1,"#fa705c00");
     context.globalAlpha*=face.blush*.18;context.fillStyle=tint;
     context.fillRect(-173,-173,346,346);context.restore();
    }
   }
   context.restore();return;
  }
  context.drawImage(art.images[sprite.src],...sprite.frame,-width/2,-(height+breath)/2,width,height+breath);
  context.restore();
 }};
}
