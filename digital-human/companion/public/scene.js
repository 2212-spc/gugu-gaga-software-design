/** Paint a moonlit campus when the viewport changes. */
export function backdrop(canvas                  ){
 const width=innerWidth,height=innerHeight,factor=Math.min(devicePixelRatio,2);
 canvas.width=width*factor;canvas.height=height*factor;
 const brush=canvas.getContext("2d") ;
 brush.scale(factor,factor);
 let seed=8253;
 /** Return repeatable positions across resizes. */
 function random(){seed=seed*16807%2147483647;return seed/2147483647}
 const horizon=height*.495;
 const gradient=brush.createLinearGradient(0,0,0,height);
 for(const [stop,color] of [[0,"#081327"],[.26,"#183763"],[.49,"#5984a2"]]         )gradient.addColorStop(stop,color);
 brush.fillStyle=gradient;brush.fillRect(0,0,width,height);
 for(let index=0;index<width*.21;index++){
  const left=random()*width,top=random()*height*.42,size=.3+random()*1.2;
  brush.fillStyle="rgba(255,246,222,"+(.18+random()*.64)+")";
  brush.beginPath();brush.arc(left,top,size,0,7);brush.fill();
  if(index%15===0){brush.fillRect(left-.4,top-5,.8,10);brush.fillRect(left-4,top-.4,8,.8)}
 }
 const lunarX=width*.16,lunarY=height*.218,radius=Math.min(height,width)*.036;
 halo(brush,lunarX,lunarY,radius*4,.18);
 brush.fillStyle="#ffe6ac";brush.beginPath();
 brush.arc(lunarX,lunarY,radius,-.98,2.14);
 brush.bezierCurveTo(lunarX+radius*.46,lunarY+radius*.86,lunarX+radius*1.17,lunarY-radius*.35,lunarX+radius*.557,lunarY-radius*.831);
 brush.fill();
 for(let ridge=0;ridge<3;ridge++){
  brush.fillStyle=["#345779","#2b496a","#243f5e"][ridge];
  brush.beginPath();brush.moveTo(0,horizon+height*.04);
  for(let left=0;left<=width+3;left+=3){
   const heightGain=(.5+.5*Math.cos(left/width*6.28))*(.089-.024*ridge);
   const offset=(heightGain+.046-.014*ridge+.013*Math.sin(left*.019+ridge*1.5)+.006*Math.cos(left*.053)+.004*random())*height;
   brush.lineTo(left,horizon-offset);
  }
  brush.lineTo(width,horizon+height*.04);brush.fill();
 }
 paintShore(brush, width, horizon, height, random);
}
/** Draw one warm light that falls to zero at the supplied radius. */
function halo(brush                         ,left       ,top       ,radius       ,alpha       ){
 const light=brush.createRadialGradient(left,top,0,left,top,radius);
 light.addColorStop(0,"rgba(255,213,113,"+alpha+")");light.addColorStop(1,"rgba(255,173,67,0)");
 brush.fillStyle=light;brush.fillRect(left-radius,top-radius,radius*2,radius*2);
}
/** Carry a brief lantern pulse into two staggered arcs of warm light over the water. */
function fireflies(brush,age,lampX,lampY,sparkle,brightness){
 if(sparkle<.005||age>6)return;
 for(let index=0;index<10;index++){
  const side=index%2?1:-1;
  const order=Math.floor(index/2);
  const elapsed=age-.21*order-(side>0?.17:0);
  if(elapsed<=0)continue;
  const outward=1-Math.exp(-elapsed*1.62);
  const up=1-Math.exp(-Math.max(0,elapsed-.35)*.92);
  const phase=elapsed*(1.47+.16*(index%4))+index*3.74;
  const spread=50*Math.cos(index*13.2)+27*Math.sin(phase);
  const x=lampX+side*(outward*(417+order*46)+spread*up);
  const y=lampY+30-(488-order*79)*up+up*(57*Math.sin(phase*.61)+24*side);
  const twinkle=.78+.22*Math.sin(phase*1.48);
  const strength=sparkle*Math.min(1,elapsed*4)*twinkle*Math.min(1,brightness);
  const radius=3.4+1.35*twinkle;
  halo(brush,x,y,47,strength*.52);
  halo(brush,x,y,19,strength*.83);
  brush.fillStyle="rgba(255,241,166,"+strength+")";
  brush.beginPath();brush.arc(x,y,radius,0,Math.PI*2);brush.fill();
  // Translucent, asymmetric wings follow the pitch of the flight.
  brush.fillStyle="rgba(255,235,175,"+strength*.42+")";
  for(const wing of [-1,1]){
   brush.beginPath();
   brush.ellipse(x+wing*4,y-6,2.5,6+2*Math.cos(phase*6),wing*.68,0,Math.PI*2);
   brush.fill();
  }
 }
}
/** Draw the tracked visitor at the rig's exact point of attention. */
function visitorLight(brush,visitor,now){
 if(!visitor||visitor.opacity<.008)return;
 brush.save();brush.translate(visitor.x,visitor.y);
 const strength=visitor.opacity*(.88+.12*Math.sin(now*5.7));
 brush.globalAlpha=strength;
 halo(brush,0,1,68,.28);halo(brush,0,1,31,.69);halo(brush,0,1,14,.82);
 brush.rotate(.37*visitor.side+.22*Math.sin(now*4.8));
 brush.fillStyle="#ffeabf98";
 for(const direction of [-1,1]){
  brush.beginPath();
  brush.ellipse(6*direction,-10,3.6,9+2.1*Math.sin(now*37),direction*.65,0,Math.PI*2);
  brush.fill();
 }
 brush.fillStyle="#ffe58b";
 brush.beginPath();brush.ellipse(0,1,5.4,7.2,0,0,Math.PI*2);brush.fill();
 brush.fillStyle="#fffad7";
 brush.beginPath();brush.arc(0,2,3.7,0,Math.PI*2);brush.fill();
 brush.restore();
}
/** Paint light spill and a contact ripple for visual inspection of the pose. */
export function lighting(brush                         ,now       ,lampX       ,lampY       ,brightness,age=10,sparkle=0,visitor=null){
 brush.clearRect(0,0,1800,1100);
 brush.save();brush.globalCompositeOperation="screen";
 halo(brush,lampX,lampY+30,193,Math.min(.74,.30*brightness));
 halo(brush,lampX,lampY+30,82,Math.min(.96,.34*brightness));
 for(let index=0;index<27;index++){
  const phase=now*.4+index*37;
  const left=900+Math.cos(phase*.6+index)*804,top=548+404*Math.sin(phase*.8+index);
  if(left>572&&left<1228)continue;
  const strength=Math.min(1,.55+.4*Math.sin(phase*3)+sparkle*.26);
  halo(brush,left,top,20,strength*.34);
  brush.fillStyle="rgba(255,218,143,"+strength+")";
  brush.beginPath();brush.arc(left,top,3,0,7);brush.fill();
 }
 fireflies(brush,age,lampX,lampY,sparkle,brightness);
 visitorLight(brush,visitor,now);
 for(let index=0;index<4;index++){
  const phase=(now*.25+index*.25)%1;
  brush.beginPath();
  brush.ellipse(900,998,600+phase*214,70+phase*31,0,.13,3.01);
  brush.strokeStyle="rgba(177,219,254,"+(.24*Math.sin(phase*Math.PI))+")";brush.lineWidth=3;brush.stroke();
 }
 for(let index=0;index<16;index++){
  const left=lampX+Math.sin(index*42+now)*59;
  const top=1059+index*3;
  brush.fillStyle="rgba(255,202,115,"+(.21*brightness*(1-index/16))+")";
  brush.fillRect(left-37,top,65+31*Math.cos(index*3+now),4);
 }
 brush.restore();
}
/** Anchor the body to the lake with a contact shadow and a rippled mirror of the actual rig. */
export function contact(context                         ,actor                  ,time       ){
 context.clearRect(0,0,1800,1100);
 context.save();
 context.translate(900,998);context.scale(1,.137);
 const shade=context.createRadialGradient(0,0,65,0,0,826);
 shade.addColorStop(0,"#020718ee");shade.addColorStop(.7,"#030c1aa0");shade.addColorStop(1,"#040c1c00");
 context.fillStyle=shade;context.fillRect(-840,-840,1680,1680);
 context.restore();
 const ratio=actor.height/1100;
 for(let row=0;row<23;row++){
  const offset=9*sinRipple(row*.65,time)+17*sinRipple(row*.27,time*.66);
  context.globalAlpha=.285*(1-row/23);
  context.drawImage(actor,0,(950-row*10)*ratio,actor.width,10*ratio,offset,1010+row*4.5,1800,4.9);
 }
 context.globalAlpha=1;
}
/** Sample wave displacement in logical pixels. */
function sinRipple(phase       ,time       ){return Math.sin(phase+time*1.7)}

/** Paint the distant campus once per resize, relative to the waterline. */
function paintShore(brush, width, horizon, height, random) {
 const scale = Math.min(height / 800, Math.max(.66, width / 600), 1.65);
 const span = width / scale;
 // Limit the slope on narrow screens and keep a subtle, irregular water's edge.
 const drop = Math.min(height * .044 / scale, span * .048);
 const shore = [];
 /** Return the local waterline at a horizontal position in campus units. */
 function bankAt(left) {
  const distance = Math.abs(2 * left / span - 1);
  const ripple = Math.sin(left * .023) + .45 * Math.sin(left * .065 + .6);
  return drop * (distance - .4) + Math.min(1.35, drop * .055) * ripple;
 }
 for (let left = 0; left < span; left += 3) shore.push([left, bankAt(left)]);
 shore.push([span, bankAt(span)]);
 const lights = [];
 brush.save();
 brush.translate(0, horizon);
 brush.scale(scale, scale);

 /** Fill an architectural outline from local roof and wall coordinates. */
 function shape(color, vertices) {
  brush.fillStyle = color;
  brush.beginPath();
  for (const [left, top] of vertices) brush.lineTo(left, top);
  brush.closePath();
  brush.fill();
 }

 /** Scatter overlapping leaves around a moonlit crown at the supplied location. */
 function crown(left, base, radius, tall, far = false) {
  const top = base - tall;
  const shade = brush.createLinearGradient(left, top, left + radius * .4, base);
  shade.addColorStop(0, far ? "#456787" : "#3c6879");
  shade.addColorStop(.46, far ? "#365977" : "#2b5269");
  shade.addColorStop(1, far ? "#2a496a" : "#1d3957");
  brush.fillStyle = shade;
  brush.beginPath();
  brush.ellipse(left, base - tall * .46, radius * .86, tall * .46, 0, 0, Math.PI * 2);
  for (let index = 0; index < 16; index++) {
   const angle = index * Math.PI / 8;
   const center = left + Math.sin(angle) * radius * .72;
   const middle = base - tall * (.46 + .34 * Math.cos(angle));
   const size = radius * (.22 + .22 * random());
   brush.moveTo(center + size, middle);
   brush.ellipse(center, middle, size, tall * (.11 + .09 * random()), 0, 0, Math.PI * 2);
  }
  brush.fill();
 }

 /** Add a framed, softly lit window and record its horizontal reflection. */
 function pane(left, top, size, lit) {
  const glass = brush.createLinearGradient(0, top, 0, top + size);
  glass.addColorStop(0, lit ? "#f4d7ae" : "#87a4bd");
  glass.addColorStop(1, lit ? "#d9ae94" : "#587590");
  brush.fillStyle = "#2b4664a6";
  brush.fillRect(left - 1, top - 1, size + 2, size + 3);
  if (lit) {
   halo(brush, left + size / 2, top + size / 2, size * 2.8, .17);
   lights.push(left + size / 2);
  }
  brush.fillStyle = glass;
  brush.fillRect(left, top, size, size + 1);
  brush.fillStyle = "#475a7399";
  brush.fillRect(left + size * .5 - .4, top, .8, size + 1);
  brush.fillRect(left, top + size * .35, size, .65);
  brush.fillStyle = "#c0ccdb66";
  brush.fillRect(left - 1, top + size + 1, size + 2, .9);
 }

 /** Give each building a shaded side, tiled roof and a small projecting gable. */
 function house(left, base, columns, rows, mirrored) {
  const length = columns * 11 + 6;
  const top = base - 12 * rows - 8;
  const peak = top - 13;
  const front = mirrored ? left + length - 20 : left;
  const end = left + length;
  const wall = brush.createLinearGradient(0, top, 0, base);
  wall.addColorStop(0, "#617a99");
  wall.addColorStop(.5, "#506c8a");
  wall.addColorStop(1, "#354f6e");
  brush.fillStyle = wall;
  brush.fillRect(left, top, length, base - top);
  shape("#344c71", [[left-3,top],[left+6,peak+3],[end-6,peak+3],[end+3,top]]);
  brush.fillStyle = "#8aa3bca6";
  brush.fillRect(left + 6, peak + 3, length - 12, 1);
  brush.fillStyle = "#263e5e80";
  brush.fillRect(left, top, length, 2);
  shape("#8394a9a6", [[front,base],[front,top],[front+10,peak],[front+20,top],[front+20,base]]);
  shape("#344b69", [[front-3,top+1],[front+10,peak-2],[front+23,top+1],[front+20,top+1],[front+10,peak+2],[front,top+1]]);
  brush.fillStyle = "#a7bdd3";
  brush.beginPath();
  brush.arc(front + 10, top - 3, 1.65, 0, Math.PI * 2);
  brush.fill();
  for (let row = 0; row < rows; row++) {
   const level = top + 5 + row * 12;
   pane(front + 7, level, 6, random() > .44);
   for (let column = 0; column < columns - 2; column++) {
    pane(left + (mirrored ? 5 : 25) + column * 11, level, 5, random() > .49);
   }
  }
 }

 // Build a quiet, tree-lined shore with open gaps between groups of houses.
 for (let left = -15; left < span + 28; left += 14 + random() * 14) {
  crown(left, bankAt(left) - 3, 14 + random() * 16, 20 + random() * 24, true);
 }
 const groves = [];
 for (let left = 8; left < span; ) {
  const columns = 5 + Math.floor(random() * 3);
  const rows = random() < .4 ? 3 : 2;
  const end = left + columns * 11 + 6;
  house(left, bankAt((left + end) / 2) - 5, columns, rows, random() > .5);
  groves.push([left - 5, 13 + random() * 8, 33 + random() * 20]);
  groves.push([end + 4, 10 + random() * 7, 18 + random() * 14]);
  left = end + 20 + random() * 63;
 }
 for (const [left, radius, tall] of groves) crown(left, bankAt(left) - 4, radius, tall);
 for (let left = -10; left < span + 20; left += 11) {
  crown(left, bankAt(left) - 2, 9 + random() * 8, 4 + random() * 9);
 }
 const rim = shore.map(([left, top]) => [left, top - 4]);
 shape("#274561", [...rim, ...shore.slice().reverse()]);

 // Clip all water effects at the same boundary so the ripples stay horizontal.
 const bottom = (height - horizon) / scale;
 const lake = brush.createLinearGradient(0, 0, 0, bottom);
 lake.addColorStop(0, "#294e75");
 lake.addColorStop(.525, "#112d4e");
 lake.addColorStop(1, "#071327");
 shape(lake, [...shore, [span, bottom], [0, bottom]]);
 brush.clip();
 const edge = shore.map(([left, top]) => [left, top + 1.15]);
 shape("#86afc65c", [...shore, ...edge.reverse()]);
 // Break the window reflections into very faint bands across the water.
 for (const left of lights) {
  for (let index = 0; index < 7; index++) {
   const depth = random();
   brush.fillStyle = "rgba(255,220,177," + (.125 * (1 - depth)) + ")";
   brush.fillRect(left - 6 + random() * 8, bankAt(left) + 2 + depth * 62, 3 + random() * 9, 1.15);
  }
 }
 for (let index = 0; index < width; index++) {
  const left = random() * span;
  const depth = random();
  const start = bankAt(left);
  brush.fillStyle = "rgba(158,205,249," + (.12 * random() * (1 - depth)) + ")";
  brush.fillRect(left, start + depth * (bottom - start), random() * span * .09, (.6 + random() * 1.5) / scale);
 }
 brush.restore();
}
