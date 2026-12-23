'use strict';
const el = id => document.getElementById(id);
const put = (id, text) => { el(id).textContent=text; };
const make = (tag, text, base) => {
  const x=document.createElement(tag); x.textContent=text;
  if (base) base.appendChild(x);
  return x;
};
const fmt = (n,p=2) => Number(n).toFixed(p);
const clamp = (x,lo,hi) => Math.max(lo,Math.min(x,hi));
const avg = a => a.reduce((x,y)=>x+y,0)/a.length;
const dist = ([x,y],[u,v]=[0,0]) => Math.hypot(x-u,y-v);
const pressed = (b,on) => b.setAttribute('aria-pressed',String(on));
const choice = (id,key,val) => el(id).querySelectorAll('button').forEach(b=>pressed(b,b.dataset[key]===String(val)));
const fail = text => { put('error',text); el('error').hidden=!text; };
function showModal(title){
  put('modalTitle',title);
  const body=el('modalBody'); body.replaceChildren();
  el('modal').showModal(); el('modal').scrollTop=0;
  return body;
}
el('closeDialog').onclick=()=>el('modal').close();
el('modal').addEventListener('click',e=>{
  if(e.target!==el('modal')) return;
  const r=e.target.getBoundingClientRect();
  if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom) e.target.close();
});

const CHAT='ChatGPT session',BASE='Measured-speed baseline',STILL='Stationary baseline',USER='Your CSV',TRUTH='Recorded';
const models=['Springbok','Scarab',CHAT,BASE,STILL,USER];
const colors={Springbok:'#63ebd2',Scarab:'#a8b5ff',[CHAT]:'#ffc17e',[BASE]:'#9db5c5',[STILL]:'#d5a1f8',[TRUTH]:'#f2f7f9',[USER]:'#ff87b8'};
const sources={C:'Openpilot recordings',E:'Urban events',S:'Approaches'};
const labels={fixed:'Fixed times',enriched:'Largest speed drops',stop:'All stops',depart:'All departures',conflict:'Potential conflicts',control:'Moving controls',
  move:'Continued moving',red_light:'Confirmed red',stopped_car:'Stopped vehicle',green_light:'Departures on green',green_approach:'Continued on green'};
const help={
 fixed:'Three fixed times per recording, across eight openpilot test segments. Average error measures the distance to the recorded path at seconds 1 through 5.',
 enriched:'One extra case per recording, chosen by the largest speed drop among eligible windows. These eight cases are scored separately.',
 stop:'The recorded car slowed to a stop. The cause can include a turn, traffic, a crossing, or a signal. Check the ending position and final second of travel.',
 depart:'The recorded car started moving from near rest. The progress test requires at least 5 m forward and a final step of 2 m or more.',
 conflict:'Moving straight at the initial measured speed would intersect a recorded road user. The test checks for sampled overlap and sufficient progress.',
 control:'The recorded path and straight-line baseline avoid overlap here. Watch for false alarms or implausibly short forecasts.',
 move:'These cars continued moving. The progress test checks for forecasts that stop or advance too little.',
 red_light:'The original color camera shows a red light. A queue, a crossing or a turning car may also affect the stop. See the source view to check color visibility.',
 stopped_car:'A vehicle directly ahead was tracked at less than 1 m/s. The test compares each forecast with where the recorded car stopped.',
 green_light:'The car moved from near rest while the governing signal was green. These snapshots include queues and pedestrians. The time since green varies.',
 green_approach:'The car was already moving on a green approach. These examples check for missed progress. They do not measure reaction time.'};
const metricKey={stop:'stop',red_light:'stop',stopped_car:'stop',depart:'depart',move:'depart',green_light:'depart',green_approach:'depart',conflict:'clear_and_progress',control:'clear_and_progress'};
const wording={stop:'Stop',depart:'Progress',clear_and_progress:'Clear + progress'};
const LAYOUTS=[['center','Front center'],['forward_three','Three forward'],['forward_plus_rear','Forward + rear pair'],['all_seven','All seven']];
const GOVERNOR_BASES=['Scarab','Springbok'];
const yielding=(base,layout)=>base+' + BEV Yield ('+layout+')';
const GOVERNOR_MODELS=GOVERNOR_BASES.flatMap(b=>[b,yielding(b,'center'),yielding(b,'forward_three'),yielding(b,'all_seven')]);
const clip=el('clip');
const hidden=new Set([BASE,STILL]);
const entries=new Map();
let study='C',group='fixed',cases=[],item=null,channel=0,plot='map',card,loaded=false,fps=20,sec=0,chartSize=[0,0];
function currentModels(){return models.filter(n=>Object.hasOwn(item.forecasts,n)||(n===USER && entries.has(study)));}
function path(row,name){
  if(name===TRUTH) return row.observed;
  if(name===USER) return entries.get(study)[row.case];
  return row.forecasts[name];
}
function progress(p,q){
  const a=p[4],b=q[4];
  return dist(b)>.1 && a[0]*b[0]+a[1]*b[1]>=.5*(b[0]*b[0]+b[1]*b[1]);
}
// Use the same piecewise path and four-axis separating test as the Python evaluator.
function noOverlap(p,actors){
  let psi=0;
  const steps=[[0,0],...p],angles=p.map((a,i)=>{
    if(dist(a,steps[i])>=.2) psi=Math.atan2(a[1]-steps[i][1],a[0]-steps[i][0]);
    return psi;
  });
  for(const [t,x,y,yaw,length,width] of actors){
    const i=clamp(Math.ceil(t)-1,0,4), frac=t-i, a=angles[i], c=Math.cos(a),s=Math.sin(a);
    const dx=x-steps[i][0]*(1-frac)-steps[i+1][0]*frac-1.3*c;
    const dy=y-steps[i][1]*(1-frac)-steps[i+1][1]*frac-1.3*s;
    if(Math.abs(dx)+Math.abs(dy)>12+length+width)continue;
    const dc=Math.abs(Math.cos(yaw-a)),ds=Math.abs(Math.sin(yaw-a));
    if(2*Math.abs(dx*c+dy*s)>4.5+length*dc+width*ds)continue;
    if(2*Math.abs(-dx*s+dy*c)>1.8+width*dc+length*ds)continue;
    if(2*Math.abs(dx*Math.cos(yaw)+dy*Math.sin(yaw))>length+4.5*dc+1.8*ds)continue;
    if(2*Math.abs(-dx*Math.sin(yaw)+dy*Math.cos(yaw))>width+1.8*dc+4.5*ds)continue;
    return false;
  }
  return true;
}
function metrics(row,name){
  const p=path(row,name),q=row.observed;
  const errors=p.map((a,i)=>dist(a,q[i])),last=dist(p[3],p[4]);
  const key=metricKey[group];
  let pass=null;
  if(key==='stop')pass=last<=1 && errors[4]<=5;
  if(key==='depart')pass=p[4][0]>=5 && last>=2;
  if(key==='clear_and_progress'){
    if(name!==USER)pass=row.diagnostics[name][key];
    else if(row.actors)pass=progress(p,q) && noOverlap(p,row.actors);
  }
  return {errors,ade:avg(errors),pass};
}
function summary(name){
  const a=cases.map(c=>metrics(c,name));
  return {ade:avg(a.map(x=>x.ade)),end:avg(a.map(x=>x.errors[4])),first:avg(a.map(x=>x.errors[0])),
    passes:a.some(x=>x.pass===null)?null:a.filter(x=>x.pass).length};
}
function setStudy(next,which,preferred){
  study=next;
  const panels=Object.keys(STUDIES[study].scores).filter(g=>STUDIES[study].cases.some(r=>[r.panel,r.subtype].includes(g)));
  el('group').replaceChildren(...panels.map(g=>new Option(labels[g]+' ('+STUDIES[study].cases.filter(r=>[r.panel,r.subtype].includes(g)).length+')',g)));
  choice('sources','study',study);
  setGroup(panels.includes(which)?which:panels[0],preferred);
}
function setGroup(g,preferred){
  group=g;el('group').value=g;
  cases=STUDIES[study].cases.filter(x=>[x.panel,x.subtype].includes(g));
  el('scene').replaceChildren(...cases.map(x=>new Option(x.case,x.case)));
  el('csv').href='results/'+study+'/cases.csv';
  put('description',help[g]);
  const tag=metricKey[group];
  el('eventDetail').hidden=!tag;
  el('definitions').replaceChildren();
  const rules={stop:'A forecast must travel at most 1 m during its last second and finish within 5 m of the recorded endpoint. The stop rule does not test the location of a stop line.',
    depart:'The car must move at least 5 m forward by second 5 and cover at least 2 m during its last second. The score does not assess reaction time.',
    clear_and_progress:'The forecast must avoid overlaps at all recorded label times and make at least half the recorded progress in the direction of the endpoint. The 4.5 × 1.8 m test rectangle turns with each one-second step. Actors follow their recorded paths and never react. A narrow miss between samples may be missed.'};
  if(tag)make('p',rules[tag],el('definitions'));
  make('p','These selected groups are small and differ from one another. Every result describes offline forecasts on these examples only.',el('definitions'));
  const start=cases.find(r=>r.case===preferred) || (g==='fixed'&&cases.find(r=>r.case==='C04')) || cases[0];
  selectCase(start.case);
}
function selectCase(code){
  item=cases.find(x=>x.case===code);el('scene').value=code;
  clip.pause();loaded=false;sec=0;fail('');
  fps=study==='C'?20:5;
  const scr=el('scrub');scr.min=-2;scr.max=5;scr.step=1/fps;scr.value=0;
  card=new Image();
  card.onload=drawRoad;
  card.src='media/cards/'+code+'.jpg';
  clip.src='media/clips/'+code+'.mp4';
  clip.load();
  const source=study==='C'?item.source+' · Frame '+item.frame:'AV2 · '+(study==='E'?'Validation':'Training split');
  put('sourceTitle',source+' · '+fps+' fps replay');
  el('reviewButton').hidden=study==='C';
  tickRoad();renderTable();drawPlot();
}
function renderTable(){
  const scores=currentModels().map(name=>[name,summary(name),metrics(item,name)]);
  const max=Math.max(.01,...scores.map(r=>r[1].ade));
  const table=el('scoreTable');
  table.replaceChildren();
  const title=metricKey[group], headings=['Show path','Mean error','At 1 s','At 5 s',title?wording[title]:'',item.case+' mean',title?item.case+' test':''];
  const head=table.createTHead().insertRow();
  for(const label of headings.filter(Boolean)){
    const col=make('th',label,head);col.scope='col';
  }
  const body=table.createTBody();
  for(const [name,aggregate,here]of scores){
    const row=body.insertRow(),cell=row.insertCell();
    const label=make('label','',cell);
    const cb=make('input','',label);cb.type='checkbox';cb.checked=!hidden.has(name);cb.style.accentColor=colors[name];
    cb.onchange=()=>{if(cb.checked)hidden.delete(name);else hidden.add(name);drawPlot();};
    const title=make('span',name,label);title.style.color=colors[name];
    const metric=make('div','',row.insertCell());metric.className='metric';
    const bar=make('span','',metric);bar.className='track';
    const b=make('i','',bar);b.style.width=100*aggregate.ade/max+'%';b.style.background=colors[name];
    make('span',fmt(aggregate.ade)+' m',metric);
    for(const n of [aggregate.first,aggregate.end])row.insertCell().textContent=fmt(n)+' m';
    if(metricKey[group]) row.insertCell().textContent=aggregate.passes===null?'—':aggregate.passes+' / '+cases.length;
    const s=make('strong',fmt(here.ade)+' m',row.insertCell());s.style.color=colors[name];
    if(metricKey[group]){
      const v=row.insertCell();v.className='val';v.textContent=here.pass===null?'—':here.pass?'Pass':'Miss';v.style.color=here.pass?'#96eedb':'#ffd698';
    }
  }
  put('resultsTitle',labels[group]+' · '+cases.length+(cases.length===1?' case':' cases'));
  put('summaryCaption','Lower error is better · Baselines are separate controls');
  const p=STUDIES[study].scores[group].paired;
  if(p){
    const range=p.at(-1).cluster_bootstrap_95_m;
    put('confidence','Scarab minus Springbok, 95% interval by recording  '+fmt(range[0])+' to '+fmt(range[1])+' m.');
  }else put('confidence','Pass counts use the rule below. The measured-speed baseline has privileged motion data.');
}
function svgTag(parent,type,props,label){
  const node=document.createElementNS('http://www.w3.org/2000/svg',type);
  for(const [k,v]of Object.entries(props))node.setAttribute(k,v);
  if(label!==undefined)node.textContent=label;
  parent.append(node);return node;
}
function addTable(parent,cols,rows){
  const wrap=make('div','',parent);wrap.className='tablewrap';
  const table=make('table','',wrap),head=table.createTHead().insertRow();
  for(const c of cols)make('th',c,head);
  const body=table.createTBody();
  for(const r of rows){
    const row=body.insertRow();
    for(const v of r)row.insertCell().textContent=v;
  }
}
const highlightCell={
  stop:x=>fmt(x.ade_m)+' m ('+x.stop+'/'+x.n+')',
  depart:x=>x.depart+'/'+x.n+' ('+fmt(x.ade_m)+' m)',
  depart_still:x=>x.depart+'/'+x.n+' ('+x.predicted_still+' still)',
  clear_and_progress:x=>x.clear_and_progress+'/'+x.n+' ('+fmt(x.ade_m)+' m)',
  ade:x=>fmt(x.ade_m)+' m ('+x.predicted_still+'/'+x.n+' still)'};
function highlightRows(rows,groups,highlights){
  return rows.map(name=>[name,...groups.map(([group,kind])=>{
    const x=highlights[group]?.[name];
    return x?highlightCell[kind](x):'—';
  })]);
}
function conflictText(cb){
  const {forward_three:front,all_seven:all}=cb.pooled;
  const gain=100*(all.matched_observations-front.matched_observations)/all.gt_observations;
  const extra=cb.cases.filter(c=>c.first_fwd3===null&&c.first_all7!==null).map(c=>c.case+' ('+fmt(-c.first_all7,1)+' s before the decision)');
  return 'All seven cameras change ring recall by '+(gain<0?'−':'+')+fmt(Math.abs(gain),1)+' percentage points over the three forward cameras. '+
    (extra.length?'They match a conflicting actor that the forward cameras never match in '+extra.join(', ')+'.':'They match no conflicting actor that the forward cameras miss.');
}
function governorText(groups){
  const passes=(group,name)=>groups[group][name].clear_and_progress;
  const line=(group,base)=>base+' passes '+passes(group,base)+'/'+groups[group][base].n+' alone, '+passes(group,yielding(base,'center'))+' with the front camera, '+
    passes(group,yielding(base,'forward_three'))+' with three forward cameras and '+passes(group,yielding(base,'all_seven'))+' with all seven.';
  const same=GOVERNOR_BASES.every(b=>['conflict','control'].every(g=>passes(g,yielding(b,'center'))===passes(g,yielding(b,'all_seven'))));
  return 'E/conflict: '+GOVERNOR_BASES.map(b=>line('conflict',b)).join(' ')+' E/control: '+GOVERNOR_BASES.map(b=>line('control',b)).join(' ')+
    (same?' The front camera alone gives the same pass counts as all seven.':'');
}
const boundStatus=(seen,limit)=>seen>limit?'EXCEEDS STATIC':'WITHIN BOUND';
function roundScale(n){
  const base=10**Math.floor(Math.log10(n));
  return [1,1.5,2,2.5,3,4,5,6,8,10].find(k=>base*k>=n)*base;
}
function drawPlot(){
  if(!item || el('benchmark').hidden)return;
  const panel=el('chart'),W=panel.clientWidth,H=panel.clientHeight;
  if(W<10||H<10)return;
  panel.replaceChildren();chartSize=[W,H];
  const svg=svgTag(panel,'svg',{viewBox:'0 0 '+W+' '+H,'aria-hidden':'true'});
  const keys=[TRUTH,...currentModels()].filter(k=>!hidden.has(k)&&(plot==='map'||k!==TRUTH));
  const legend=el('plotLegend');legend.replaceChildren();
  el('actual').hidden=plot!=='map';
  put('valueNote',plot==='map'?'Separate axis scales · Dots every second':'Distance from the recorded position');
  for(const k of keys){
    const dot=make('span',k===CHAT?'ChatGPT':k===BASE?'Speed control':k===STILL?'Stationary':k,legend);
    dot.className='flag';dot.style.setProperty('--marker',colors[k]);
    if(k===TRUTH)dot.classList.add('recorded');
  }
  if(keys.length===0){svgTag(svg,'text',{x:W/2,y:H/2,'text-anchor':'middle'},'Select a path below');return;}
  const small=W<400;
  let x0=small?46:56,x1=W-24,y0=24,y1=H-47;
  const graph=keys.map(k=>{
    const p=path(item,k);
    return [k,plot==='map'?[[0,0],...p.map(([x,y])=>[y,x])]:metrics(item,k).errors.map((e,i)=>[i+1,e])];
  });
  const points=graph.flatMap(x=>x[1]);
  const mx=Math.max(...points.map(p=>Math.abs(p[0]))),my=Math.max(1,...points.map(p=>p[1]));
  const Ymax=roundScale(my*1.04), Ymin=Math.min(0,...points.map(p=>p[1]));
  const xRadius=roundScale(Math.max(2,mx*1.12)),Xmin=plot==='map'?-xRadius:1,Xmax=plot==='map'?xRadius:5;
  const x=x=>x0+(x1-x0)*(x-Xmin)/(Xmax-Xmin);
  const y=v=>y1-(y1-y0)*(v-Ymin)/(Ymax-Ymin);
  const line=(x1,y1,x2,y2,props={})=>svgTag(svg,'line',{x1,y1,x2,y2,class:'axis',...props});
  const label=(px,py,t,align='middle')=>svgTag(svg,'text',{x:px,y:py,'text-anchor':align},t);
  for(let i=0;i<=4;i++){
    const a=Xmin+(Xmax-Xmin)*i/4,b=Ymin+(Ymax-Ymin)*i/4;
    line(x(a),y0,x(a),y1,{class:Math.abs(a)<1e-5?'axis-dash':'axis'});
    line(x0,y(b),x1,y(b));
    label(x(a),y1+19,plot==='map'?Number(fmt(a,2)):a+' s');
    label(x0-9,y(b)+4,Number(fmt(b,Ymax<4?2:1)),'end');
  }
  label(x0,y0-10,plot==='map'?'Forward (m)':'Position error (m)','start');
  label((x0+x1)/2,H-6,plot==='map'?'Left   ←   lateral (m)   →   right':'Time after last input');
  for(const [name,pts] of graph){
    const color=colors[name];
    const trace=pts.map(([a,b])=>[x(a),y(b)]);
    const poly=svgTag(svg,'polyline',{points:trace.map(p=>p.join(',')).join(' '),fill:'none',stroke:color,'stroke-width':name===TRUTH?2.4:2.25,
      'stroke-dasharray':name===TRUTH?'5 4':name===BASE?'3 3':'none','stroke-linejoin':'round'});
    svgTag(poly,'title',{},name);
    for(let j=0;j<trace.length;j++){
      const [cx,cy]=trace[j],when=plot==='map'?j:j+1;
      const dot=svgTag(svg,'circle',{cx,cy,r:j===trace.length-1?4.4:3.1,fill:color,stroke:'#0b1820','stroke-width':.9});
      svgTag(dot,'title',{},name+' · '+when+' s · '+fmt(pts[j][1])+' m'+(plot==='map'?' forward, '+fmt(pts[j][0])+' m right':' error'));
    }
    svgTag(svg,'circle',{class:'tracer',r:6,fill:color,stroke:'#0b1820','stroke-width':2,'data-points':JSON.stringify(trace)});
  }
  moveMarkers();
}
function moveMarkers(){
  for(const point of el('chart').querySelectorAll('.tracer')){
    const t=sec-(plot==='map'?0:1),arr=JSON.parse(point.dataset.points);
    point.style.display=t>=0?'':'none';
    if(t<0)continue;
    const i=Math.min(Math.floor(t),arr.length-2),f=clamp(t-i,0,1);
    for(const [key,idx]of [['cx',0],['cy',1]])point.setAttribute(key,arr[i][idx]*(1-f)+arr[i+1][idx]*f);
  }
}
function drawRoad(){
  if(!item)return;
  const canvas=el('film'),g=canvas.getContext('2d');
  const useClip=loaded && clip.readyState>=2 && !clip.seeking && Math.abs(clip.currentTime-2-sec)<.25;
  g.fillStyle='#070e12';g.fillRect(0,0,1024,512);
  if(!useClip && (sec>0||!card?.naturalWidth)){
    g.fillStyle='#c3d1d8';g.font='23px system-ui';g.textAlign='center';
    g.fillText(clip.error?'Replay unavailable. Open the input card.':'Loading frame…',512,265);
    return;
  }
  const sy=useClip?0:clamp(Math.round(2*sec)+4,0,4)*282+26;
  const source=useClip?clip:card;
  if(channel===2){
    g.drawImage(source,0,sy,512,256,0,0,512,256);
    g.drawImage(source,512,sy,512,256,512,0,512,256);
    const anchor=sec<=0?0:4;
    if(card.naturalWidth)g.drawImage(card,0,26+282*anchor,1024,256,0,256,1024,256);
    g.fillStyle='#7df3dd';g.fillRect(0,255,1024,2);
    g.fillStyle='#081016';g.fillRect(511,0,2,512);
    const tag=(x,y,w,label)=>{
      g.fillStyle='#071317e8';g.fillRect(x,y,w,34);
      g.fillStyle='#eafaf8';g.textAlign='center';g.font='600 19px system-ui';
      g.fillText(label,x+w/2,y+24);
    };
    tag(393,10,238,'Narrow   |   Wide');
    tag(389,267,246,anchor===0?'First input · −2.00 s':'Last input · 0.00 s');
  }else g.drawImage(source,channel*512,sy,512,256,0,0,1024,512);
}
function tickRoad(){
  const t=sec<0?'−'+fmt(-sec):sec>0?'+'+fmt(sec):'0.00';
  put('atTime',t+' s');el('scrub').value=sec;
  put('stage',sec<0?'Input history':sec>0?'Recorded outcome':'Last input');
  el('stage').style.color=sec>0?'var(--amber)':'var(--aqua)';
  drawRoad();moveMarkers();
}
function seekTo(t){
  sec=clamp(Math.round(t*fps)/fps,-2,5);
  if(loaded||clip.readyState>=1)clip.currentTime=Math.max(0,sec+2+.005);
  tickRoad();
}
clip.addEventListener('loadedmetadata',()=>{
  if(!item||!clip.currentSrc.endsWith('/'+item.case+'.mp4')) return;
  loaded=true;seekTo(sec);
});
clip.addEventListener('seeked',()=>{drawRoad();});
clip.addEventListener('canplay',drawRoad);
clip.addEventListener('error',()=>{
 if(item && clip.currentSrc.endsWith('/'+item.case+'.mp4')){
   fail('The video could not load. The input card is available. Open the included local launcher for full playback.');
   drawRoad();
 }
});
function roadLoop(){
 if(clip.paused||clip.seeking){if(!clip.paused)requestAnimationFrame(roadLoop);return;}
 const t=clamp(Math.floor((clip.currentTime+.0002)*fps)/fps-2,-2,5);
 if(Math.abs(t-sec)>.001){sec=t;tickRoad();}
 if(sec>=5){clip.pause();return;}
 requestAnimationFrame(roadLoop);
}
clip.onplay=()=>{put('play','Ⅱ');el('play').setAttribute('aria-label','Pause scene');requestAnimationFrame(roadLoop);};
clip.onpause=()=>{put('play','▶');el('play').setAttribute('aria-label','Play scene');};
el('play').onclick=()=>{
 if(!clip.paused){clip.pause();return;}
 if(sec>=5)seekTo(-2);
 clip.play().catch(()=>fail('Playback was blocked. Use the local launcher and press Play.'));
};
el('film').onclick=()=>el('play').click();
el('scrub').oninput=e=>{clip.pause();seekTo(+e.target.value);};
el('reset').onclick=()=>{clip.pause();seekTo(0);};
el('scene').onchange=e=>selectCase(e.target.value);
el('group').onchange=e=>setGroup(e.target.value);
function step(d){selectCase(cases[(cases.indexOf(item)+d+cases.length)%cases.length].case);}
el('backCase').onclick=()=>step(-1);
el('nextCase').onclick=()=>step(1);
el('channels').onclick=e=>{
 if(!e.target.dataset.view) return;
 channel=+e.target.dataset.view;choice('channels','view',channel);drawRoad();
};
el('plots').onclick=e=>{
 if(!e.target.dataset.plot)return;
 plot=e.target.dataset.plot;choice('plots','plot',plot);drawPlot();
};
el('actual').onclick=()=>{
 if(hidden.has(TRUTH))hidden.delete(TRUTH);else hidden.add(TRUTH);
 pressed(el('actual'),!hidden.has(TRUTH));drawPlot();
};
el('full').onclick=()=>{
 clip.pause();
 const body=showModal(item.case+' · Forecast input');
 make('p','Five paired frames, earliest first. The last row is the prediction time.',body);
 const img=make('img','',body);img.alt='Complete input sequence';img.src=card.src;
};
el('reviewButton').onclick=()=>{
 clip.pause();
 const body=showModal(item.case+' · Label review');
 make('p','These color images come from the larger camera frame, at −2 s and 0 s. They were used for labeling after predictions were sealed. The actual model input is cropped more tightly.',body);
 if(item.note)make('p',item.note,body);
 const img=make('img','',body);img.alt='Fuller color camera frames used in review';img.src='media/labels/'+item.case+'.jpg';
};
el('numeric').onclick=()=>{
 clip.pause();
 const body=showModal(item.case+' · Coordinates');
 make('p','Positions in metres at each second. Positive x is forward and positive y is right, relative to the last input.',body);
 const wrap=make('div','',body);wrap.className='tablewrap';
 const table=make('table','',wrap),head=table.createTHead().insertRow();
 for(const t of ['Path','Axis','1 s','2 s','3 s','4 s','5 s'])make('th',t,head);
 const rows=table.createTBody();
 for(const name of [TRUTH,...currentModels()]){
   for(const idx of [0,1]){
     const row=rows.insertRow(),label=row.insertCell();label.style.color=colors[name];label.textContent=name;
     row.insertCell().textContent='xy'[idx];
     for(const xy of path(item,name))row.insertCell().textContent=fmt(xy[idx]);
   }
 }
};
const cols=['case','x1_m','y1_m','x2_m','y2_m','x3_m','y3_m','x4_m','y4_m','x5_m','y5_m'];
function parseCSV(text){
 if(text.length>1000000)throw Error('Expected a small CSV of numeric forecasts.');
 const lines=text.replace(/^\ufeff/,'').trim().split(/\r?\n/);
 const split=line=>line.split(',').map(s=>s.trim().replace(/^"([^"]*)"$/,'$1').trim());
 if(split(lines.shift()).join(',')!==cols.join(','))throw Error('Use the template column names in the supplied order.');
 const rows=Object.create(null);
 for(const line of lines){
   const lineData=split(line),id=lineData.shift();
   if(!/^[CES]\d\d$/.test(id)||Object.hasOwn(rows,id)||lineData.length!==10)throw Error('Each row needs a unique case ID and ten numbers.');
   if(lineData.some(v=>!/^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(v)||!Number.isFinite(+v)||Math.abs(+v)>=1000))throw Error('Missing or invalid coordinate in '+id+'. Use a decimal point and metres.');
   rows[id]=Array.from({length:5},(_,i)=>[+lineData[2*i],+lineData[2*i+1]]);
 }
 const result={};
 for(const [k,d]of Object.entries(STUDIES)){
   const used=Object.keys(rows).filter(id=>id.startsWith(k));
   if(used.length){
     if(used.length!==d.cases.length||!d.cases.every(c=>Object.hasOwn(rows,c.case)))throw Error('Supply all '+d.cases.length+' cases for '+sources[k]+'.');
     result[k]=Object.fromEntries(used.map(id=>[id,rows[id]]));
   }
 }
 if(Object.keys(result).length===0||Object.values(result).reduce((n,x)=>n+Object.keys(x).length,0)!==lines.length)throw Error('Unrecognized case set.');
 return result;
}
function exportSummary(){
 const rows=[['set','group','model','n','mean_error_m','one_second_m','five_second_m','passes']];
 const original=group;
 for(const g of Object.keys(STUDIES[study].scores)){
   group=g; cases=STUDIES[study].cases.filter(x=>[x.panel,x.subtype].includes(g));
   if(!cases.length)continue;
   for(const n of currentModels()){
     const a=summary(n);
     rows.push([study,g,n,cases.length,fmt(a.ade,6),fmt(a.first,6),fmt(a.end,6),a.passes??'']);
   }
 }
 group=original;cases=STUDIES[study].cases.filter(x=>[x.panel,x.subtype].includes(group));
 const url=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\r\n')+'\r\n'],{type:'text/csv'}));
 const a=document.createElement('a');a.href=url;a.download='comparison-'+study+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
el('openImport').onclick=()=>{
 clip.pause();
 const body=showModal('Compare another model');
 make('p','Use the blind kit for a new run. Keep the scoring files and this viewer closed until the predictions are saved. Each row contains a case ID and five pairs of positions in metres.',body);
 make('p','Choose a completed CSV for one study or all three. The file stays in this tab and clears on reload. Nothing is uploaded.',body);
 const input=make('input','',body);input.type='file';input.accept='.csv,text/csv';input.id='pickCSV';input.setAttribute('aria-label','Choose forecast CSV');
 const result=make('p','',body);result.id='importError';result.setAttribute('role','alert');
 input.onchange=async()=>{
   const f=input.files[0];if(!f)return;
   try{
     if(f.size>1000000)throw Error('This file is too large for the forecast template.');
     const sets=parseCSV(await f.text());
     entries.clear();for(const [k,v]of Object.entries(sets))entries.set(k,v);
     hidden.delete(USER);
     if(!entries.has(study))setStudy(Object.keys(sets)[0]);
     put('openImport','✓ CSV loaded');el('modal').close();renderTable();drawPlot();
   }catch(err){result.textContent=err.message;}
 };
 if(entries.size){
   make('p','Loaded for '+[...entries.keys()].map(k=>sources[k]).join(', ')+'.',body);
   const row=make('div','',body);row.className='lineup';
   if(entries.has(study))make('button','Download this comparison',row).onclick=exportSummary;
   make('button','Clear imported results',row).onclick=()=>{entries.clear();put('openImport','＋ Compare a CSV');el('modal').close();renderTable();drawPlot();};
 }
};
for(const key of Object.keys(STUDIES)){
 const button=make('button',sources[key],el('sources'));button.dataset.study=key;
 button.onclick=()=>setStudy(key);
}
function navigate(){
 const page=location.hash.slice(1).split('/')[0],id=['surround','method'].includes(page)?page:'benchmark';
 for(const section of document.querySelectorAll('main>section'))section.hidden=section.id!==id;
 for(const a of document.querySelectorAll('nav a')){
   if(a.hash==='#'+id)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
 }
 clip.pause();el('rigVideo').pause();fail('');
 if(id==='surround')startRig();
 if(id==='benchmark'){
   const [,idStudy,g,code]=location.hash.slice(1).split('/');
   if(idStudy && Object.hasOwn(STUDIES,idStudy))setStudy(idStudy,g,code);
   else if(!item)setStudy('C');
   else drawPlot();
 }
 document.title='Drive Lab · '+document.querySelector('nav [aria-current]').textContent;
 window.scrollTo(0,0);
}
new ResizeObserver(()=>{
 if(chartSize[0]!==el('chart').clientWidth||chartSize[1]!==el('chart').clientHeight)drawPlot();
}).observe(el('chart'));
window.addEventListener('hashchange',navigate);
window.addEventListener('DOMContentLoaded',navigate);
document.addEventListener('keydown',e=>{
 if(el('modal').open||el('benchmark').hidden||/^(BUTTON|A|INPUT|SELECT|SUMMARY)$/.test(e.target.tagName)||e.metaKey||e.ctrlKey||e.altKey)return;
 if(e.code==='Space'){e.preventDefault();el('play').click();}
 if(e.code==='ArrowLeft'||e.code==='ArrowRight'){
  e.preventDefault();const s=e.code==='ArrowLeft'?-1:1;
  if(e.shiftKey)step(s);else{clip.pause();seekTo(sec+s/fps);}
 }
});

for(const [code,task] of Object.entries(STUDIES)){
  const line=make('p','',el('audit'));line.className='lineup';
  make('strong',sources[code]+' · '+task.cases.length,line);
  for(const [filename,caption] of [['cases.csv','CSV'],['trajectories.json','All paths'],['scores.json','Scores'],['protocol.json','Protocol'],['direct.jsonl','Forecasts'],['receipt.json','Receipt']]){
    const a=make('a',caption,line);a.href='results/'+code+'/'+filename;
  }
}

if(typeof RESEARCH!=='undefined' && RESEARCH && el('researchSection')){
  const secEl=el('researchSection');
  secEl.hidden=false;
  make('h2','Follow-up studies & ablations',secEl);
  make('p','Offline diagnostic and modeling extensions evaluated against the same sealed C (32), E (61), and S (32) splits without modifying any original receipts or ground-truth files. The Argoverse 2 inputs of the driving networks, the probes and the students have limited-range brightness (see “How the reference paths were built”).',secEl);

  if(RESEARCH.reports?.length){
    const bar=make('div','',secEl);bar.className='research-links';
    for(const r of RESEARCH.reports){
      const sp=make('span','',bar);
      const am=make('a',r.title+' (MD)',sp);am.href=r.md;
      make('span',' · ',sp);
      const aj=make('a','JSON',sp);aj.href=r.json;
    }
  }

  if(RESEARCH.benchmark){
    const bm=RESEARCH.benchmark,card=make('div','',secEl);card.className='research-card';
    make('h3','Driving benchmark · simulator '+bm.simulator,card);
    make('p',bm.worlds+' general worlds and separate pedestrian crossings, '+bm.episodes+' drives, all set before any of these drivers saw them. The earlier simulator scores on this page are from 1.0.0 and cannot be compared: there, a driver who ignored lights and cross traffic passed most of those worlds.',card);
    const names={'current-seven':'road_r2, seven cameras','fixed-seven':'c2, seven cameras','fixed-front':'c2, front camera only',openpilot:'Stock openpilot',blind:'Driver who does not look'};
    const share=(g,d)=>bm.passes[g][d]?bm.passes[g][d].join('/'):'—';
    addTable(card,['Driver','All general worlds','Lights that need a stop','Stop signs with cross traffic','Walkers who pause'],
      Object.entries(names).map(([d,title])=>[title,...['general','stop_light','stop_yield_cross','pause'].map(g=>share(g,d))]));
    addTable(card,['Question fixed in advance','Worlds','Difference in points','95% interval'],
      bm.answers.map(a=>[a.question,a.worlds,fmt(a.points,1),fmt(a.low,1)+' to '+fmt(a.high,1)]));
    make('p','Nothing in the image marks a stop sign, so openpilot cannot know about one. Cars in this simulator brake more than twice as hard as real tires allow.',card);
  }

  if(RESEARCH.stopAudit){
    const card=make('div','',secEl);card.className='research-card';
    make('h3','1. Stop & red-light root cause + internal ONNX heads',card);
    const hc=RESEARCH.stopAudit.headsCases;
    const braking=['S08','S15','S17','S24'].filter(k=>hc?.[k]?.scarab).map(k=>fmt(hc[k].scarab.meta_brake_press_0_2_4[0])+' on '+k).join(', ');
    const moving=['S08','S15','S17','S24'].filter(k=>hc?.[k]?.scarab&&hc[k].lead_mps!=null).map(k=>fmt(hc[k].lead_mps,1)+' m/s on '+k).join(', ');
    make('p','Scarab already detects the lead vehicle (lead_prob 0.993–1.000 on S08/S15/S17/S24), but predicts it continuing forward.'+(moving?' Each lead was still moving at the last input: '+moving+'.':'')+(braking?' At the last input, meta.brake_press is '+braking+'.':'')+' On AV2 inputs, the wide view is monochrome and 4/11 S/red_light signals sit outside the narrow color crop.',card);
    if(hc && Object.keys(hc).length){
      const hrows=[];
      for(const [cid,info] of Object.entries(hc)){
        const sc=info.scarab;if(!sc)continue;
        hrows.push([cid,fmt(info.obs_x5_m,1)+' m',fmt(sc.plan_x5_m,1)+' m',fmt(sc.lead_prob_t0_t2_t4[0],3),fmt(sc.lead_t0_xyva[0],1)+' m @ '+fmt(sc.lead_t0_xyva[2],1)+' m/s',fmt(sc.meta_brake_press_0_2_4[0],3)]);
      }
      addTable(card,['Case','Obs x5','Scarab x5','lead_prob','Lead t0 (x, v)','meta.brake_press'],hrows);
    }
  }

  if(RESEARCH.probe){
    const pr=RESEARCH.probe,card=make('div','',secEl);card.className='research-card';
    make('h3','2. Frozen-Scarab stop & deceleration probe ('+pr.dataset.train_n+' disjoint train / '+pr.dataset.dev_n+' dev)',card);
    make('p','Lightweight linear/MLP probes fit strictly on disjoint AV2 train/ clips (zero overlap with C, E, S, or R01–R20) and calibrated on probe_dev only. Confirms stop/decel intent is linearly readable from Scarab’s frozen 512-d hidden state.',card);
    const pmodels=['Scarab','Springbok','Scarab + Linear(hidden+parsed)','Scarab + Moving Linear(hidden_512)','Scarab + Moving Linear(hidden+parsed)'];
    const pgroups=[['E/stop','stop'],['S/stop','stop'],['S/red_light','stop'],['E/depart','depart'],['C/fixed','ade']];
    addTable(card,['Model','E/stop (ADE, pass)','S/stop (ADE, pass)','S/red_light (ADE, pass)','E/depart (pass, ADE)','C/fixed (ADE, still)'],highlightRows(pmodels,pgroups,pr.highlights));
  }

  if(RESEARCH.structuredIntent){
    const si=RESEARCH.structuredIntent,card=make('div','',secEl);card.className='research-card';
    make('h3','3. 125-case blind VLM hybrids: structured intent (STOP / DEPART / YIELD / CRUISE)',card);
    make('p','Zero-API-cost blind Gemini pass predicting discrete intent, stopping distance, and decel directly from past-only cards, compared against standalone openpilot and prior coordinate-only VLM hybrids.',card);
    const smodels=['Scarab','Springbok','Scarab + Intent STOP (1.5)','Scarab + Intent STOP+YIELD (dist)','Springbok + Intent STOP (1.5)','Springbok + Intent STOP+YIELD (dist)','Scarab + Gemini STOP (coord 1.5)','Scarab + ChatGPT STOP (coord 1.5)'];
    const sgroups=[['E/stop','stop'],['S/stop','stop'],['S/red_light','stop'],['E/depart','depart_still'],['E/conflict','clear_and_progress'],['C/fixed','ade']];
    addTable(card,['Model','E/stop','S/stop','S/red_light','E/depart','E/conflict','C/fixed'],highlightRows(smodels,sgroups,si.highlights));
  }

  if(RESEARCH.conflictBev){
    const cb=RESEARCH.conflictBev,card=make('div','',secEl);card.className='research-card';
    make('h3','4. 360° surround BEV sidecar on E/conflict ('+cb.cases_count+' AV2 scenes, 10 Hz)',card);
    make('p','Passive YOLOX-S ground-plane BEV tracking over [−2.0 s, 0.0 s] across all '+cb.cases_count+' E/conflict clips. '+conflictText(cb),card);
    const brows=[];
    for(const [id,lbl] of LAYOUTS){
      const x=cb.pooled[id];
      brows.push([lbl,fmt(100*x.recall,1)+'% ('+x.matched_observations+'/'+x.gt_observations+')',x.median_loc_error_m===null?'—':fmt(x.median_loc_error_m)+' m',x.conflict_sweeps_matched+'/'+x.conflict_sweeps_present,x.conflict_cases_detected+'/'+cb.cases_count,x.window_alerts_total+' ('+x.window_non_forward_alerts+' nf)']);
    }
    addTable(card,['Cameras','360° ring recall','Med. error','Conflict sweeps','Cases hit','Sidecar alerts (non-fwd)'],brows);
  }

  if(RESEARCH.studentV2){
    const sv=RESEARCH.studentV2,card=make('div','',secEl);card.className='research-card';
    const spN=sv.dataset_sp.total,v2N=sv.dataset_v2.total;
    make('h3','5. Frozen Springbok vs Scarab (#1A, n='+spN+') & 20 Hz RGB + Scarab student (#1B, n='+v2N+')',card);
    make('p','Matched 125-clip Springbok (16,384-d) vs Scarab (512-d) separability probes and 410-clip 20 Hz PyTorch RGB CNN + Scarab students trained on Apple Silicon MPS GPU (3-seed ensemble, zero test-set tuning).',card);
    const rrows=[];
    for(const [k,v] of Object.entries(sv.part_1a_probes)){
      rrows.push([k,String(v.dim),'<0.2 ms',fmt(v.dev_stop_auc,3),fmt(v.test_auc.E_stop,3)+' / '+fmt(v.test_auc.E_moving_stop,3),fmt(v.test_auc.S_stop,3),fmt(v.test_auc.C_slow,3)]);
    }
    for(const [k,v] of Object.entries(sv.part_1b_students)){
      rrows.push([k,v.params?v.params.toLocaleString():'Linear',v.cpu_latency_ms===null?'<0.2 ms':fmt(v.cpu_latency_ms,2)+' ms',fmt(v.dev_stop_auc,3),fmt(v.test_auc.E_stop,3)+' / '+fmt(v.test_auc.E_moving_stop,3),fmt(v.test_auc.S_stop,3),fmt(v.test_auc.C_slow,3)]);
    }
    addTable(card,['Variant','Dim / Params','CPU latency','Dev AUC','E AUC (all/mov)','S AUC','C slow AUC'],rrows);
    const vmodels=['Scarab','Springbok','Scarab + Probe-'+spN+' (Moving)','Springbok + Probe-'+spN+' (Moving)','Scarab + '+v2N+' Moving Linear(h+p)','Scarab + 20Hz RGB-Narrow CNN Only','Scarab + 20Hz RGB-Narrow Student','Scarab + 20Hz RGB-UpperFOV Student'];
    const vgroups=[['E/stop','stop'],['S/stop','stop'],['S/red_light','stop'],['E/depart','depart'],['C/fixed','ade']];
    addTable(card,['Model','E/stop','S/stop','S/red_light','E/depart','C/fixed'],highlightRows(vmodels,vgroups,sv.highlights));
  }

  if(RESEARCH.fusionAblation){
    const fa=RESEARCH.fusionAblation,card=make('div','',secEl);card.className='research-card';
    make('h3','6. Probe + Structured VLM agreement fusion ('+fa.total_cases+' cases)',card);
    make('p','A priori moving-only gating combining Scarab’s 20 Hz probe with blind structured VLM intent (zero test-set tuning). Cuts false stills on C/fixed while keeping E/depart and E/green_light protected.',card);
    const fmodels=['Scarab','Springbok','Scarab + VLM Moving-Only','Scarab + Probe + VLM Agree','Scarab + Probe + VLM Soft','Springbok + VLM Moving-Only','Springbok + Probe + VLM Agree','Springbok + Probe + VLM Soft'];
    const fgroups=[['E/stop','stop'],['S/stop','stop'],['S/red_light','stop'],['E/depart','depart_still'],['E/conflict','clear_and_progress'],['E/control','clear_and_progress'],['C/fixed','ade']];
    addTable(card,['Model','E/stop','S/stop','S/red_light','E/depart','E/conflict','E/control','C/fixed'],highlightRows(fmodels,fgroups,fa.highlights));
  }

  if(RESEARCH.bevGovernor){
    const bg=RESEARCH.bevGovernor,card=make('div','',secEl);card.className='research-card';
    make('h3','7. Zero-VLM 360° BEV Corridor-TTC yield governor (E/conflict + E/control)',card);
    make('p','Purely kinematic yield governor using confirmed bev.py tracks (zero VLM, zero learned weights). '+governorText(bg.groups),card);
    const grows=[];
    for(const m of GOVERNOR_MODELS){
      const c=bg.groups.conflict?.[m],t=bg.groups.control?.[m];
      if(!c||!t)continue;
      grows.push([m,c.clear_and_progress+'/'+c.n,fmt(c.ade_m)+' m',fmt(c.endpoint_m)+' m',t.clear_and_progress+'/'+t.n,fmt(t.ade_m)+' m',t.predicted_still+'/'+t.n]);
    }
    addTable(card,['Model','E/conflict clear+prog','Conflict ADE','Conflict 5 s err','E/control clear+prog','Control ADE','Control still'],grows);
  }

  if(RESEARCH.closedLoopSim){
    const cs=RESEARCH.closedLoopSim,card=make('div','',secEl);card.className='research-card';
    make('h3','8. Original simulator benchmark (1.0.0) · 25 development cases',card);
    make('p','This historical comparison used simulator-provided vehicle positions for the DAgger models. All 25 scenarios were inspected during development. See the camera study for the separate holdout and camera-derived tracks.',card);
    make('p','stock_scarab and hybrid_v1 are not valid openpilot baselines. Their images had the wrong field of view, horizon and camera height for the network, so these rows say nothing about how openpilot drives. T04 is labeled a left turn but its route goes straight, so the turn group has four real turns. Every policy passed T04. It was the only turn case that stock_scarab and hybrid_v1 passed, which leaves both at 0 of 4 real turns.',card);
    const invalid=['stock_scarab','hybrid_v1'];
    if(cs.videos?.length){
      const vbar=make('p','',card);vbar.className='lineup';
      for(const v of cs.videos){
        const a=make('a','▶ '+v.title+' (MP4)',vbar);a.href=v.href;
      }
    }
    const order=['oracle','stock_scarab','hybrid_v1','e2e_dagger_r0','e2e_dagger_r1','e2e_dagger_r2','e2e_dagger_r3'];
    const srows=[];
    for(const pname of order){
      const s=cs.overall?.[pname];if(!s)continue;
      srows.push([pname+(invalid.includes(pname)?' (invalid baseline)':''),s.full_pass+'/'+s.n+' ('+fmt(s.full_pass_pct,1)+'%)',fmt(s.mean_completion_pct,1)+'%',String(s.collisions),String(s.red_light_runs),String(s.stop_sign_misses),String(s.off_road),String(s.timeouts),fmt(s.mean_step_ms,2)+' ms']);
    }
    addTable(card,['Policy','Pass','Comp %','Col','Red','Stop miss','Off-road','Timeout','Step ms'],srows);
  }

  if(RESEARCH.foresterSafety){
    const fs=RESEARCH.foresterSafety,card=make('div','',secEl);card.className='research-card';
    make('h3','9. 2023 Subaru Forester Sport safety & CAN stack — '+fs.badge,card);
    make('p','The 50 segments cover a single reference vehicle. Its recorded configuration specified noOutput. All 30,000 interface samples reported elm327 with controls disabled. Offline replay cannot establish physical bus isolation or validate braking limits.',card);
    if(fs.longitudinal){
      const lt=fs.longitudinal.totals,sc=fs.longitudinal.static_opendbc_constants;
      addTable(card,['Metric','Observed (50 segments)','Static opendbc bound','Status'],[
        ['Valid CAN updates',lt.valid_updates.toLocaleString(),'—','PASSIVE'],
        ['Cruise_Throttle max',String(lt.throttle_max_obs),String(sc.THROTTLE_MAX),boundStatus(lt.throttle_max_obs,sc.THROTTLE_MAX)],
        ['Cruise_RPM max',String(lt.rpm_max_obs),String(sc.RPM_MAX),boundStatus(lt.rpm_max_obs,sc.RPM_MAX)],
        ['Brake_Pressure max (active)',String(lt.brake_max_obs),String(sc.BRAKE_MAX),lt.brake_active_updates+' ACTIVE BRAKE'],
        ['FCW / AEB nonzero / PCB_Off',lt.fcw_updates+' / '+lt.aeb_nonzero_updates+' / '+lt.pcb_off_updates,'—','UNPROVEN COEXIST'],
      ]);
    }
    if(fs.audit?.gates?.length){
      addTable(card,['Hardware Gate','Status','Evidence'],fs.audit.gates.map(g=>[g.gate,g.status,g.evidence]));
    }
  }

  if(RESEARCH.e2eOffline||RESEARCH.shadowLab){
    const card=make('div','',secEl);card.className='research-card';
    make('h3','10. Causal motion inputs and passive shadow replay',card);
    if(RESEARCH.e2eOffline){
      const eo=RESEARCH.e2eOffline;
      make('p','E2EUrbanPlanner ('+eo.params.toLocaleString()+' params · CPU '+fmt(eo.latency.cpu_ms,2)+' ms · MPS '+fmt(eo.latency.mps_ms??0,2)+' ms) pretrained on 410 disjoint AV2 clips with 25% Scarab modality dropout and continuous decel calibration (dev AUC '+fmt(eo.dev_stop_auc,3)+', plan ADE '+fmt(eo.dev_plan_ade_m,2)+' m).',card);
      const erows=[];
      for(const [gk,lbl] of [['E/stop','E/stop'],['E/depart','E/depart'],['E/green_light','E/green_light'],['S/stop','S/stop'],['S/move','S/move'],['C/fixed','C/fixed']]){
        for(const mn of ['stock_scarab','e2e_offline_av2','e2e_offline_rgb_only']){
          const x=eo.highlights[gk]?.[mn];if(!x)continue;
          erows.push([lbl,({stock_scarab:'Scarab',e2e_offline_av2:'Scarab + adjustment',e2e_offline_rgb_only:'Scarab + RGB adjustment'})[mn],x.stop+'/'+x.n,x.depart===undefined?'—':x.depart+'/'+x.n,x.predicted_still+'/'+x.n,fmt(x.ade_m)+' m',fmt(x.endpoint_m)+' m']);
        }
      }
      addTable(card,['Group','Model','Stop','Depart','Pred still','ADE','5 s err'],erows);
    }
    if(RESEARCH.shadowLab){
      const sl=RESEARCH.shadowLab;
      make('p','Offline replay covered '+sl.total_events+' recorded urban clips. There were '+sl.brake_disagree_n+' brake/stop disagreements ('+fmt(sl.brake_disagree_pct,1)+'%), '+sl.ablation_changed_n+' stop estimates that shifted by at least 0.35 when Scarab features were removed ('+fmt(sl.ablation_changed_pct,1)+'%). Camera alerts occurred on '+sl.bev_alert_clips+' of '+sl.bev_available+' clips with surround coverage. The review rule identified '+sl.scarab_miss_flagged+'/'+sl.scarab_miss_total+' Scarab stop misses (post-hoc).',card);
      addTable(card,['Top mined case','Panel','Score','E2E p_stop','RGB p_stop','Scarab last','BEV alerts'],sl.top_5.map(e=>[e.case,e.study+'/'+e.panel,fmt(e.divergence_score,2),fmt(e.e2e_p_stop,2),fmt(e.e2e_p_stop_rgb_only,2),fmt(e.scarab_last_step_m,2)+' m',e.bev_alert_count==null?'n/a':String(e.bev_alert_count)]));
    }
  }
}
