'use strict';
const $ = id => document.getElementById(id);
const put = (id, text) => { $(id).textContent = text; };
function node(tag, parent, text, cls) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  parent.append(el);
  return el;
}
function option(id,value,text) { const el=node('option',$(id),text);el.value=value; }
const fmt = (n,p=1) => Number(n).toFixed(p);
const pct = n => fmt(n)+'%';
const int = n => Number(n).toLocaleString('en-US');
const delta = n => (n>0?'+':'')+fmt(n);
const data=researchData;
const cameraNames={FRONT:'Front',FRONT_RIGHT:'Front R',RIGHT:'Right',REAR_RIGHT:'Rear R',REAR_LEFT:'Rear L',LEFT:'Left',FRONT_LEFT:'Front L'};
const fullNames={FRONT:'Front center',FRONT_LEFT:'Front left',FRONT_RIGHT:'Front right',RIGHT:'Right side',LEFT:'Left side',REAR_LEFT:'Rear left',REAR_RIGHT:'Rear right'};
const sampleNames={near:'Nearby traffic',person:'Pedestrians',rear:'Behind the car'};
const defaults={near:'REAR_LEFT',person:'FRONT',rear:'REAR_RIGHT'};
const colors={mint:'#78e7c7',gold:'#f3c379',edge:'#24383e',ice:'#a7b9c2',ink:'#0b1417'};
const reportError=message=>{put('issue',message);$('issue').hidden=false};
const cameraButton={};
let clip=ringReplay.clips[0], current=12, selected=defaults[clip.kind], playing=false;
let timer=0, cache=new Map(), marker=0, probe=null;
function imageFor(row){
  if(cache.has(row.image))return cache.get(row.image);
  const picture=new Image();
  const result=new Promise((resolve,reject)=>{picture.onload=()=>resolve(picture);picture.onerror=reject;});
  cache.set(row.image,result);
  picture.src='frames/'+row.image;
  return result;
}
function drawView(canvas, image, view, small){
  const pen=canvas.getContext('2d');
  const W=canvas.width,H=canvas.height;
  const [sx,sy,sw,sh]=view.tile;
  const fit=small?Math.max(W/sw,H/sh):Math.min(W/sw,H/sh);
  const w=fit*sw,h=fit*sh,x=(W-w)/2,y=(H-h)/2;
  pen.fillStyle='#070d0e';pen.fillRect(0,0,W,H);
  pen.drawImage(image,sx,sy,sw,sh,x,y,w,h);
  if(!small && $('boxes').checked){
    for(const d of view.boxes){
      const [a,b,c,e]=d.box;
      const px=x+a*w,py=y+b*h,bw=(c-a)*w,bh=(e-b)*h;
      pen.lineWidth=4;pen.strokeStyle='#081519a0';pen.strokeRect(px,py,bw,bh);
      pen.lineWidth=2;pen.strokeStyle=d.label==='person'?colors.gold:colors.mint;pen.strokeRect(px,py,bw,bh);
      if (bw>92 && bh>46){
        pen.font='500 17px ui-monospace,monospace';
        const text=d.label+' '+Math.round(100*d.score)+'%';
        const tw=pen.measureText(text).width+13;
        const tx=Math.max(0,Math.min(px,W-tw)),ty=Math.min(y+h-26,Math.max(y+4,py-27));
        pen.fillStyle=pen.strokeStyle;pen.fillRect(tx,ty,tw,26);
        pen.fillStyle='#09161a';pen.fillText(text,tx+6,ty+19);
      }
    }
  }
}
function drawMap(row) {
  const p=$('map').getContext('2d');
  p.clearRect(0,0,880,880);
  p.save();p.translate(440,440);
  const size=Number($('range').value);
  const pi=Math.PI, meter=384/size;
  const [a,b]=data.frusta[clip.id][selected]||({FRONT:[0,47],FRONT_LEFT:[-45,62.5],LEFT:[-99,62.5],REAR_LEFT:[-153,62.5],REAR_RIGHT:[153,62.5],RIGHT:[99,62.5],FRONT_RIGHT:[45,62.5]})[selected];
  const first=(a-b/2-90)*pi/180, last=(a+b/2-90)*pi/180;
  p.beginPath();p.moveTo(0,0);p.arc(0,0,389,first,last);p.closePath();
  p.fillStyle='rgba(99,223,198,0.095)';p.fill();
  p.strokeStyle='#406b69';p.lineWidth=1.6;p.stroke();
  p.lineWidth=1.25;p.strokeStyle=colors.edge;
  for(const r of (size===15?[5,10,15]:[10,20,30,35])){
    p.beginPath();p.arc(0,0,r*meter,0,pi*2);p.stroke();
  }
  p.beginPath();p.moveTo(-390,0);p.lineTo(390,0);p.moveTo(0,-390);p.lineTo(0,390);p.stroke();
  p.font='20px -apple-system,BlinkMacSystemFont,sans-serif';p.fillStyle='#829b9e';p.textAlign='center';
  for(const d of [['FRONT',0,-402],['REAR',0,420],['L',-411,6],['R',411,6]])p.fillText(...d);
  p.font='20px monospace';p.fillStyle='#8fa9ad';
  for(const r of (size===15?[5,10,15]:[10,20,30]))p.fillText(r+'m',r*meter*.707+23,-r*meter*.707-7);
  p.beginPath();p.arc(0,0,401,0,pi*2);p.clip();
  if($('truth').checked){
    p.strokeStyle=colors.ice;p.lineWidth=2.25;
    for(const [x,y] of row.labels)p.strokeRect(-y*meter-7,-x*meter-7,14,14);
  }
  for(const t of row.tracks){
    const x=-t.y*meter,y=-t.x*meter;
    const color=t.status==='observed'?colors.mint:colors.gold;
    p.globalAlpha=t.views.includes(selected)?1:.68;
    p.fillStyle=color;p.strokeStyle=color;
    if($('uncertainty').checked){
      p.lineWidth=1.8;p.beginPath();p.arc(x,y,t.sigma*meter,0,pi*2);p.stroke();
    }
    p.lineWidth=3;p.beginPath();p.moveTo(x,y);
    p.lineTo(x-t.vy*meter*.36,y-t.vx*meter*.36);p.stroke();
    p.beginPath();p.arc(x,y,t.tag==='person'?5.7:7,0,pi*2);p.fill();
    if(t.id===probe){
      p.strokeStyle='#FFFFFF';p.globalAlpha=1;
      p.lineWidth=2.8;p.beginPath();p.arc(x,y,17,0,2*pi);p.stroke();
      p.font='600 23px monospace';p.textAlign=(x>290?'right':'left');
      p.fillStyle='#ffffff';p.fillText('#'+t.id,x+(x>290?-23:23),y-12);
    }
    if(t.views.includes(selected)){
      p.lineWidth=2.2;p.beginPath();p.arc(x,y,11,0,pi*2);p.stroke();
    }
  }
  p.globalAlpha=1;p.scale(meter/11,meter/11);p.fillStyle='#e5f5f6';p.beginPath();p.roundRect(-11,-31,22,51,6);p.fill();
  p.fillStyle='#476771';p.fillRect(-8,-21,16,10);p.fillRect(-8,7,16,6);
  p.restore();
  const visible=row.tracks.filter(t=>Math.hypot(t.x,t.y)<=size*401/384).sort((a,b)=>Math.hypot(a.x,a.y)-Math.hypot(b.x,b.y));
  put('numTracks',visible.length+' tracks');
  const currentFocus=$('track').matches(':focus');
  const chosen=visible.find(t=>t.id===probe);
  if(!currentFocus||!playing){
    $('track').replaceChildren();option('track','', 'Select on map');
    for(const tr of visible)option('track',tr.id,'#'+tr.id+' · '+tr.tag+' · '+fmt(Math.hypot(tr.x,tr.y))+' m');
    $('track').value=chosen?String(probe):'';
  }
  const tracking=chosen?fmt(Math.hypot(chosen.x,chosen.y))+' m away  ·  uncertainty '+fmt(chosen.sigma,2)+' m  ·  '+(chosen.status==='observed'?'Observed':'Predicted for '+fmt(chosen.age,2)+' s')+'  ·  '+chosen.views.map(k=>fullNames[k]).join(', '):probe!=null?'Track left the visible area.':'Select a dot to see distance, uncertainty and the source views.';
  put('trackInfo',tracking);

}
async function renderFrame() {
  const id=++marker, row=clip.frames[current];
  const im=await imageFor(row).catch(()=>{reportError('A camera group could not be opened. Keep the frames folder beside this page.');return null;});
  if(!im || id!==marker)return;
  const view=row.views[selected];
  drawView($('camera'),im,view,false);
  for(const key of ringReplay.cameras){
    let v=cameraButton[key];
    drawView(v.querySelector('canvas'),im,row.views[key],true);
    v.setAttribute('aria-pressed',String(key===selected));
  }
  drawMap(row);
  put('activeCam',fullNames[selected].toUpperCase());
  put('skew',view.boxes.length+' boxes');
  put('stamp',row.seconds.toFixed(1)+' / '+clip.frames.at(-1).seconds.toFixed(1)+' s');
  put('caption',clip.id+' · Group '+(current+1)+' of '+clip.frames.length+' · '+fullNames[selected]+' exposure '+fmt(view.lag)+' ms before the last view.');
  $('timeline').value=String(current);
}
function play(start){
  clearInterval(timer);playing=start;
  put('play',start?'Ⅱ Pause':'▶ Play');
  $('play').setAttribute('aria-label',start?'Pause camera replay':'Play camera replay');
  if(start) timer=setInterval(()=>{current=(current+1)%clip.frames.length;renderFrame();},1000/Number($('rate').value));
}
function initReplay(){
  for(const c of ringReplay.clips)option('recording',c.id,c.id+'   ·   '+sampleNames[c.kind]);
  for(const key of ringReplay.cameras){
    const b=node('button',$('views'));
    b.type='button';b.setAttribute('aria-label',fullNames[key]);
    const thumb=node('canvas',b);thumb.width=200;thumb.height=130;
    node('span',b,cameraNames[key]);cameraButton[key]=b;
    b.onclick=()=>{selected=key;renderFrame();};
  }
  $('recording').onchange=e=>{
    play(false);clip=ringReplay.clips.find(c=>c.id===e.target.value);
    cache=new Map();probe=null;selected=defaults[clip.kind];current=12;renderFrame();
  };
  $('timeline').oninput=e=>{play(false);current=Number(e.target.value);renderFrame();};
  $('play').onclick=()=>play(!playing);
  $('range').onchange=()=>drawMap(clip.frames[current]);
  $('track').onchange=e=>{play(false);probe=e.target.value?Number(e.target.value):null;drawMap(clip.frames[current]);};
  $('map').onclick=e=>{
    const box=e.currentTarget.getBoundingClientRect();
    const ratio=880/Math.min(box.width,box.height);
    const x=(e.clientX-box.x-box.width/2)*ratio,y=(e.clientY-box.y-box.height/2)*ratio;
    const meter=384/Number($('range').value);
    const row=clip.frames[current];
    const hits=row.tracks.map(t=>[Math.hypot(x+t.y*meter,y+t.x*meter),t.id]).sort((a,b)=>a[0]-b[0]);
    probe=hits.length && hits[0][0]<=29?hits[0][1]:null;
    play(false);drawMap(row);
  };
  $('rate').onchange=()=>play(playing);
  for(const id of ['boxes','truth','uncertainty'])$(id).onchange=renderFrame;
  document.addEventListener('visibilitychange',()=>{if(document.hidden)play(false);});
  renderFrame();
}
function facts(id,items) {
  const el=$(id);el.replaceChildren();
  for(const [head,value,caption] of items){
    const part=node('div',el);
    node('small',part,head);node('strong',part,value);node('span',part,caption);
  }
}
function bars(id,items){
  const group=$(id);group.replaceChildren();
  for(const [i,[title,value]] of items.entries()){
    const bar=node('div',group,undefined,'bars'+(i===items.length-1?' final':''));
    const head=node('div',bar);node('span',head,title);node('strong',head,pct(value));
    const line=node('mark',bar);node('i',line).style.width=value+'%';
  }
}
function updateDepth(){
  const sector=data.sectors[$('zone').value], classKey=$('category').value, d=data.depth;
  const layout=[['center','Front center'],['forward_three','Three forward'],['forward_plus_rear','Forward plus rear pair'],['all_seven','All seven']];
  bars('direction',layout.map(([key,title])=>[title,sector.recall_pct[key]]));
  put('zoneText',int(sector.all_seven)+' of '+int(sector.n)+' labeled observations matched with seven views. The chart uses current-frame depth before tracking.');
  const rows=[['flat','Original ground projection'],['corrected_plane','Corrected ground height'],['depth','Depth from seven views'],['tracked','With temporal tracking']];
  bars('method',rows.filter(([k])=>d[k+classKey]).map(([k,c])=>[c,d[k+classKey].recall_pct]));
  const tr=d['tracked'+classKey];
  put('timingText',int(tr.matched)+' of '+int(tr.observations)+' matched with tracking. Median position error among matches was '+fmt(tr.median_m,2)+' m.');
}
function initDepth(){
  const d=data.depth,t=d.tracked;
  facts('depthNumbers',[
    ['Tracked recall',pct(t.recall_pct),int(t.matched)+' of '+int(t.observations)+' labeled observations'],
    ['Median error',fmt(t.median_m,2)+' m','Previously '+fmt(d.flat.median_m,2)+' m among matches'],
    ['Confirmed tracks',pct(d.confirmed.recall_pct),'Two or more observations required'],
  ]);
  for(const [k,title] of Object.entries({all:'All directions',front:'Front',rear:'Rear',left:'Left side',right:'Right side',near_side:'Nearby sides'}))option('zone',k,title);
  $('zone').onchange=updateDepth;$('category').onchange=updateDepth;
  updateDepth();
  put('observations','Tracking found more objects and also kept more unmatched estimates. '+pct(t.matched_predictions_pct)+' of all track estimates matched eligible labels, compared with '+pct(d.flat.matched_predictions_pct)+' for the original projection. Pedestrian recall went from '+pct(d.flat_person.recall_pct)+' to '+pct(d.tracked_person.recall_pct)+'.');
  put('outages','When two three-frame gaps were introduced per recording, the tracker matched '+pct(d.gap_only.recall_pct)+' of labels during the missing groups. The corresponding intact result was '+pct(d.intact_on_gap.recall_pct)+'. All 25 groups per recording were scored. The same 20 recordings also support a separate 120-group geometry check.');
}
const reasons={collision:'Collision',red_light_run:'Red crossing',stop_sign_miss:'Missed stop',off_road:'Off route',timeout:'Timeout'};
const outcome=r=>r.full_pass?'Passed':Object.keys(reasons).filter(k=>r[k]).map(k=>reasons[k]).join(', ');
const primary=data.rows.seven;
let activeCase=0,inspectPair=[],inspectLimit=20;
function svg(tag,attrs,text){
  const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const [k,v] of Object.entries(attrs))el.setAttribute(k,String(v));
  if(text!==undefined)el.textContent=text;
  $('trace').append(el);
}
function speedPlot(id,arm){
  const a=data.traces[id+'_seven'],b=data.traces[id+'_'+arm];
  $('trace').replaceChildren();
  const limit=Math.max(a.at(-1)[0],b.at(-1)[0],20),ceil=Math.max(10,5*Math.ceil(Math.max(...a.concat(b).map(r=>r[1]))/5));
  const x=n=>39+465*n/limit,y=n=>146-125*n/ceil;
  for(let v=0;v<=ceil;v+=5){
    svg('line',{x1:x(0),x2:x(limit),y1:y(v),y2:y(v),stroke:'#2e4447'});
    svg('text',{x:28,y:y(v)+4,'font-size':13,fill:'#afc2c6','text-anchor':'end'},v);
  }
  for(let t=0;t<=limit;t+=100)
    svg('text',{x:x(t),y:169,'font-size':13,fill:'#afc2c6','text-anchor':'middle'},(t/20)+'s');
  for(const [series,color] of [[b,colors.gold],[a,colors.mint]]){
    const points=series.map(s=>fmt(x(s[0]),2)+','+fmt(y(s[1]),2)).join(' ');
    svg('polyline',{points,fill:'none',stroke:color,'stroke-width':2.6,'stroke-linejoin':'round'});
    svg('circle',{cx:x(series.at(-1)[0]),cy:y(series.at(-1)[1]),r:3.6,fill:color});
  }

  inspectPair=[a,b];inspectLimit=limit;
  $('inspectTime').max=String(limit);
  $('inspectTime').value=String(Math.max(0,Math.min(a.at(-1)[0],b.at(-1)[0])-8));
  svg('line',{id:'cursor',y1:12,y2:146,stroke:'#bbd4d9','stroke-width':1.2,'stroke-dasharray':'4 4'});
  inspectSpeed();
}
function inspectSpeed(){
  const tick=Number($('inspectTime').value);
  const pos=39+465*tick/inspectLimit;
  $('cursor').setAttribute('x1',pos);$('cursor').setAttribute('x2',pos);
  put('inspectValue',fmt(tick/20)+' s');
  $('timeDetails').replaceChildren();
  inspectPair.forEach((series,j)=>{
    const s=series[Math.round(tick/4)];
    const item=node('p',$('timeDetails'));
    node('b',item,j===0?'Seven cameras':data.arms[$('compare').value]);
    if(!s){node('span',item,'Run ended');return;}
    const lead=s[4]==null?'No in-lane lead':'In-lane lead '+fmt(s[4])+' m';
    node('span',item,fmt(s[1])+' m/s  ·  '+fmt(s[2],2)+' m/s² requested  ·  '+lead);
  });
}
function showCase(index) {
  activeCase=index;
  const arm=$('compare').value,one=primary[index],two=data.rows[arm][index];
  $('case').value=String(index);
  put('family',data.families[one.family]);
  put('caseMeta',one.weather.toUpperCase()+'   /   Seed '+one.seed+'   /   '+fmt(one.steps/20,2)+' s with seven cameras');
  $('outcomes').replaceChildren();
  for (const r of [one,two]) {
    const v=node('div',$('outcomes'));
    node('span',v,data.arms[r.arm]);node('b',v,outcome(r)+' · '+pct(r.route_completion_pct),r.full_pass?'':'miss');
  }
  $('focusCases').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.index)===index)));
  $('matrix').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.index)===index)));
  put('compName',data.arms[arm]);speedPlot(one.scenario_id,arm);
  if($('clip').options.length){
    selectExample(one);
    if(one.collision && $('clip').value==='incident'){
      $('inspectTime').value=String(Math.round($('film').currentTime*5)*4);inspectSpeed();
    }
  }
}
function comparisonView(){
  const arm=$('compare').value,other=data.rows[arm],diff=data.pairs['seven_minus_'+arm];
  const range=diff.paired_95pp.map(delta).join(' to ');
  put('difference',delta(diff.delta_pp)+' points · 95% interval '+range+' · '+diff.more_passes+' gained, '+diff.fewer_passes+' lost');
  $('matrix').replaceChildren();
  const groups={};
  for(const [i,a] of primary.entries()){
    if(!groups[a.family]){
      const strip=node('div',$('matrix'),undefined,'strip');
      strip.style.setProperty('--n',String(primary.filter(r=>r.family===a.family).length));
      node('span',strip,data.families[a.family]);groups[a.family]=strip;
    }
    const b=other[i];
    const cls=a.full_pass?(b.full_pass?'both':'win'):(b.full_pass?'loss':'neither');
    const btn=node('button',groups[a.family],undefined,cls);
    btn.type='button';btn.dataset.index=i;
    btn.title=a.scenario_id+' · Seven cameras '+outcome(a)+' · '+data.arms[arm]+' '+outcome(b);
    btn.setAttribute('aria-label',btn.title);
    btn.onclick=()=>showCase(i);
  }
  showCase(activeCase);
}
// The incident video, its trace and its caption all come from this one trial.
const INCIDENT='test-5-014';
function selectExample(row){
  const pick=(row.collision&&row.scenario_id===INCIDENT&&data.rechecks)?'incident':String(data.media.findIndex(m=>m.family===row.family));
  if(pick!=='-1' && $('clip').value!==pick){
    $('clip').value=pick;showVideo();
  }
}
let movieVersion=0;
function showVideo() {
  const film=$('film'),version=++movieVersion;
  film.ontimeupdate=null;film.onloadedmetadata=null;film.onseeked=null;
  $('trackMoment').hidden=true;
  if($('clip').value==='incident'){
    $('trackMoment').hidden=false;
    const updateMoment=(time)=>{
      const rows=data.incident;
      const index=Math.min(rows.length-1,Math.max(0,Math.floor(time*5+.00001)));
      const r=rows[index];
      if(primary[activeCase].scenario_id===INCIDENT){
        $('inspectTime').value=String(index*4);inspectSpeed();
      }
      const person=r.tracks.find(t=>t.confirmed&&t.tag==='person');
      const text=person?'Pedestrian '+fmt(Math.abs(person.along))+' m '+(person.along>=0?'ahead':'behind')+' · '+fmt(Math.abs(person.left))+' m to the '+(person.left>0?'left':'right')+' · '+person.status:'No confirmed pedestrian track';
      put('trackMoment',fmt(r.t)+' s  ·  '+text);
    };
    film.onloadedmetadata=()=>{film.currentTime=4.25;};
    film.src='../sim/diagnostics/pedestrian-replay.mp4';
    if(film.requestVideoFrameCallback){
      const drawMoment=(_,meta)=>{
        if(version!==movieVersion)return;
        updateMoment(meta.mediaTime);film.requestVideoFrameCallback(drawMoment);
      };
      film.requestVideoFrameCallback(drawMoment);
    }else{
      film.ontimeupdate=film.onseeked=()=>updateMoment(film.currentTime);
    }
    put('filmText','Instrumented rerun of '+INCIDENT+'. The first confirmed pedestrian track appeared at 4.2 s. The model never requested braking beyond 1 m/s² before contact at 6.6 s. The graph shows the original trial.');
    updateMoment(4.2);return;
  }
  const record=data.media[Number($('clip').value)];
  if(!record)return;
  $('film').src='../../media/holdout/'+record.file;
  put('filmText',record.sid+' · '+(record.passed?'Passed':'Failed')+' · First registered case in this family. One frame per detector exposure.');
}
function initSimulation(){
  $('draft').hidden=!data.draft;
  const d=data.overall.seven,ms=d.perception_median_of_medians_ms;
  put('simLead','These scores are from simulator 1.0.0. In it most lights turned green and cross traffic was gone before the car arrived, so they do not show that the planner obeys lights or gives way. The report for 2.0.0 is listed under the evidence. '+data.counts[1]+' closed-loop runs used '+data.counts[0]+' different scenarios. Select a comparison and a square to inspect both outcomes and speed curves.');
  facts('simNumbers',[
    ['Seven-camera passes',d.full_pass+' / '+d.n,'Completed without a scored failure'],
    ['Collision cases',String(d.collision),d.timeout+' timeouts · '+d.off_road+' route departures'],
    ['Mean progress',pct(d.mean_completion_pct),d.red_light_run+' red crossings · '+d.stop_sign_miss+' missed stops']
  ]);
  for(const [key,title] of Object.entries(data.arms)){
    const v=data.overall[key];if(!v)continue;
    if(key!=='seven')option('compare',key,title);
    const row=node('tr',$('totals'),undefined,key==='seven'?'active':'');
    for(const text of [title,v.full_pass+'/'+v.n,pct(v.mean_completion_pct),...Object.keys(reasons).map(k=>v[k])])node('td',row,text);
  }
  for(const [i,r] of primary.entries())option('case',i,r.scenario_id);
  if(!data.draft){
    node('span',$('focusCases'),'Inspect a miss');
    for(const [key,name] of [['collision','Pedestrian crossing'],['stop_sign_miss','Stop duration'],['timeout','Turn timeout']]){
      const i=primary.findIndex((r,n)=>r[key]&&data.rows.sim[n].full_pass);
      if(i<0)continue;
      const button=node('button',$('focusCases'),name);
      button.dataset.index=String(i);button.onclick=()=>showCase(i);
    }
    $('failureNote').hidden=false;
    put('failureNote','All three camera layouts recorded a collision on the same crossing. In the one stop that separated seven cameras from three, no camera layout detected an object. The seven-camera run held below the threshold for 0.4 s, two ticks short of the required half second. The seven-camera version passed all three diagnostic repeats.');
  }
  $('inspectTime').oninput=inspectSpeed;
  $('trace').onclick=e=>{
    const rect=$('trace').getBoundingClientRect();
    const pos=((e.clientX-rect.left)*520/rect.width-39)/465;
    $('inspectTime').value=String(4*Math.round(Math.min(1,Math.max(0,pos))*inspectLimit/4));inspectSpeed();
  };
  activeCase=primary.findIndex(r=>r.collision);
  if(activeCase<0)activeCase=Math.max(0,primary.findIndex((r,i)=>r.full_pass!==data.rows.sim[i].full_pass));
  $('case').onchange=e=>showCase(Number(e.target.value));
  $('compare').onchange=comparisonView;
  comparisonView();
  put('simTiming','The network ran at 20 simulated ticks per second with camera detections at 5 Hz. Median episode timings were '+fmt(d.policy_median_of_medians_ms)+' ms for the policy and '+fmt(ms)+' ms for a camera update. Time spent rendering and waiting for inference does not advance the simulator clock.');
  if(data.conditions){
    $('conditionStudy').hidden=false;
    for(const fam of ['urban_route_turns','pedestrian_crossing']){
      for(const light of ['0.52','1.00']){
        const row=node('tr',$('sensitivity'));
        node('td',row,data.families[fam]);node('td',row,light+'×');
        for(const w of ['clear','haze','rain'])node('td',row,data.conditions[fam].conditions[light+' '+w].full_pass+'/12');
      }
    }
    const x=data.conditions.urban_route_turns.effects.dim_minus_normal;
    put('brightness','On turns, the dim setting changed the pass rate by '+delta(x.delta_pp)+' percentage points on average. The paired 95% interval was '+x.paired_95pp.map(delta).join(' to ')+' points.');
    node('a',$('followLinks'),'Lighting comparison ↗').href='../sim/conditions/report.md';
  }
  if(data.rechecks){
    node('a',$('followLinks'),'Failure analysis ↗').href='../sim/diagnostics/report.md';
    node('a',$('followLinks'),'Instrumented pedestrian replay ↗').href='../sim/diagnostics/pedestrian-replay.mp4';
  }
  const earlier=data.legacy;
  put('oldCases','On the original highway checks, '+earlier.seven.map((r,i)=>r.scenario_id+' scored “'+outcome(r)+'” with seven views and “'+outcome(earlier.sim[i])+'” with simulator tracks').join('. ')+'. These are previously inspected development cases. The same checkpoint had timed out at 98.7% on H01 in the earlier seven-camera screen.');
  if(data.media.length){
    for (const [i,m] of data.media.entries())option('clip',i,data.families[m.family]);
    if(data.rechecks)option('clip','incident','Crossing · diagnostic rerun');
    $('clip').onchange=showVideo;showVideo();selectExample(primary[activeCase]);
  }else{
    $('clipPanel').hidden=true;
    document.querySelector('.scenario').style.gridTemplateColumns='1fr';
  }
}
function initReports(){
  const v=data.vehicle;
  for(const [name,value] of [
    ['Valid CAN updates',int(v.updates.valid)+' / '+int(v.updates.updates)],
    ['Configured mode','noOutput'],
    ['Runtime mode','elm327 · '+int(v.recorded_interface_modes.elm327)+' samples'],
    ['Controls allowed',int(v.controls_allowed_samples)+' samples'],
    ['Emergency braking',int(v.updates.aeb)+' active samples'],
    ['Replay transmissions',int(v.transmitted_frames)+' frames']
  ]){
    const row=node('div',$('vehicle'));node('dt',row,name);node('dd',row,value);
  }
  const check=data.snapshot.causality;
  put('causal','All '+check.unchanged_decisions+' shadow decisions stayed unchanged when every future path was replaced. The backup includes '+data.snapshot.files+' files and '+Object.keys(data.snapshot.checkpoints).length+' original checkpoints. The 125 original inputs passed their integrity checks.');
  const groups=data.forecasts;
  for(const [name,r] of Object.entries(groups.all)){
    const row=node('tr',$('paths'));
    for(const text of [name,...['C','E','S','all'].map(key=>fmt(groups[key][name].ade_m,2)),fmt(r.endpoint_m,2)])node('td',row,text);
  }
  const residual=data.residual;
  put('support',residual.C.above+' of the 32 road clips began above the fastest training example. An exploratory correction kept Scarab unchanged outside the training range. Pooled error changed from '+fmt(residual.all.reference.ade_m,2)+' to '+fmt(residual.all.adjusted.ade_m,2)+' m. Error on C rose to '+fmt(residual.C.adjusted.ade_m,2)+' m.');
  if (data.additional) {
    $('newRoads').hidden=false;
    for(const [name,r] of Object.entries(data.additional.metrics)){
      const row=node('tr',$('additional'));
      for (const text of [name,fmt(r.mean,3),fmt(r.endpoint,3),fmt(r.change_vs_scarab,3),r.delta_95m.map(x=>fmt(x,3)).join(' to ')])node('td',row,text);
    }
    put('fresh','The locked models produced forecasts on '+data.additional.seal.n+' of '+data.additional.total+' eligible additional recordings. The prediction file was sealed before scoring. Intervals resample whole recordings. This group comes from previously unused recordings left after earlier selections.');
  }
  const refs=[
    ['Driving benchmark, simulator 2.0.0','sim/benchmark-2.0.0/report.md'],['Held-out simulation (1.0.0)','sim/holdout/report.md'],['Per-episode table','sim/holdout/episodes.csv'],['Test design','sim/holdout/design.json'],
    ['Earlier 25 scenarios','sim/legacy/report.md'],['Checkpoint selection','sim/selection.md'],['Training history','sim/training.json'],
    ['Depth evaluation','surround/depth/report.md'],['Side and rear views','surround/depth/sectors.md'],['Tracking results','surround/depth/test_continuous.json'],
    ['Causal validation','shadow/causal-verification.json'],['Offline forecasts','e2e-offline-report.md'],['Shadow review','shadow/shadow-report.md'],
    ['Hardware evidence','forester/hardware.md'],['Passive data','forester/passive-corpus.json'],['Cruise observations','forester/longitudinal-study.md'],
    ['Forecast comparison','provenance/forecast-audit.md'],['Speed coverage','provenance/residual.md'],['Fit details','provenance/residual.json'],
    ['Original receipts','provenance/receipts.json'],['Checkpoint hashes','provenance/snapshot.json'],['Highway comparison','provenance/highway-ablation.json']
  ];
  if(!data.draft)refs.push(['Software checks','provenance/checks.json'],['Rendering checks','provenance/render-profile.json'],['Past-only camera observations','shadow/past-ring.json']);
  if(data.additional)refs.push(['New road recordings','provenance/additional-forecasts.md'],['Per-recording errors','provenance/additional-forecasts.json'],['Model inputs','provenance/motion.json']);
  for(const [label,path] of refs){
    if((data.draft && path.startsWith('sim/')) || (data.primaryOnly && path.startsWith('sim/legacy/')))continue;
    const a=node('a',$('files'),label);a.href='../'+path;node('span',a,path.split('.').at(-1).toUpperCase()+' ↗');
  }
}
try{initReplay();initDepth();initSimulation();initReports();}
catch(err){reportError('The report could not be loaded. Check that the local study and replay files are present.');throw err;}
