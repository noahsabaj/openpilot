'use strict';
const v=el('rigVideo'),pan=el('pan'),strip=el('strip'),bird=el('above');
const ids=['REAR_LEFT','LEFT','FRONT_LEFT','FRONT','FRONT_RIGHT','RIGHT','REAR_RIGHT'];
const nameOf=id=>id.toLowerCase().replaceAll('_',' ').replace(/^./,a=>a.toUpperCase());
const thumbs={},coverage=RIG.coverage;
const sceneBuffer=document.createElement('canvas');
sceneBuffer.width=3072;sceneBuffer.height=1168;
const frameSpace=sceneBuffer.getContext('2d',{alpha:false});
const yawName=['Front','Front right','Right','Rear right','Rear','Rear left','Left','Front left'];
let heading=325,nativeView='',dropped='',ready=false,idx=-1,initial=true,speedIndex=1;
const defaultIndex=117,rates=[.5,1,1.5,.25];
const circle=deg=>((deg%360)+360)%360;
const delta=(a,b)=>circle(a-b+180)-180;
const pointerX=(canvas,e)=>clamp((e.clientX-canvas.getBoundingClientRect().left)/canvas.clientWidth,0,1);
const last=RIG.frames.length-1,rate=RIG.fps;
const detection=RIG.observations;
const objects=(id)=>detection&&el('showObjects').checked?detection.frames[idx]?.[id]??[]:[];
const projCache=new Map();
const meterColor=label=>['car','bus','truck'].includes(label)?'#65f6d6':label==='person'?'#ffcc80':'#c5abff';
function drawBox(g,x1,y1,x2,y2,txt,colour,mini=false){
 if(![x1,y1,x2,y2].every(Number.isFinite)||x2<0||y2<0||x1>g.canvas.width||y1>g.canvas.height)return;
 const w=g.canvas.width,h=g.canvas.height;
 x1=clamp(x1,1,w-1);x2=clamp(x2,1,w-1);y1=clamp(y1,1,h-1);y2=clamp(y2,1,h-1);
 if(x2-x1<2||y2-y1<3)return;
 g.lineWidth=mini?2:3.25;g.strokeStyle=colour;
 g.strokeRect(x1,y1,x2-x1,y2-y1);
 if(!mini && x2-x1>28 && y2-y1>30){
  g.font='600 18px system-ui';
  const tw=g.measureText(txt).width+14,tx=Math.max(0,Math.min(x1,w-tw-2)),ty=y1>26?y1-26:y1;
  g.fillStyle=colour;g.fillRect(tx,ty,tw,26);
  g.fillStyle='#061816';g.textAlign='left';g.fillText(txt,tx+7,ty+19);
 }
}
function raw(g,id,mini=false){
 const [sx,sy,sw,sh]=RIG.slots[id],W=g.canvas.width,H=g.canvas.height;
 const k=Math.min(W/sw,H/sh);
 const width=sw*k,height=sh*k,dx=(W-width)/2,dy=(H-height)/2;
 g.fillStyle='#060c10';g.fillRect(0,0,W,H);
 if(id===dropped){
  g.fillStyle='#ffca84';g.textAlign='center';g.font='22px system-ui';g.fillText('Excluded',W/2,H/2);return;
 }
 g.drawImage(sceneBuffer,sx,sy,sw,sh,dx,dy,width,height);
 for(const det of objects(id)){
   const [x,y,r,b]=det.rect;
   drawBox(g,dx+x*width,dy+y*height,dx+r*width,dy+b*height,det.caption,meterColor(det.label),mini);
 }
}
function across(g,source,heading){
 const W=g.canvas.width,H=g.canvas.height,f=W*.565,ppr=3072/(2*Math.PI);
 const bet=3072*(heading/360+.5);
 const key=W+'-'+H;
 if(!projCache.has(key)){
   const bands=[];
   const stride=2;
   for(let i=0;i<W;i+=stride){
     const x=(i-W*.5)/f,L=ppr*Math.atan(x),R=ppr*Math.atan(x+stride/f);
     const height=H*ppr/(f*Math.sqrt(1+x*x));
     bands.push([i,L,R-L,160-height*.5,height]);
   }
   projCache.set(key,bands);
 }
 for(const [dx,off,sw,top,sh]of projCache.get(key)){
   const left=(bet+off+3072)%3072;
   if(left+sw<=3072)g.drawImage(source,left,top,sw,sh,dx,0,2,H);
   else{
     const w=3072-left,d=2*w/sw;
     g.drawImage(source,left,top,w,sh,dx,0,d,H);
     g.drawImage(source,0,top,sw-w,sh,dx+d,0,2-d,H);
   }
 }
}
function lost(w){
 if(!dropped)return[];
 return coverage.cameras[dropped].unique.map(([a,b])=>[a*w/coverage.horizon_width,b*w/coverage.horizon_width]);
}
function drawStreet(){
 const g=pan.getContext('2d'),W=pan.width,H=pan.height;
 if(nativeView){raw(g,nativeView);return;}
 const f=W*.565;
 across(g,sceneBuffer,heading);
 const proposals=[];
 for(const key of ids){
   if(key===dropped)continue;
   for(const det of objects(key)){
    const points=det.rays.map(([deg,z])=>{
      const r=delta(deg,heading)*Math.PI/180;
      if(Math.abs(r)>1.43)return null;
      return [W/2+Math.tan(r)*f,H/2-f*z/Math.cos(r)];
    }).filter(Boolean);
    if(points.length!==det.rays.length)continue;
    const xs=points.map(a=>a[0]),ys=points.map(a=>a[1]);
    const x=Math.min(...xs),y=Math.min(...ys),r=Math.max(...xs),b=Math.max(...ys);
    if(r<0||x>W||y>H||b<0)continue;
    proposals.push({key,x,y,r,b,det,quality:det.confidence??0});
   }
 }
 // Only suppress highly overlapping cross-camera overlays. Raw detections and scoring are untouched.
 const rendered=[];
 for(const p of proposals.sort((a,b)=>b.quality-a.quality)){
   if(rendered.some(q=>{
    if(p.key===q.key || p.det.label!==q.det.label)return false;
    const overlap=Math.max(0,Math.min(p.r,q.r)-Math.max(p.x,q.x))*Math.max(0,Math.min(p.b,q.b)-Math.max(p.y,q.y));
    return overlap>.60*Math.min((p.r-p.x)*(p.b-p.y),(q.r-q.x)*(q.b-q.y));
   }))continue;
   const showName=(p.r-p.x)>60 && !rendered.some(q=>Math.abs(q.x-p.x)<125 && Math.abs(q.y-p.y)<34);
   drawBox(g,p.x,p.y,p.r,p.b,p.det.caption,meterColor(p.det.label),!showName);
   rendered.push(p);
 }
 for(const [a,b]of lost(360)){
   const center=delta((a+b)/2-180,heading),half=(b-a)/2;
   const lo=center-half,hi=center+half;
   if(lo>42||hi< -42)continue;
   const x=clamp(W/2+Math.tan(clamp(lo,-45,45)*Math.PI/180)*f,0,W);
   const end=clamp(W/2+Math.tan(clamp(hi,-45,45)*Math.PI/180)*f,0,W);
   g.fillStyle='#251e1b';g.fillRect(x,0,end-x,H);
   g.save();g.beginPath();g.rect(x,0,end-x,H);g.clip();g.strokeStyle='#423329';g.lineWidth=2;
   for(let p=x-H;p<end;p+=22){g.beginPath();g.moveTo(p,0);g.lineTo(p+H,H);g.stroke();}
   g.restore();
   if(end-x>160){
    g.textAlign='center';g.fillStyle='#ffcc8a';g.font='600 23px system-ui';g.fillText('No coverage',(x+end)/2,H/2);
   }
 }
}
function drawBird(){
 const c=bird.getContext('2d'),size=bird.width,r=size/2;
 c.drawImage(sceneBuffer,0,320,800,800,0,0,size,size);
 c.save();c.translate(r,r);
 for(const m of [5,10]){
   c.beginPath();c.arc(0,0,size*m/24,0,Math.PI*2);c.strokeStyle='#def8f980';c.lineWidth=1.5;c.setLineDash([6,5]);c.stroke();
 }
 c.setLineDash([]);
 c.beginPath();c.arc(0,0,53,0,Math.PI*2);c.fillStyle='#080f14';c.fill();
 c.beginPath();const dir=(heading-90)*Math.PI/180;c.arc(0,0,46,dir-.72,dir+.72);c.strokeStyle='#71f8d9';c.lineWidth=6;c.stroke();
 c.beginPath();c.moveTo(0,-24);c.lineTo(16,21);c.lineTo(0,11);c.lineTo(-16,21);c.closePath();c.fillStyle='#78f6de';c.fill();
 c.restore();
 const bev=RIG.bevOverlay?.frames?.[idx];
 if(bev && el('showBev')?.checked){
  const ppm=size/24,toX=y=>r-y*ppm,toY=x=>r-x*ppm;
  c.save();
  // Blind-spot zones (x in [-8, 2.5], |y| in [1.6, 5.5]) and rear corridor (|y| <= 2.2, x < -1).
  c.setLineDash([5,4]);c.lineWidth=1.5;c.strokeStyle='#ffcc8070';
  for(const sign of [1,-1]){
   const x1=toX(sign*5.5),x2=toX(sign*1.6),y1=toY(2.5),y2=toY(-8.0);
   c.strokeRect(Math.min(x1,x2),y1,Math.abs(x2-x1),y2-y1);
  }
  c.strokeStyle='#ff8a7a70';
  c.strokeRect(toX(2.2),toY(-1.0),4.4*ppm,toY(-12.0)-toY(-1.0));
  c.setLineDash([]);
  for(const tr of bev.tracks){
   const px=toX(tr.y),py=toY(tr.x);
   if(tr.alerts.length){
    c.beginPath();c.arc(px,py,15,0,Math.PI*2);c.strokeStyle='#ff8a7a';c.lineWidth=3;c.stroke();
   }else if(tr.nf){
    c.beginPath();c.arc(px,py,12,0,Math.PI*2);c.setLineDash([3,3]);c.strokeStyle='#ffe29a';c.lineWidth=2;c.stroke();c.setLineDash([]);
   }
   c.beginPath();c.arc(px,py,tr.tag==='vehicle'?8:6,0,Math.PI*2);
   c.fillStyle=tr.tag==='vehicle'?'#65f6d6':'#ffcc80';c.fill();
   c.strokeStyle='#061816';c.lineWidth=2;c.stroke();
   c.font='600 13px system-ui';c.textAlign='left';c.fillStyle='#eafaf8';
   c.fillText('T'+tr.id+(tr.nf?'*':''),px+11,py+4);
  }
  const labels={front_conflict:'Front corridor',blind_spot_left:'Blind spot L',blind_spot_right:'Blind spot R',rear_approach:'Rear approach'};
  const active=[...new Set(bev.alerts.map(a=>labels[a.kind]||a.kind))];
  const summary='BEV · '+bev.tracks.length+' tracks · '+(active.length?active.join(' · '):'Clear');
  c.fillStyle='#06141ae0';c.fillRect(10,size-38,size-20,28);
  c.font='600 15px system-ui';c.textAlign='left';c.fillStyle=active.length?'#ffb4a6':'#96eedb';
  c.fillText(summary,20,size-19);
  c.restore();
 }
}
function drawStrip(){
 const W=strip.width,H=strip.height,g=strip.getContext('2d');
 g.drawImage(sceneBuffer,0,0,3072,320,0,0,W,H);
 const cx=circle(heading+180)*W/360,half=W*(nativeView?RIG.horizon_deg_by_role[nativeView]:82.99)/720;
 g.fillStyle='#02090f70';g.fillRect(0,0,W,H);
 for(const origin of [cx,cx-W,cx+W]){
   const l=clamp(origin-half,0,W),r=clamp(origin+half,0,W);
   if(r<=l)continue;
   g.drawImage(sceneBuffer,l*3072/W,0,(r-l)*3072/W,320,l,0,r-l,H);
   g.lineWidth=5;g.strokeStyle='#74f8dc';g.strokeRect(origin-half,3,half*2,H-6);
 }
 for(const [a,b]of lost(W)){g.fillStyle='#3b291e';g.fillRect(a,0,b-a,H);g.strokeStyle='#ffbf77';g.lineWidth=4;g.strokeRect(a,2,b-a,H-4);}
 g.fillStyle='#74f8dc';g.beginPath();g.moveTo(cx-18,4);g.lineTo(cx+18,4);g.lineTo(cx,27);g.closePath();g.fill();
}
function renderRig(updateThumbs=true){
 if(!ready||idx<0||el('surround').hidden)return;
 const current=RIG.frames[idx];
 put('bearing',(nativeView?nameOf(nativeView)+' camera':yawName[Math.round(heading/45)%8])+'  ·  '+String(Math.round(heading)%360).padStart(3,'0')+'°');
 put('rigTime',fmt(idx/rate)+' / '+fmt((last+1)/rate)+' s');
 put('span',fmt(current.span_ms,1)+' ms');
 put('speed',rates[speedIndex]+'×');
 el('stitch').hidden=!nativeView;
 el('rigScrub').value=idx;
 for(const b of el('headings').children)pressed(b,!nativeView&&Math.abs(delta(+b.dataset.yaw,heading))<2);
 drawStreet();drawStrip();drawBird();
 for(const id of ids){
   const tile=thumbs[id];pressed(tile,nativeView===id);tile.disabled=id===dropped;
   if(updateThumbs)raw(tile.querySelector('canvas').getContext('2d'),id,true);
 }
}
function captureFrame(){
 if(!ready || v.readyState<2 || v.seeking)return;
 const n=clamp(Math.floor((v.currentTime+.0001)*rate),0,last);
 if(idx===n)return;
 idx=n;frameSpace.drawImage(v,0,0);renderRig();
}
function turn(deg){
 heading=circle(deg);nativeView='';renderRig(false);
}
function jump(n){
 v.pause();idx=-1;
 const fresh=clamp(+n,0,last);
 if(v.readyState>0)v.currentTime=(fresh+.07)/rate;
}
function startRig(){
 if(initial){
   initial=false;
   if(v.readyState>0)jump(defaultIndex);
   else {v.addEventListener('loadedmetadata',()=>jump(defaultIndex),{once:true});v.load();}
 }else if(idx<0)captureFrame();else renderRig();
 if(v.error)fail('Camera replay unavailable. Use the local launcher or play the guided video.');
}
function loopRig(){
 if(!v.paused){
   captureFrame();
   requestAnimationFrame(loopRig);
 }
}
v.oncanplay=()=>{ready=true;captureFrame();};
v.onseeked=()=>{ready=true;captureFrame();};
v.onerror=()=>{if(!el('surround').hidden)fail('Camera replay unavailable. Use the local launcher or play the guided video.');};
v.onplay=()=>{put('rigPlay','Ⅱ');el('rigPlay').setAttribute('aria-label','Pause camera replay');requestAnimationFrame(loopRig);};
v.onpause=()=>{put('rigPlay','▶');el('rigPlay').setAttribute('aria-label','Play camera replay');};
v.onended=captureFrame;
el('rigPlay').onclick=()=>{
 if(!v.paused){v.pause();return;}
 if(idx===last)v.currentTime=0;
 v.play().catch(()=>fail('Camera playback is blocked. Use the included launcher.'));
};
el('rigScrub').oninput=e=>jump(e.target.value);
el('speed').onclick=()=>{speedIndex=(speedIndex+1)%rates.length;v.playbackRate=rates[speedIndex];put('speed',rates[speedIndex]+'×');};
el('stitch').onclick=()=>turn(heading);
el('headings').onclick=e=>{if(e.target.hasAttribute('data-yaw'))turn(+e.target.dataset.yaw);};
for(const id of ids){
 const btn=make('button','',el('thumbs'));btn.className='thumb';btn.id='thumb-'+id;
 const canvas=make('canvas','',btn);canvas.width=378;canvas.height=234;
 make('span',nameOf(id),btn);
 thumbs[id]=btn;
 btn.onclick=()=>{nativeView=id;heading=coverage.cameras[id].bearing_deg;renderRig(false);};
 el('drop').add(new Option('Without '+nameOf(id).toLowerCase(),id));
}
function handleDrop(){
 dropped=el('drop').value;
 const config=coverage.cameras[dropped],g=dropped?config.remaining_ground_fraction:coverage.ground_fraction;
 const h=dropped?config.remaining_deg:coverage.visible_deg;
 put('coverage',fmt(h,1)+'°');put('gap',fmt(360-h,1)+'°');put('ground',fmt(100*g,1)+'%');
 el('gap').classList.toggle('warn',!!dropped);
 put('coverageNote',dropped?'Striping marks the lost horizon sector. The composite still uses all cameras where views overlap. Ground coverage is recalculated, while the overhead image shows the original rig.':'All seven cameras contribute. The dark patch around the car marks unseen ground. Vertical objects can stretch or double in the projection.');
 if(dropped){nativeView='';heading=config.bearing_deg;}
 renderRig();
}
el('drop').onchange=handleDrop;handleDrop();
let drag=null;
pan.onpointerdown=e=>{if(nativeView || e.button!==0)return;drag=[pointerX(pan,e),heading];pan.setPointerCapture(e.pointerId);};
pan.onpointermove=e=>{if(drag)turn(drag[1]+(drag[0]-pointerX(pan,e))*115);};
pan.onlostpointercapture=pan.onpointercancel=pan.onpointerup=()=>{drag=null;};
pan.onkeydown=e=>{
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();turn(heading+(e.key==='ArrowLeft'?-10:10));}
 if(e.key==='Home'){e.preventDefault();turn(0);}
 if(e.code==='Space'){e.preventDefault();el('rigPlay').click();}
};
strip.onpointerdown=e=>{strip.setPointerCapture(e.pointerId);turn(pointerX(strip,e)*360-180);};
strip.onpointermove=e=>{if(strip.hasPointerCapture(e.pointerId))turn(pointerX(strip,e)*360-180);};
el('expandBird').onclick=()=>{
 v.pause();const m=showModal('Original ground projection');
 const full=make('canvas','',m);full.id='enlarged';full.width=600;full.height=600;
 full.getContext('2d').drawImage(bird,0,0);
 make('p','24 m square. The car faces up. Rings indicate 5 m and 10 m. The dark center is unobserved.',m);
};
if(!detection){el('detectionTools').hidden=true;}
el('showObjects').onchange=()=>renderRig();
if(el('showBev'))el('showBev').onchange=()=>renderRig();
el('objectInfo').onclick=()=>{
 v.pause();const b=showModal('How much did the extra cameras add?');
 make('p','This clip uses a separate YOLOX-S detector on the camera images. A box is a detection. It can miss or misidentify objects. The panorama hides some duplicate boxes across overlapping views. Raw feeds and scores keep their original detections. Seams can still show duplicates.',b);
 const wrap=make('div','',b);wrap.className='tablewrap';
 const table=make('table','',wrap),head=table.createTHead().insertRow();
 for(const name of ['Cameras','Matched','Vehicles','Pedestrians','Distinct tracks'])make('th',name,head);
 const t=table.createTBody(),summary=detection.scores.summary;
 for(const [id,txt]of [['center','Front center'],['forward_three','Three forward'],['forward_plus_rear','Forward + rear pair'],['all_seven','All seven']]){
   const row=t.insertRow();row.insertCell().textContent=txt;
   for(const tag of ['all','vehicle','person']){
     const s=summary[tag];
     row.insertCell().textContent=s.layouts[id].matched+' / '+s.n;
   }
   row.insertCell().textContent=summary.all.layouts[id].distinct_matched_tracks+' / '+detection.scores.tracks;
 }
 make('p','Each observation is one labeled track at one instant. Matching requires compatible classes and at least 0.30 box intersection over union. The denominator is the same across camera sets. It includes projectable vehicles, trucks and people within 3–35 m, including parked vehicles. It omits riders and bicycles. A projected object may be obscured.',b);
 make('p','One short scene, with many repeated views of the same actors. These numbers cannot establish real-world precision, safety, or autonomous driving capability. The camera-loss control does not alter these recorded results.',b);
 const link=make('a','Download the bridge clip report',b);link.href='results/surround/matches.json';link.download='matches.json';
 if(RIG.ringStudy){
  const rs=RIG.ringStudy;
  make('h3','20-recording disjoint validation study',b);
  make('p',rs.records+' separate AV2 validation recordings ('+rs.sweeps+' sweeps, '+rs.tracks+' tracks, '+rs.summary.all.n+' observations, max sweep offset '+fmt(rs.max_sweep_offset_ms,1)+' ms).',b);
  const rwrap=make('div','',b);rwrap.className='tablewrap';
  const rtable=make('table','',rwrap),rhead=rtable.createTHead().insertRow();
  for(const name of ['Cameras','Matched','Vehicles','Pedestrians','Distinct tracks'])make('th',name,rhead);
  const rt=rtable.createTBody();
  for(const [id,txt]of [['center','Front center'],['forward_three','Three forward'],['forward_plus_rear','Forward + rear pair'],['all_seven','All seven']]){
   const row=rt.insertRow();row.insertCell().textContent=txt;
   for(const tag of ['all','vehicle','person']){
    const s=rs.summary[tag];
    row.insertCell().textContent=s.layouts[id].matched+' / '+s.n;
   }
   row.insertCell().textContent=rs.summary.all.layouts[id].distinct_matched_tracks+' / '+rs.tracks;
  }
  const inc=rs.increments;
  const line=(label,x)=>label+': +'+fmt(x.gain_pp,1)+' pp (95% CI '+fmt(x.recording_bootstrap_95_pp[0],1)+' to '+fmt(x.recording_bootstrap_95_pp[1],1)+' pp, '+x.gains_in+'/'+rs.records+' logs)';
  make('p',line('Rear pair vs forward three',inc.rear_pair)+' · '+line('Side pair vs forward+rear',inc.side_pair)+' · '+line('Rear+sides vs forward three',inc.sides_and_rear)+'.',b);
  const rlink=make('a','Download the 20-recording summary',b);rlink.href='results/surround/ring-summary.json';rlink.download='ring-summary.json';
 }
 if(RIG.bevRing){
  const br=RIG.bevRing;
  make('h3','20-recording BEV fusion study (360° 3–35 m ring)',b);
  make('p','Single-sweep flat-ground bottom-center projection across '+br.records+' disjoint AV2 recordings (includes occluded actors; no velocity tracking across 2 s spacing).',b);
  const bwrap=make('div','',b);bwrap.className='tablewrap';
  const btable=make('table','',bwrap),bhead=btable.createTHead().insertRow();
  for(const name of ['Cameras','Raw hits','Fused','Collapsed','Recall','Med. error'])make('th',name,bhead);
  const bt=btable.createTBody();
  for(const [id,txt]of [['center','Front center'],['forward_three','Three forward'],['forward_plus_rear','Forward + rear pair'],['all_seven','All seven']]){
   const row=bt.insertRow(),x=br.layouts[id];
   row.insertCell().textContent=txt;
   row.insertCell().textContent=x.raw_ground_hits;
   row.insertCell().textContent=x.fused_objects;
   row.insertCell().textContent=x.dedup_removed+' ('+fmt(100*x.dedup_rate,1)+'%)';
   row.insertCell().textContent=fmt(100*x.recall,1)+'% ('+x.matched_observations+'/'+x.gt_observations+')';
   row.insertCell().textContent=x.median_loc_error_m===null?'—':fmt(x.median_loc_error_m,2)+' m';
  }
  const binc=br.increments;
  const bline=(lbl,v)=>lbl+': +'+fmt(v.gain_pp,1)+' pp ('+v.gains_in+'/'+br.records+' logs)';
  make('p',bline('Rear pair vs forward three',binc.rear_pair)+' · '+bline('Side pair vs forward+rear',binc.side_pair)+' · '+bline('Rear+sides vs forward three',binc.sides_and_rear)+'.',b);
  const blink=make('a','Download BEV ring report',b);blink.href='results/surround/bev-ring-report.json';blink.download='bev-ring-report.json';
  make('span',' · ',b);
  const slink=make('a','Bridge-clip tracker report',b);slink.href='results/surround/bev-report.json';slink.download='bev-report.json';
 }
 if(RIG.conflictBev){
  const cb=RIG.conflictBev;
  make('h3','12-case E/conflict 7-camera BEV sidecar (−2.0 s to 0.0 s at 10 Hz)',b);
  make('p','Tracks conflicting actors and surrounding traffic across all '+cb.cases_count+' E/conflict AV2 scenes before decision time. Advisory only; no vehicle control.',b);
  const cwrap=make('div','',b);cwrap.className='tablewrap';
  const ctable=make('table','',cwrap),chead=ctable.createTHead().insertRow();
  for(const name of ['Cameras','Ring recall','Med. error','Conflict sweeps','Cases hit','Sidecar alerts (non-fwd)'])make('th',name,chead);
  const ct=ctable.createTBody();
  for(const [id,txt]of [['center','Front center'],['forward_three','Three forward'],['forward_plus_rear','Forward + rear pair'],['all_seven','All seven']]){
   const row=ct.insertRow(),x=cb.pooled[id];
   row.insertCell().textContent=txt;
   row.insertCell().textContent=fmt(100*x.recall,1)+'% ('+x.matched_observations+'/'+x.gt_observations+')';
   row.insertCell().textContent=x.median_loc_error_m===null?'—':fmt(x.median_loc_error_m,2)+' m';
   row.insertCell().textContent=x.conflict_sweeps_matched+' / '+x.conflict_sweeps_present;
   row.insertCell().textContent=x.conflict_cases_detected+' / '+cb.cases_count;
   row.insertCell().textContent=x.window_alerts_total+' ('+x.window_non_forward_alerts+')';
  }
  const clink=make('a','Download E/conflict BEV report (JSON)',b);clink.href='results/surround/conflict-bev-report.json';clink.download='conflict-bev-report.json';
  make('span',' · ',b);
  const cmlink=make('a','Markdown writeup',b);cmlink.href='results/surround/conflict-bev-report.md';
 }
 if(RIG.bevGovernor){
  const bg=RIG.bevGovernor;
  make('h3','Zero-VLM 360° BEV Corridor-TTC yield governor (12 E/conflict + 8 E/control)',b);
  make('p','Purely kinematic yield governor driven solely by confirmed bev.py tracks over [−2.0 s, 0.0 s]. Zero VLM, zero learned weights, advisory/offline only.',b);
  const gwrap=make('div','',b);gwrap.className='tablewrap';
  const gtable=make('table','',gwrap),ghead=gtable.createTHead().insertRow();
  for(const name of ['Model','E/conflict clear+prog','Conflict ADE','Conflict 5 s err','E/control clear+prog','Control ADE'])make('th',name,ghead);
  const gt=gtable.createTBody();
  for(const m of ['Scarab','Scarab + BEV Yield (center)','Scarab + BEV Yield (forward_three)','Scarab + BEV Yield (all_seven)','Springbok','Springbok + BEV Yield (center)','Springbok + BEV Yield (forward_three)','Springbok + BEV Yield (all_seven)']){
   const c=bg.groups.conflict?.[m],t=bg.groups.control?.[m];
   if(!c||!t)continue;
   const row=gt.insertRow();
   row.insertCell().textContent=m;
   row.insertCell().textContent=c.clear_and_progress+' / '+c.n;
   row.insertCell().textContent=fmt(c.ade_m,2)+' m';
   row.insertCell().textContent=fmt(c.endpoint_m,2)+' m';
   row.insertCell().textContent=t.clear_and_progress+' / '+t.n;
   row.insertCell().textContent=fmt(t.ade_m,2)+' m';
  }
  const glink=make('a','Download BEV governor report (JSON)',b);glink.href='results/surround/bev-governor-report.json';glink.download='bev-governor-report.json';
  make('span',' · ',b);
  const gmlink=make('a','Markdown writeup',b);gmlink.href='results/surround/bev-governor-report.md';
 }
};
