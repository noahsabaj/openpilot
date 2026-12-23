from pathlib import Path
import json,shutil,numpy as np
from openpilot.tools.surround_lab.rig import load_rig,View
ADV=Path(__file__).absolute().parents[1]
D=ADV/'../../outputs/Drive-Lab'
def main():
 root=ADV/'view/detection'
 target=D/'results/surround';target.mkdir(parents=True,exist_ok=True)
 for name in ('alignment','criteria','boxes','matches'):
  shutil.copyfile(root/(name+'.json'),target/(name+'.json'))
 for name in ('rig','coverage'):
  shutil.copyfile(ADV/'view'/(name+'.json'),target/(name+'.json'))
 rig=load_rig(ADV/'view/rig.json')
 a=json.load(open(root/'alignment.json'))
 a['coverage']=json.load(open(ADV/'view/coverage.json'))
 metrics=json.load(open(root/'matches.json'))
 metrics.pop('items')
 f=json.load(open(root/'boxes.json'))
 vis=[]
 for frame in f['frames']:
  out={}
  for name,pkt in frame.items():
   cam=rig[View[name]]
   assert cam.lens=='pinhole'
   records=[]
   for det in pkt['detections']:
    x,y,u,v=det['box'];pts=np.array([[x,y,1],[u,y,1],[x,v,1],[u,v,1]])
    rays=(cam.vehicle_from_camera@np.linalg.inv(cam.K)@pts.T)
    xyz=np.vstack((np.rad2deg(np.arctan2(-rays[1],rays[0])),rays[2]/np.hypot(rays[0],rays[1]))).T
    records.append({'rect':np.round(np.array(det['box'])/[cam.width,cam.height,cam.width,cam.height],6).tolist(),'rays':xyz.round(6).tolist(),
      'label':det['label'],'confidence':det['confidence'],'caption':det['label']+' '+str(round(det['confidence']*100))+'%'})
   out[name]=records
  vis.append(out)
 a['observations']={'frames':vis,'scores':metrics}
 ring_summary=ADV/'study/ring_results/summary.json'
 ring_criteria=ADV/'study/rings/criteria.json'
 if ring_summary.is_file():
  shutil.copyfile(ring_summary,target/'ring-summary.json')
  if ring_criteria.is_file():
   shutil.copyfile(ring_criteria,target/'ring-criteria.json')
  a['ringStudy']=json.loads(ring_summary.read_text())
 bev_ring=target/'bev-ring-report.json'
 if bev_ring.is_file():
  a['bevRing']=json.loads(bev_ring.read_text())
 bev_overlay=target/'bev-overlay.json'
 if bev_overlay.is_file():
  a['bevOverlay']=json.loads(bev_overlay.read_text())
 conflict_bev=target/'conflict-bev-report.json'
 if conflict_bev.is_file():
  a['conflictBev']=json.loads(conflict_bev.read_text())
 bev_gov=target/'bev-governor-report.json'
 if bev_gov.is_file():
  a['bevGovernor']=json.loads(bev_gov.read_text())
 (D/'camera.js').write_text('const RIG = '+json.dumps(a,separators=(',',':'))+';\n')
 print(len(vis),sum(len(x)for d in vis for x in d.values()),'ringStudy' if 'ringStudy' in a else 'no-ringStudy','bevRing' if 'bevRing' in a else 'no-bevRing','bevOverlay' if 'bevOverlay' in a else 'no-bevOverlay','conflictBev' if 'conflictBev' in a else 'no-conflictBev','bevGovernor' if 'bevGovernor' in a else 'no-bevGovernor')
if __name__=='__main__':main()
