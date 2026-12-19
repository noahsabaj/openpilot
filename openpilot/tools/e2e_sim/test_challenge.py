"""Road geometry, visibility, pedestrian scoring and split integrity independent of an actual display."""
from dataclasses import replace
import math
import numpy as np
import pytest

from .challenge import sample_suite, FAMILIES, pedestrian_clearance
from .route import Route, RoadTracks, lead_accel, conflict, encode_road
from .sensors import calibration, MOUNTS, stress_rgb
from .scenarios import build_eval25
from openpilot.tools.surround_lab.bev import EgoTrack
from openpilot.tools.surround_lab.rig import View


def car(x,y,v=0.,vy=0.,key=1):
  return EgoTrack(key,'vehicle',x,y,v,vy,math.hypot(x,y),0.,.9,6,0,True,(View.FRONT,))


def test_road_bend_and_adjacent_lane():
  t=np.linspace(0,math.pi/2,201)
  route=Route(np.c_[30*np.sin(t),30-30*np.cos(t)])
  xy,d=route.sample(20.)
  adjacent=xy+3.6*np.array([-d[1],d[0]])
  lead=car(*xy,*(d*3))
  other=car(*adjacent,*(d*3),key=2)
  assert lead.y>2.
  (a,b),v=route.relative([lead,other],(0.,0.),0.,12.,near=0.)
  assert a.x==pytest.approx(20.,abs=.02) and abs(a.y)<.01 and a.vx==pytest.approx(3.,abs=.01)
  assert b.y==pytest.approx(3.6,abs=.01) and 11.9<v<=12.
  assert lead_accel([a,b],v)[0]<0 and lead_accel([b],v)==(None,None)
  assert encode_road([b,a],v)[0][0,5]==1


def test_orthogonal_projection_endpoints_and_bad_input():
  route=Route([[0,0],[0,0],[10,0],[20,0]])
  assert route.project([-4.,2.]).s==-4.
  assert route.project([24.,-2.]).s==24.
  assert route.project([9.,1.5]).offset==1.5
  for points in ([[1.,1.]],[[2.,2.],[2.,2.]],[[np.nan,0.],[3.,0.]]):
    with pytest.raises(ValueError):Route(points)
  with pytest.raises(ValueError):route.project([0.,np.nan])


def test_behind_and_pedestrian_crossing():
  assert conflict(car(-1.,0.),10)==(False,False)
  walker=replace(car(16.,4.,0.,-2.),tag='person')
  assert conflict(walker,9.)[1] and lead_accel([walker],9.)[0]<0
  assert not any(conflict(replace(walker,vy=2.),9.))
  assert not any(conflict(replace(walker,confirmed=False),9.))


def test_track_history_does_not_bleed_between_ids():
  road=RoadTracks()
  frame={'pos':(0.,0.),'heading':0.,'speed':4.,'geometry':Route([[0.,0.],[50.,0.]]),'bev_tracks':[car(14.,0.,4.)]}
  road.step(frame)
  a,_=road.step(dict(frame,bev_tracks=[car(15.,0.,12.)]))
  assert 4.<a[0].vx<12.
  b,_=road.step(dict(frame,bev_tracks=[car(15.,0.,12.,key=2)]))
  assert b[0].vx==12.
  assert not road.step(dict(frame,bev_tracks=[]))[0]


def test_every_bearing_has_camera_coverage():
  angles=np.radians(np.arange(360))
  pts=np.c_[np.cos(angles),np.sin(angles),np.zeros_like(angles)]
  count=np.zeros(len(pts),int)
  for role,(_,_,fov,_,_) in MOUNTS.items():
    vertical=2*math.degrees(math.atan(.5*math.tan(math.radians(fov)*.5)))
    cam=calibration(role,(512,256),1.8,(fov,vertical))
    count+=cam.project(pts,parallel=True)[-1]
  assert count.min()>=1 and np.mean(count>1)>.4


def test_disjoint_seeds_and_reproducible_variation():
  suites=[sample_suite(split,73,20)for split in ('train','dev','test')]
  keys=[x.seed for s in suites for x in s]+[x.seed for x in build_eval25()]
  assert len(keys)==len(set(keys)) and suites[2]==sample_suite('test',73,20)
  assert len(suites[2])==140 and len(FAMILIES)==7
  for fam in FAMILIES:
    group=[x for x in suites[-1] if x.family==fam]
    assert len(group)==20 and {x.weather for x in group}=={'rain','clear','haze'}
    assert len({x.exposure for x in group})>=16
  assert len({s.map_str for s in suites[-1] if s.family=='highway_curve'})>1
  assert {s.walker_side for s in suites[-1] if s.walker_s}=={1,-1}


def test_footprint_rotation_and_image_stress():
  assert pedestrian_clearance((0.,0.),0.,4.,2.,(2.2,.2),.3)<0
  assert pedestrian_clearance((0.,0.),math.pi/2,4.,2.,(2.2,.2),.3)>0
  sp=next(s for s in sample_suite('dev',99,4) if s.weather=='rain')
  a=np.full((64,128,3),100,np.uint8)
  p=stress_rgb(a,sp,4,View.FRONT)
  np.testing.assert_array_equal(p,stress_rgb(a,sp,4,View.FRONT))
  assert np.any(p!=a) and np.any(p!=stress_rgb(a,sp,8,View.FRONT))
