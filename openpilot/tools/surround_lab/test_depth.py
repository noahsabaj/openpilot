"""Synthetic calibration and timing regressions. No video or detector weights needed."""
from dataclasses import replace
from types import SimpleNamespace
import math
import numpy as np
import pytest

from .depth import Measurement, MotionFilter, estimate, fuse, lift
from .image_tracks import ImageTracks, RING, Tile, pack_views, unpack_views
from .rig import Camera, View


def camera(role=View.FRONT):
  return Camera(role,640,320,np.array([[400.,0.,320.],[0.,400.,160.],[0.,0.,1.]]),
                np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]]),np.array([0.,0.,1.6]))


def obs(x,y=0.,tag='vehicle',view=View.FRONT):
  return Measurement(tag,np.array([x,y]),np.diag([.04,.09]),(view,),.95)


def pose(x=0.,y=0.,heading=0.):
  c,s=math.cos(heading),math.sin(heading)
  return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]]),np.array([x,y,0.])


def test_calibrated_near_face_range_and_ground():
  c=camera()
  m=estimate(c,[280.,160.,360.,224.],'car',.9)
  assert 11.<m.x<12. and abs(m.y)<1e-8 and m.sigma_m>0.
  assert min(np.linalg.eigvalsh(m.covariance))>0.
  np.testing.assert_allclose(m.point,estimate(replace(c,center=np.array([0.,0.,1.26])),[280,160,360,224],'car',.9,ground_z=-.34).point)
  assert estimate(c,[280.,150.,360.,224.],'person',.9).x<m.x
  assert estimate(c,[0,160,80,224],'car',.9).truncated
  assert estimate(c,[280.,159.,360.,320.],'car',.9) is None
  assert estimate(c,[280.,70.,360.,119.],'car',.9) is None
  assert estimate(c,[280.,155.,360.,224.],'sign',.9) is None


def test_uncertainty_grows_at_range_and_truncation():
  c=camera()
  close=estimate(c,[280,160,360,224],'car',.95)
  far=estimate(c,[308,160,332,180],'car',.95)
  assert close.sigma_m<far.sigma_m
  assert estimate(c,[0,160,80,224],'car',.95).sigma_m>close.sigma_m
  assert estimate(c,[280,160,360,224],'car',.4).sigma_m>close.sigma_m


def test_invalid_boxes_and_calibration():
  for bad in ([320,160,310,220],[10,10,np.nan,50],[-8,160,380,220]):
    with pytest.raises(ValueError):estimate(camera(),bad,'car',.9)
  with pytest.raises(ValueError):estimate(camera(),[10,100,20,180],'car',1.2)
  with pytest.raises(ValueError):lift({View.FRONT:camera(View.LEFT)},dict(FRONT=dict(detections=[])))


def test_cross_camera_deduplication_and_class_separation():
  a=obs(11.)
  b=obs(11.3,view=View.FRONT_LEFT)
  merged=fuse([a,b])
  assert len(merged)==1 and len(merged[0].roles)==2 and 11.<merged[0].x<11.3
  assert len(fuse([a,obs(11.1)]))==2
  assert len(fuse([a,replace(b,tag='person')]))==2
  assert len(fuse([a,obs(11.,3.9,view=View.FRONT_LEFT)]))==2


def test_world_anchored_stationary_track_and_rotation():
  tracker=MotionFilter()
  a=tracker.step(0,[obs(10.,2.)],pose())[0]
  b=tracker.step(100_000_000,[obs(2.,-9.)],pose(1.,0.,math.pi/2))[0]
  assert not a.confirmed and b.confirmed and a.track_id==b.track_id
  np.testing.assert_allclose([b.vx,b.vy],[0,0],atol=1.e-6)
  np.testing.assert_allclose([b.x,b.y],[2.,-9.],atol=1.e-6)


def test_gap_prediction_uncertainty_and_expiry():
  track=MotionFilter()
  for i in range(6):t=track.step(i*100_000_000,[obs(12.+.45*i)],pose())[0]
  assert 3.5<t.vx<5.5
  mid=track.step(550_000_000,None,pose())[0]
  assert mid.visibility=='predicted' and mid.misses==0
  lost=track.step(700_000_000,[],pose())[0]
  assert lost.x>mid.x>t.x and lost.misses==1
  assert lost.confidence<t.confidence and lost.sigma_m>t.sigma_m
  assert not track.step(1_100_000_000,[],pose())


def test_plausible_occlusion_is_bounded():
  tracker=MotionFilter()
  tracker.step(0,[obs(18.)],pose())
  original=tracker.step(100_000_000,[obs(18.)],pose())[0]
  for i in range(2,9):
    out=tracker.step(i*100_000_000,[obs(8.)],pose())
    held=next(o for o in out if o.track_id==original.track_id)
    assert held.visibility=='occluded'
  assert not any(o.track_id==original.track_id for o in tracker.step(1_000_000_000,[obs(8.)],pose()))


def test_tracker_clock_and_invalid_pose():
  f=MotionFilter()
  f.step(1,[],pose())
  for ns in (0,1):
    with pytest.raises(ValueError):f.step(ns,[],pose())
  with pytest.raises(ValueError):f.step(2,[],(np.eye(3),np.full(3,np.nan)))
  with pytest.raises(ValueError):f.step(2,[],(np.diag([-1.,1.,1.]),np.zeros(3)))


def test_mosaic_view_selection_and_deprojection():
  rgb={r:np.full((256,512,3),[int(r),9,27],np.uint8) for r in RING}
  image,tiles=pack_views(rgb,RING)
  assert image.shape==(640,640,3) and len({t.role for t in tiles})==7
  for t in tiles:
    x,y,w,h=t.tile
    np.testing.assert_array_equal(image[y+h//2,x+w//2],[27,9,int(t.role)])
  front,restricted=pack_views(rgb,(View.FRONT,))
  assert all(t.role==View.FRONT for t in restricted)
  assert np.all(front[320,5]==114)
  with pytest.raises(ValueError):pack_views({View.FRONT:rgb[View.FRONT]},RING)
  tile=Tile(View.REAR_RIGHT,(20,40,200,100),(100,100,400,200),True)
  one={'box':[200,150,260,230],'label':'car','confidence':.91}
  restored=tile.restore(one)
  assert restored['box']==[70,65,100,105]
  assert tile.restore(dict(one,box=[95,110,200,160])) is None
  assert len(unpack_views([tile],[one,one],17)['REAR_RIGHT']['detections'])==1


def test_camera_tracker_requires_all_views_but_no_actor_input():
  def blank(out,feed):
    assert feed['images'].shape==(1,3,640,640)
    return [np.zeros((1,8400,85),np.float32)]
  image=ImageTracks(SimpleNamespace(model=SimpleNamespace(run=blank)))
  rgb={r:np.zeros((320,640,3),np.uint8) for r in RING}
  image.reset({r:camera(r) for r in RING})
  assert image.step(0,(0,0),0,1,rgb)==([],[])
  assert image.step(50_000_000,(.05,0),0,1,None)==([],[])
  assert image.frames==1
  with pytest.raises(ValueError):image.step(100_000_000,(.1,0),0,1,{})
