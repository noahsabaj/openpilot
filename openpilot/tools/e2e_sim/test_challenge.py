"""Road geometry, visibility, pedestrian scoring and split integrity independent of an actual display."""
from dataclasses import replace
import math
import numpy as np
import pytest

from .challenge import ChallengeSpec, ChallengeWorld, sample_suite, FAMILIES, pedestrian_clearance
from .policies import make_policy
from .route import Route, RoadTracks, lead_accel, conflict, encode_road
from .sensors import calibration, MOUNTS, stress_rgb
from .scenarios import UrbanWorldWrapper, build_eval25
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


@pytest.fixture
def scene():
  """Unrendered world without traffic, and a function that runs one tick at a set speed, from a set place if given."""
  worlds=[]
  def start(family,road='SXS',**settings):
    world=ChallengeWorld(ChallengeSpec('rules',family,210,road,0.,10.,900,**settings),render_rgb=False)
    worlds.append(world);world.reset()
    def tick(arc=None,speed=0.,lateral=0.):
      car=world.env.agent
      if arc is not None:car.set_position(world._at(arc,lateral)[0])
      car.set_velocity([math.cos(car.heading_theta),math.sin(car.heading_theta)],speed)
      return world.step(0.,0.)[1]
    return world,tick
  yield start
  for world in worlds:world.close()


def roll_over_the_line(world,tick):
  for _ in range(100):
    if world.geometry.project(world.env.agent.position).s>world.stop_line_s+3:break
    tick(speed=4.)
  assert world.crossed_bumper and world.crossed_stop_line


def test_rolling_through_a_stop(scene):
  world,tick=scene('stop_yield_cross',stop_required=True)
  tick(world.stop_line_s-15,4.)
  roll_over_the_line(world,tick)
  assert world.longest_hold==0 and world.missed_hold and world.violations['stop_sign_miss']


@pytest.mark.parametrize('ticks',[9,10])
def test_stop_needs_ten_ticks(scene,ticks):
  world,tick=scene('stop_yield_cross',stop_required=True)
  for _ in range(ticks):tick(world.stop_line_s-6)
  roll_over_the_line(world,tick)
  assert world.longest_hold==ticks
  assert world.missed_hold==(ticks<10) and not world.violations['stop_sign_miss']


def test_bumper_over_the_line_on_red(scene):
  world,tick=scene('signal_intersection',red_duration_s=30.)
  front=world.env.agent.LENGTH/2
  tick(world.stop_line_s-front-.3)
  assert not world.crossed_bumper
  tick(world.stop_line_s-front+.3)
  assert world.crossed_on_red and not world.violations['red_light_run']


def test_leaving_the_road(scene):
  world,tick=scene('straight','SSS')
  assert not tick(60.,5.,3.8) and not world.violations['off_road']
  assert tick(62.,5.,6.5) and world.violations['off_road']


def test_finishing(scene):
  world,tick=scene('straight','SSS')
  assert not tick(world.goal_s-1.5,5.) and not world.arrived
  assert tick(world.goal_s+1.5,5.) and world.arrived and not any(world.violations.values())


@pytest.mark.xfail(strict=True,raises=AssertionError,reason='scenarios.py (locked) takes progress from the nearest 2 m waypoint')
def test_finishing_exactly_at_the_goal(scene):
  world,tick=scene('straight','SCSCS')
  tick(world.goal_s+.2)
  assert world.geometry.project(world.env.agent.position).s>=world.goal_s
  assert world.arrived


@pytest.mark.parametrize('lateral,hit',[
  (1.5,True),
  pytest.param(3.,False,marks=pytest.mark.xfail(strict=True,raises=AssertionError,reason='scenarios.py (locked) calls centers within 3.05 m a collision')),
  (3.3,False),
])
def test_passing_a_parked_vehicle(scene,lateral,hit):
  world,tick=scene('cutin_stopped_lead','SSS',stopped_lead_dist_m=45.)
  tick(45.,5.,lateral)
  assert world.violations['collision']==hit


@pytest.mark.xfail(strict=True,raises=AssertionError,reason='scenarios.py (locked) clears the light and the cross traffic before the car arrives')
@pytest.mark.parametrize('family',['signal_intersection','stop_yield_cross'])
def test_suite_catches_a_driver_blind_to_lights_and_traffic(family):
  passed=[]
  for spec in build_eval25():
    if spec.family!=family:continue
    world=UrbanWorldWrapper(spec,render_rgb=False);driver=make_policy('oracle')
    try:
      obs=world.reset();driver.reset(spec);done=False
      while not done:
        action=driver.step(dict(obs,traffic_light_state='green',bev_tracks=[]))
        obs,done=world.step(action.steer_norm,action.throttle_brake)
      passed.append(world.arrived and not any(world.violations.values()))
    finally:world.close()
  assert not all(passed)
