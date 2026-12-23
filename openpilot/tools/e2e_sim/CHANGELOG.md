# Simulator versions

`VERSION` in `__init__.py` says which simulator produced a score. The numbers mean:

- **Major**: an existing scenario can end differently. Scores from before and after cannot be compared.
- **Minor**: new scenarios or measurements. Existing scenarios end the same way.
- **Patch**: no outcome can change.

A design file records the version it was registered with. One without a version is 1.0.0.
A design only runs on the version it names.

There is one copy of the code in the tree. Older versions are git tags, for example:

```
git worktree add <dir> sim-v1.0.0
```

## 2.0.0

Scores from 1.0.0 cannot be compared with scores from 2.0.0. In 1.0.0 a driver who ignored every light and
every crossing vehicle still passed, because both were gone before the car arrived.

What can change a result:

- **Signals are timed for the car's arrival.** `light` is `red`, `turns_red` or `turns_green`. Four worlds in five
  need a stop. In the fifth the light turns green in time, which catches a driver who stops for no reason. The
  schedule is fixed at reset from an estimate of when an unobstructed car reaches the line. It does not depend on
  what the driver does.
- **Cross traffic conflicts with the car.** Vehicles drive at a steady speed from the start, in real lanes: from the
  left on the near half of the road, from the right on the far half. At a stop sign the first one is timed for a
  driver who stops properly and then goes without looking. At a signal they only pass while the light is red.
- **No random traffic at signals and stop signs.** MetaDrive's own vehicles ignore the light and could drive through
  the scripted ones.
- **A collision means the outlines touch.** Before, two centers within 3.05 m counted, so passing side by side with a
  meter to spare was a crash.
- **Progress is exact.** Position along the route, the distance to the line, the waypoints and the finish come from a
  projection onto the route. Before, they came from the nearest of a set of points 2 m apart.
- **One set of rules at the line, judged by the front bumper.** Running a red means the bumper crosses while the
  light is red. Crossing on yellow is legal. A stop needs ten ticks in a row at 0.6 m/s or less, with the bumper in
  the last 9.5 m before the line.
- **An impossible turn is an error.** A route that asks for a turn the map does not have raises `ValueError`. Before,
  the car went straight and the world still counted as a turn.
- **Walkers are always visible.** Every pedestrian world has a flat 18 m shoulder. The stock bank hid people waiting on
  the right.
- **Walkers and cut-ins are timed to conflict.** A walker and a car that does not brake reach the middle of the lane
  within 1.1 s of each other. A vehicle that cuts in drives at 55-70% of the car's speed.
- **Weather and light level are independent of everything else.** Every kind of light, turn, lead and walker meets each of
  them equally often, in random order. In 1.0.0 left turns came with rain and right turns with haze.
- **Openpilot is controlled properly.** It gets its own camera height, a set cruise speed, and a car that turns and
  accelerates as it asks. The other drivers keep the old conversion to pedals and steering, which brakes at up to 22 m/s².
- **More time.** Worlds where the car has to wait or follow someone allow 38 s.

New:

- `ChallengeWorld.checks()` reports whether a stop was needed, the light when the car crossed the line, how many vehicles the driver let pass, and how close in
  time the car and anyone crossing used the same spot.
- `validity.py` checks a suite before it is used. A driver who does not look must fail it, and the reference driver
  must pass it.
- `BlindPolicy`: the reference driver without lights, vehicles or people.
- `OpenpilotRig`: images with the camera height, angle and packing that the openpilot model expects.

Removed: `build_eval25`, `build_train_specs`, `UrbanWorldWrapper`, `ScenarioSpec`, `HybridAutopilotPolicy`, the reference
driver that ignored road curvature, and the old runner and its report.

## 1.0.0

The simulator behind every result recorded before 2.0.0.
