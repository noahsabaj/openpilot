# Pedestrians who pause, then step out

**On 620 new simulated scenes, the retrained policy hit no pedestrians. The current one hit 18.** With walkers who pause beside the lane and then step out, collisions fell from 17 of 240 to 0 of 240, a difference of -7.08 percentage points (95% interval -10.42 to -4.17). It also passed 140 of 140 general driving scenes, against 134.

The scenes, both models and the scoring were fixed before the first run. Registration SHA-256 `aa7b4185b0a57850d45eec5fa24cd42c71cd9d985c1c96efff7917ca9af8d86f`.

## Crossings

| Walker | Scenes | Current: hit | New: hit | Current: within 1 m | New: within 1 m | New: closest | Added time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pauses, then steps out | 240 | 17 | 0 | 81 | 0 | 2.29 m | +1.8 s |
| Walks steadily | 80 | 1 | 0 | 9 | 0 | 2.26 m | +3.1 s |
| Stands near the lane | 80 | 0 | 0 | 0 | 0 | 2.67 m | +2.5 s |
| Stands further back | 80 | 0 | 0 | 0 | 0 | 4.63 m | +2.4 s |

The new policy is slower around people. It adds about two seconds when someone is waiting beside the road, including people who never cross.

## General driving

| Family | Current | New |
|---|---:|---:|
| Highway bends | 20/20 | 20/20 |
| Signals | 18/20 | 20/20 |
| Stop signs | 20/20 | 20/20 |
| Turns | 16/20 | 20/20 |
| Stopped leads and cut-ins | 20/20 | 20/20 |
| Original pedestrian scenes | 20/20 | 20/20 |
| Braking lead on a bend | 20/20 | 20/20 |

The current policy failed 6 of these: four turns where it stopped and never continued, and two red lights. The paired difference is +4.29 points (95% interval 1.43 to 7.86).

## What was wrong

The network had never been taught that a person standing beside the lane might step out. Its teacher ignored anyone who was not moving toward the car's path. When a walker paused and then moved, the network gave no useful braking even though the tracker had confirmed the person and marked them as crossing.

The new teacher slows for anyone near the lane and stops for anyone entering it. The policy learned from 498 new simulated drives in three rounds, on top of 40 earlier ones. It is the same network with new weights. No rule or teacher acts at test time.

## What this does not show

- Everything here is simulated. It says nothing about real roads or your car.
- One training run produced this policy. The recipe has not been repeated with other seeds.
- In development, the policy hit crossing traffic at one junction in 8 of 8 repeats, where the current policy got through. That scene is not in this test.
- Three of the 20 pedestrian scenes in the original 140-case benchmark place the walker inside a hillside, where no camera can see them. The crossing scenes here use a wide flat shoulder instead. The original benchmark is unchanged.
- These runs use the faster simulator setup described in the README. Both models ran on it.

## Note added on December 23, 2026

**The signal scenes say little about obeying a red light.** In most of them the light turns green before the car can reach it. A test driver that ignores every light and all traffic passes 15 of the 20 signal scenes here. Four of the five it fails need the car to slow or stop for a red light: `test-1-001`, `test-1-005`, `test-1-007` and `test-1-013`. In the fifth, `test-1-014`, it hits cross traffic after the light turns green. The current policy's two red-light failures, `test-1-005` and `test-1-013`, are among those four. The scores above are correct as recorded, but they do not show that either policy obeys red lights in general. The next set of scenes should time the light from the car's expected arrival, and registration should check that a driver who ignores lights fails.

**These are scores of simulator 1.0.0.** Simulator 2.0.0 times the lights from the car's expected arrival, and registration checks that a driver who ignores them fails. Its benchmark tests both policies again, in 480 new crossings and 280 general scenes. Scores from the two versions cannot be compared. The README has the commands.
