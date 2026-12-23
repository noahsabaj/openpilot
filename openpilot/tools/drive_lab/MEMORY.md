# Does the driving model need a memory?

**Plan and predictions, written on December 22, 2026 before any model in this study was trained.** Results are added below the line at the end and the text above it stays as written.

## The question

The driving network sees one camera frame at a time. The only history it gets is a short average of each tracked object's velocity. The tracker drops an object 0.55 seconds after losing sight of it, or 0.85 seconds when something is in the way.

Some situations cannot be solved that way. A person standing at the roadside walks behind a parked van and comes out in front of the car. At the moment before they step out, the frame looks the same as a parked van with nobody behind it. The right speed depends on what was seen two seconds earlier.

## Two models that differ only in memory

Both start from the crossing policy `c2.pt` and add one gated recurrent layer of 128 units after the network's trunk. Its output is added back through a matrix that starts at zero, so both begin as exactly the same driver as `c2.pt`.

| Arm | What happens to the 128 numbers |
|---|---|
| `memory` | Carried from each tick to the next, and cleared at the start of a drive |
| `erased` | Set to zero before every tick |

The two have the same parameters, arithmetic, training drives, order, loss and schedule. Three training seeds each. The design follows [Architecture Lab's](https://github.com/noahsabaj) finding that carrying state across training chunks mattered more than a longer gradient. Chunks are 64 ticks, 3.2 seconds, with state carried between them.

## Training

1. Shared drives: the 538 camera drives behind `c2.pt`, plus new hidden-walker drives steered mostly by `c2.pt`.
2. Fit both arms on them.
3. Each fitted model drives the same new training scenes itself. Its own drives join its training set, and it is fitted again.

The teacher may use a walker's true position only while the camera tracker has that walker confirmed. Once they are out of sight it assumes they are standing at the edge of the van and passes at 3 m/s. It is not told when a hidden walker starts to move, so every label can be worked out from what the car has already seen. The teacher never drives an evaluated model.

## Hidden-walker scenes

A van stands beside the lane. Four kinds:

| Kind | What happens | What it tests |
|---|---|---|
| `emerge` | Visible at the roadside, walks behind the vehicle, steps out once the car is 6.5 to 10.5 m away | Needs memory |
| `gone` | Walks behind the vehicle and stays there | Slowing without stopping for good |
| `bystander` | Stands in plain view, never moves | Same, without hiding |
| `empty` | Only the parked vehicle | Whether a model just slows for every parked vehicle |

The walker's moment depends on the car's distance and not on the clock, so a model cannot avoid the test by arriving late. A walker who has waited six seconds steps out anyway.

Development runs of the existing policies set these distances, before any training here. On an easier version with longer trucks, the older `road_r2` policy hit 63 of 90 emerging walkers. `c2.pt` hit 2 and stopped for good in 26 of the 180 scenes. The camera confirmed the walker before they hid in only 53 of 90. Where it did not, memory has nothing to work with, so results are also given for the scenes where it did.

## Predictions

1. On `emerge`, `memory` collides at most half as often as `erased`, averaged over seeds, and less often in all three seed pairs.
2. On `empty`, `memory` is no more than 0.5 seconds slower than `erased`. If `erased` improves on `emerge`, it does so by slowing for empty parked vehicles too.
3. On the 120 crossings and 83 general scenes, the arms are within two failures of each other on average.
4. `memory` reports a red or yellow light on roads without signals in fewer samples than `erased`.
5. Repeating the same scene changes the outcome less often for `memory`.

**What would count against memory:** losing prediction 1, or winning it only by being slower on `empty`. A known risk is a model that learns to continue whatever it was doing. It would show up as late braking and freezes.

---

## A third arm, added at 16:46 UTC on December 22, 2026

The first fits of `memory` and `erased` were running and no trained model had been scored. Everything above still applies.

`recall` is `erased` with a memory written by hand ([`recall.py`](experiments/recall.py)). When a tracked person goes out of sight, their entry stays in the network's list of objects at the place they were last seen. It is marked as remembered, and its stated uncertainty grows by a meter each second. It goes away when the car has passed it, when the person is seen again within walking distance, or after ten seconds. The network can use the entry or ignore it.

It has the same size, training drives, seeds and schedule as the other two, and also drives itself before its second fit. The idea of feeding a network a programmed hint comes from [doubleAI's compression study](https://www.doubleai.com/research/compression-and-mechanistic-intervention).

On the 180 shared practice drives, `recall` held someone in 85 of 90 `emerge` drives, 27 of 29 `gone`, 24 of 30 `bystander` and none of 31 `empty`.

Predictions:

6. On `emerge`, `recall` collides at most half as often as `erased`, averaged over seeds, and less often in all three seed pairs.
7. On `emerge`, `recall` collides no more often than `memory`, averaged over seeds.
8. On `gone`, `recall` stops for good no more often than `memory`, give or take one drive on average.
9. On crossings and general scenes, `recall` is within two failures of `erased` on average.

**How to choose:** if `recall` and `memory` are within two failures of each other on `emerge`, averaged over seeds, `recall` is the better choice. It is easier to inspect, and it cannot learn to continue whatever it was doing. If `memory` is clearly ahead, the learned state holds something useful beyond where people were last seen.

---

## Results, December 22, 2026

Each number is the average of three training seeds. For the slowest speed it is the average of each seed's median. Hidden-walker scenes ran three times, crossings and general scenes once. `c2.pt` is the policy all three started from, and ran once.

| | `c2.pt` | `erased` | `memory` | `recall` |
|---|---:|---:|---:|---:|
| `emerge`, walker hit, of 90 | 21 | 0 | 0.33 | 0.22 |
| `gone`, stopped for good, of 30 | 9 | 2.22 | 0 | 0.56 |
| `empty`, slowest speed beside the van, median | 5.5 m/s | 2.9 m/s | 2.8 m/s | 6.0 m/s |
| `empty`, slowest speed beside the van, mean | 5.2 m/s | 2.9 m/s | 3.5 m/s | 5.8 m/s |
| `empty`, seconds to finish | 27.9 | 29.7 | 29.5 | 28.1 |
| Crossings failed, of 120 | 1 | 0 | 0 | 0 |
| General scenes failed, of 84 | 1 | 1 | 1 | 1.33 |

**A learned memory did not help.** Training on the new scenes fixed the collisions with or without it. The network without memory learned to slow for every parked van, as prediction 2 expected. That was enough to prevent every collision, which was not expected. `memory` learned the same habit less firmly: it slowed for most empty vans, but two of its three seeds passed 22% and 33% of them without dropping below 4.5 m/s. Its one advantage was that it never stopped for good.

**The hand-written memory did what was intended.** `recall` slows when someone has walked behind the van and passes an empty van at normal speed. The other two lose 1.6 to 1.8 seconds at each empty van.

**Its weakness is a walker the camera never saw.** All five collisions, three by `memory` in one scene and two by `recall`, were in rain with a walker who was never confirmed before hiding.

| Collisions on `emerge` | Walker seen first | Walker never seen |
|---|---:|---:|
| `erased` | 0 of 754 | 0 of 56 |
| `memory` | 0 of 772 | 3 of 38 |
| `recall` | 0 of 771 | 2 of 39 |

| Prediction | Held |
|---|---|
| 1. `memory` halves collisions on `emerge` | No. `erased` had none |
| 2. `memory` at most 0.5 s slower on `empty` | Yes. 0.2 s faster |
| 3. `memory` and `erased` within two failures elsewhere | Yes |
| 4. `memory` reports fewer false lights | No. 0.31% for both |
| 5. `memory` changes outcome less often between repeats on `emerge` | No. Neither ever changed |
| 6. `recall` halves collisions on `emerge` | No. `erased` had none |
| 7. `recall` collides no more often than `memory` | Yes. 0.22 against 0.33 |
| 8. `recall` stops for good no more than `memory` plus one | Yes. 0.56 against 0 |
| 9. `recall` and `erased` within two failures elsewhere | Yes |

By the rule set beforehand, `recall` is the better choice of the two memories. These are development scenes and simulation only. `recall` has not had a locked test and does not replace `c2.pt`. One of its three seeds also failed a signal intersection that every other model passed.

The scenes could not separate the arms on collisions, because slowing for every van was always a safe answer. A harder test would need streets where that answer is too slow or not enough.

## Notes added on December 23, 2026

No recorded result or count was changed.

- **Slowest speed beside the van.** The first version of this table gave the median without saying so, and rounded 2.88 m/s for `erased` down to 2.8. The mean row and the sentence about the habit of `memory` were added. The speed is the lowest one recorded from 20 m before the walker's line to 5 m past it. `memory_eval compare` now prints it. The share of drives that stayed above 4.5 m/s was 33%, 22% and 10% for the three `memory` seeds, 4%, 0% and 8% for `erased`, 83%, 94% and 92% for `recall`, and 60% for `c2.pt`.
- **General scenes.** The set has 84 scenes. The plan says 83.
- **One hit by `c2.pt` was not a collision.** In `dev-bystander-137` the car passed a parked van with about 1.1 m of clear space and was scored as hitting it. The simulator counts any two vehicle centers closer than 3.05 m as a collision, even side by side. This is the only `bystander` hit in the study and is not in the table above.
- **One general failure is probably not real.** Every model is scored as colliding in `dev-0-002`, a few ticks before the end. The simulator measures progress in steps of 2 m, so it notices the finish late. In 9 of the 10 runs the car had very likely passed the finish before the hit. The tenth, `memory-2`, is unclear. This adds one failure to every column of the general row, so the comparison between the models barely changes.
- **Results and checkpoints.** The recorded episodes name their model but not its checksum. New ones store it, and the tools refuse to mix two checkpoints under one name.

Simulator 2.0.0 compares the outlines of the two vehicles and measures progress by exact distance along the road. The results here are from 1.0.0, and scores from the two versions cannot be compared. The study can only be repeated or recounted with the code at the git tag `sim-v1.0.0`.
