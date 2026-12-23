# Frozen seven-camera simulation protocol

This design was registered after the development comparisons and before scoring the test runs. The numerical outcomes are kept separately. This file contains only the synthetic study design and digests.

| Field | Registration |
|---|---|
| UTC registration | 2026-12-20T02:16:56.781465+00:00 |
| Test generation seed | `1099377419129455` |
| Selected model | `road_r2.pt` |
| Weights SHA-256 | `f641ae3f93d7266e11deabc069768a515b085e40d503b5a868792a0edcf7d17a` |
| Test design SHA-256 | `de075a2ab7d7e0b0dbf893dbfe88ded073c169314c7f165e2b21030d1998a7cf` |
| Legacy replay SHA-256 | `190f1121e737669b9d85222ab4ec094fe0bf939c5202e1e74f27b1de17b7eae4` |
| Frozen detector SHA-256 | `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` |

## Primary question

How does the pass rate change when the same frozen network receives seven-camera RGB tracks instead of noisy simulator tracks? Each scenario runs with simulator tracks, all seven views, three forward views and the single forward view. All four arms receive the same route and odometry interface. They infer signal colors from RGB. Model weights and rules remain fixed for all arms.

The test consists of 140 world seeds, with 20 instances for each of seven families. All 560 registered trials count. A missing episode blocks aggregation. The same 25 earlier development scenarios run separately with simulator and seven-camera inputs, yielding 50 diagnostic replays.

Families cover bends with random traffic, signals, stop signs and cross traffic, turns, stopped vehicles and cut-ins, pedestrians, and a braking lead on a curve. Exposure, rain and haze affect camera images only. The detector processes synchronized images at 5 simulated Hz. The network runs at 20 simulated Hz. The rendering and inference wall time does not introduce simulated delays.

## Scoring

Arrive before the horizon without a registered collision, red crossing, missed stop or route departure. Challenge episodes also check the front bumper for red and ten consecutive ticks at <=0.6 m/s before the stop line.

The primary effect is the seven-camera pass percentage minus the simulator-reference pass percentage. The paired interval uses 10,000 bootstrap draws of complete matched scenarios within each family. Camera layout ablations are secondary. Separate counts cover collisions, red crossings, missed stops, route deviations, timeouts and progress. No outcome on the 140-case test selects the model or changes the protocol.

The registration hashes cover local JSON files with timestamps, source hashes, candidate name and full synthetic scene specifications. Reusing the generation seed with the same source and dependencies reproduces the test parameters. A fresh timestamp changes the hash of a newly created file.

## Notes added after the study

These notes change no registered text, design or score.

**2026-12-23, signals.** Most lights turn green before the car can arrive. A reference driver that ignores lights and all other vehicles passes 18 of the 20 signal cases here (all but `test-1-007` and `test-1-019`) and all 5 in the legacy replay. The signal rows are therefore not evidence of obeying a red light.

**2026-12-23, cross traffic.** Scripted cross vehicles start on a timer and clear the junction before the car comes near. In the recorded simulator-track and seven-camera runs, the last one was gone before the car had driven 80 m in all 36 test cases and all 8 legacy cases that have cross traffic. The same reference driver passes all 20 test stop-sign cases and all 5 legacy ones. The family described above as "stop signs and cross traffic" measures stopping at the line. It is not evidence of yielding.

A later suite should time red lights and cross vehicles from the car's arrival, and should be registered only if this reference driver fails a stated share of the cases.

**2026-12-23, simulator 2.0.0.** This protocol belongs to simulator 1.0.0, and it only runs with the code at the git tag `sim-v1.0.0`. Simulator 2.0.0 times lights and cross vehicles from the car's arrival and refuses suites that a blind driver passes. Its scores cannot be compared with the ones here. The README has the commands for both.

## Source fingerprints

These are the files at the tag `sim-v1.0.0`. Later versions of some of them differ.

- `e2e_planner/causal.py` — `930a47c99342664821387ab6fa18308d65c1a618d53b4baf5f119bb3845ab8b7`
- `e2e_planner/model.py` — `6264a3e72a72cdac3396ac2f9b2a1437e4c3aee9efb7913d260323997953558e`
- `e2e_planner/train_dagger.py` — `a65e587480f9b55d3c65e8d13190f0703058eecdc38189d961c453a9ac087dbe`
- `e2e_sim/camera_rig.py` — `076e4f1a20ac9c91276274b5048759ffdd2403cdf888b30be3d06fbadf049277`
- `e2e_sim/challenge.py` — `46a226201368b62756ecb4bb3e6635712745fe8261d0175619a9f40fe20712e2`
- `e2e_sim/policies.py` — `953df0b31cb9e1caadcda147e3f461e8531abfaac8eacf5be94749b8aff7ac6d`
- `e2e_sim/route.py` — `cdeb12f9ef091e04c75f2e74c4de493dce9316eced1e1b9a5f8aefe733fba245`
- `e2e_sim/scenarios.py` — `74d525fe56e04217b9d9f78fe0a8a1c351bfe5b2cb97c6a0547aaf8685703ca9`
- `e2e_sim/sensors.py` — `3a9b421ca4c16ae23d800e9b3b13fa4d2f92f2dabbbba3210bc8462c0f855a8c`
- `experiments/evaluate.py` — `eea047efd1503b048aa5558892d34c9cf0ab9e2daf71c89830c3d6a772185ca3`
- `experiments/train.py` — `4a2bf32071046aebd69acd7af3346121c3c9470aa5be86fff4f739c05f526ca3`
- `surround_lab/bev.py` — `d3ff6ed2e9ab3ddfdc01cd55b07292428694119a72781320727d79a5a4d04ea4`
- `surround_lab/depth.py` — `5d266ee439fd8c4aee079692d6c00119bcb9e6802280943a7c57035b5fec31b1`
- `surround_lab/detector.py` — `2acc3610abf956a2fc15c18896e811ade3837545f3fcdaf1b2fb786cf044f5bc`
- `surround_lab/image_tracks.py` — `fc294103b004e6ecc7d773ef5772b504c5d354d7d17e3058d16ab653865d666a`
- `surround_lab/rig.py` — `f48843e4542e0559fcdb2629ace30b21ab4ad3329485bff13a8dd2290837b12b`
