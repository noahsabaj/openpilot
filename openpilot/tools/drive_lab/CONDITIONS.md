# Follow-up protocol for light and weather

The registered 140-scenario benchmark has already been scored. Rain and turn direction were coupled in that design. Four of five seven-camera turn timeouts occurred on rainy left turns. The fifth occurred on a clear right turn. All five had low exposure. The original scores remain unchanged.

This exploratory follow-up uses 12 new turn scenes and 12 new pedestrian scenes, six per direction in each family. All six combinations of exposure (0.52 and 1.00) and appearance (clear, haze, rain) are tested on each template in randomized order. The network, detector, scoring, route and actor seeds remain fixed. The 24 new seeds are disjoint from the primary 140.

Turn pass percentage at 0.52 exposure minus 1.0, averaged across all three image conditions, paired by scene.
Pedestrian outcomes, clear versus haze and rain, and timeouts at each brightness.
Intervals resample whole scenes within each direction, 10,000 times. These simulated image effects do not change tire grip.

| Item | Value |
|---|---|
| Registered | 2026-12-20T06:38:16.931162+00:00 |
| Random seed | `841716199141394` |
| Protocol SHA-256 | `1ac5966d08a2aa7b80137504e9bb8446d4e26ceaf0ed407dca5f6e3c89bbfef6` |
| Parent design SHA-256 | `de075a2ab7d7e0b0dbf893dbfe88ded073c169314c7f165e2b21030d1998a7cf` |
| Checkpoint SHA-256 | `f641ae3f93d7266e11deabc069768a515b085e40d503b5a868792a0edcf7d17a` |
| Runner SHA-256 | `9e357ec013a809763003104f8d17b026130ee9702b96c1edde7941d54fc06129` |

This study belongs to simulator 1.0.0 and needs the code at the git tag `sim-v1.0.0`. The README says how to set that up. There the follow-up can be replayed with `python -m experiments.conditions sweep` followed by `python -m experiments.conditions score` in the isolated simulator environment with the original local protocol. Use `experiments.conditions.generate` with the seed above and the parent test seed set to reconstruct the 24 matched templates.
