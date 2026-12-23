# Drive Lab

This is an offline research workspace for camera perception, recorded forecasts, MetaDrive closed-loop evaluation and passive U.S. 2023 Forester Sport log analysis. It has no on-road installer. The programs in this folder do not publish vehicle commands. The simulated actions have no hardware interface.

## Recreate the workspace

Use Python 3.12 on an Apple Silicon Mac with an active graphics session. The pinned MetaDrive environment renders offscreen. The library versions record the test machine. The computer vision, learning, simulation and vehicle decoders have separate dependencies.

From a new directory, keep the names in this example so scripts can find their siblings. `stage.py` links the source files beside the checkout, so each file exists once and an edit in either place is the same edit. Five files are hard links, because they look for data next to themselves. Edit them in place, so that both names stay the same file. `lock.py` and `adjudicate.py` in `study` also appear in the other study folders, because they take the study from the folder they run in. The helper never replaces a different file. Run it again after adding a file or switching branches.

```sh
mkdir -p work/advance
cd work/advance
git clone --branch research/offline-trajectory-lab https://github.com/noahsabaj/openpilot.git openpilot
git clone --branch research/forester-2023-safety https://github.com/noahsabaj/opendbc.git opendbc-forester
git -C opendbc-forester checkout --detach d8151f16ee208ab800aa3978719e543bdc4708d8
git -C openpilot submodule update --init opendbc_repo msgq_repo
python3 openpilot/openpilot/tools/drive_lab/stage.py
source experiments/environment.sh
uv venv --python 3.12 .venv
uv venv --python 3.12 study/probe/.venv
uv venv --python 3.12 sim/.venv
uv venv --python 3.12 opendbc-forester/.venv
uv pip install --python "$PY" -r "$DL/lab-requirements.txt"
uv pip install --python "$TP" -r "$DL/train-requirements.txt"
uv pip install --python "$SP" -r "$DL/sim-requirements.txt"
uv pip install --python "$FP" -r "$DL/forester-requirements.txt"
```

The research fork pins msgq at `85c2aa7c86642e4a4e0ffeeccfa761f888673b69` and its standard opendbc submodule at `66b4002800e30b0ca28f91f73e7dd872da147c76`. Passive Subaru validation uses the isolated sibling checkout. Use a separate interpreter for it so that duplicate capnp schema definitions cannot mix. The full openpilot build is unnecessary for the simulator. VisionIPC replay requires compiled msgq Python bindings. Some original trajectory tests and the Scarab smoke test also require the original pinned model files in `../../outputs/EyeSight-lab/models`.

The fork contains source. It intentionally excludes trained checkpoints, evaluations containing raw traces, camera bundles, owner information and recorded logs. A source clone alone cannot reproduce a numerical result. The local evidence package contains hashes and the checkpoint files. Use the original cache or rebuild it as described below. The recording sets and third-party models retain their licenses. The Argoverse 2 images and derived material here are for noncommercial research under [CC BY-NC-SA 4.0](https://www.argoverse.org/about.html) with attribution to Argo AI, LLC.

## Checks

```sh
source experiments/environment.sh
"$PY" "$DL/stage.py" --check
bash experiments/check.sh
bash experiments/check.sh --records
```

The second check also verifies the 125 sealed camera inputs and runs a counterfactual motion test. It requires the restored data. The first receipt, `bench/receipt.json`, did not cover the case index or the recorded motion that C is scored against. `bench/receipt-addendum.json` adds their digests. It was recorded after scoring, so it only shows changes from its date on. New receipts cover both. The test changes every future trajectory twice in memory and compares all non-outcome shadow fields. `experiments.verify_reports` then recomputes the hybrid, intent, probe, fusion and stop reports in memory and compares them with the stored files. The passive tests include damaged data, duplicate vehicle records, invalid clocks, unsupported firmware, disabled transport, redaction and write-once file permissions. The two full-corpus fixture tests are optional when the public cache is absent.

The release and version tests read the git tag `sim-v1.0.0`, so they need a full clone. A Mac skips two tests: forked simulation workers need Linux, and the test that only the memory model can learn from the past needs an NVIDIA GPU. Run both on a Linux node:

```sh
bash experiments/linux.sh unittest experiments.tests.test_workers experiments.tests.test_memory
```

The node needs `experiments/run/road/road_r2.pt`, `experiments/run/road/train.json`, `experiments/run/camera-training/scenes.json` and `view/detection/yolox_s.onnx`. Without the first three, the tests that use them are skipped.

## Passive vehicle data

Only existing local passive recordings are accepted. No USB, vehicle network or camera connection is used. The reader verifies the exact firmware match, platform, monotonic clocks, disabled controls, recorded dashcam configuration and the independently built passive interface before computing observations. Local input remains local. The report path must be new. The trace option records relative time, speed, steering angle and a limited set of state flags. Treat the trace as private.

```sh
"$PY" -m shadow_lab.shadow_logger --forester-rlog /path/to/recording.rlog.zst --trace --out private/replay.json
```

A local service-sheet transcription may be supplied with `--service-report`. Its only fields are `assembly`, `control` and `recognition`, each a string. Do not include personal details, serial numbers, free text or a VIN. The fields compare against known software sequences. They cannot determine RAM size or available FPGA capacity.

The optional public reference corpus is different from a private car. Download it only into an absent directory. The acquisition script checks the public manifest and each file digest. The reader itself has no downloader.

```sh
"$PY" forester/get_data.py cache/forester_public
"$PY" -m shadow_lab.shadow_logger --public-corpus cache/forester_public --out experiments/run/passive-v2.json
"$PY" -m experiments.platform_crosscheck
PYTHONPATH="$PWD/opendbc-forester:$PWD" "$FP" -m forester.can_audit_cli --public-corpus cache/forester_public
PYTHONPATH="$PWD/opendbc-forester:$PWD" "$FP" -m forester.longitudinal_safety_study
```

Both `noOutput` in recorded vehicle parameters and the recorded interface's runtime mode are reported. A recorded diagnostic mode is never a reason to change safety settings. No active cruise-braking samples were observed in the public data. Earlier conjectured command limits are withdrawn. Physical bus isolation and factory emergency-braking coexistence remain unverified.

## Causal forecasts and shadow replay

C, E and S are previously inspected regression sets. Their predictions and seals stay intact. The AV2 frames in E, S, the probe and student training sets and the new-roads forecasts have limited-range brightness, 16 to 235. The openpilot recordings and the simulator use 0 to 255. Rescaling the stored E and S inputs once changed Scarab's mean error from 3.23 to 3.16 m on E and from 3.27 to 3.31 m on S. For a new dataset, pass `--full-range` to `trajectory_lab.av2_packets`. The index of each new set names its encoding. The current speed input uses only the preceding half-second of AV2 poses or the most recent valid C state. The upper and narrow images both end at the decision frame. Future positions are supervision or evaluation targets. The offline report describes a learned correction to a Scarab path. The simulator uses separate neural control heads.

Note of 2026-12-23. The offline report counts 2 false standstills in 30 non-stop development cases. Those 30 are the cruise clips only. The same policy also turns one of the 8 slowdown clips into a standstill. The chosen threshold does not change.

Use a fresh workspace for a new training run. Re-running training can replace the working copies of the new checkpoints. The preserved historical weights use different names.

```sh
"$PY" -m experiments.receipts --out experiments/run/seals.json
"$PY" -m e2e_planner.causal
"$TP" -m e2e_planner.train_offline
"$PY" -m shadow_lab.ring_replay
"$TP" -m shadow_lab.shadow_logger
"$PY" -m shadow_lab.mine_failures
"$TP" -m experiments.verify_causal
```

The data dependencies are the original sealed inputs in `bench/task`, `study/task` and `study/signals/task`, the corresponding selection and result files, AV2 poses, `study/probe/test_features.npz`, `study/probe/test_meta.json`, `study/probe_v2/train_v2.npz`, its metadata, and `study/probe_v2/test_rgb.npz`. The scripts that built, sealed and labeled those inputs are `ready.py`, `update.py`, `lock.py`, `label.py` and `adjudicate.py` in `study`, `annotate.py` in `study/signals`, and `availability.py` and `download.py` in `bench`. They are kept as a record. Run each one from its study folder. Running `lock.py` with input appends to a sealed file. `bench/availability.py` also needs a link named `test_processes.py` to `openpilot/openpilot/selfdrive/test/process_replay/test_processes.py`. The archived extraction scripts are `study/probe_extract.py` and `study/extract_v2.py`. Some of those programs download public research data. Shadow camera analysis uses 20 existing windows under `study/conflict_rings`. Other clips have missing camera coverage. No zero-alert outcome is imputed, and the alerts do not count toward the review ranking. The replay runs one of the three training seeds, so it uses a stop threshold calibrated on that network alone, not the threshold stored for the average of the three.

## Camera analysis

The detector expects [YOLOX-S ONNX](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) at `view/detection/yolox_s.onnx`. It checks SHA-256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`. The full camera replay uses the AV2 rig calibration, detections, timestamps and host poses. Object labels only enter scoring. Every available group uses the most recent host pose by its last exposure.

The 20 held-out recordings are disjoint from development camera clips, the earlier road studies and the training cache. Both temporal and sparse views refer to the same recordings. The former have 25 adjacent exposures per camera. Sparse samples are used for geometry only. To reconstruct the new input lists from the original AV2 metadata cache, run `holdout.py extra` then `holdout_temporal.py` in `study`. The scripts download the selected public camera images. The following examples assume compiled msgq bindings for the isolated VisionIPC path.

```sh
"$PY" -m openpilot.tools.surround_lab.ring_study study/rings_extra/sample.json study/raw view/detection/yolox_s.onnx study/ring_extra_results --threads 2
"$PY" -m openpilot.tools.surround_lab.ring_study study/rings_continuous/sample.json study/raw view/detection/yolox_s.onnx study/ring_continuous_results --threads 2
"$PY" -m experiments.depth_bench dev
"$PY" -m experiments.depth_bench freeze
"$PY" -m experiments.depth_bench test
```

The object pipeline in use is `depth.lift` and `depth.fuse`. `lift_frame` and `fuse_detections` in `bev.py` are the frozen flat-ground baseline that the locked benchmarks compare against. The live bench preview (`surround_lab.inputs --preview --detector`) detects on its own thread, draws the last finished result with its age and starts new tracks after a camera outage. It uses `BevTracker` because its detection passes are too far apart for `MotionFilter`. The preview, `replay` and `coverage` load rigs through `surround_lab.lens`. It rejects rays that a distorted lens folds back into the image, and it inverts fisheye pixels correctly out to the edge of the view. The locked `rig.py`, `bev.py` and `depth.py` do not. Recorded results use pinhole rigs, so none of them change.

Freezing locks the estimator and scorer source hashes. The test refuses to overwrite existing results. For a replay, choose a fresh `--folder` for the three commands. Published percentages include eligible label recall and the matched fraction of predictions because the reference labels are filtered by range, class and lidar support.

The flat-ground reports come from three other commands. The first covers the bridge clip and the tracks drawn on its Ground view, the second the 12 E/conflict cases, and the third the yield governor.

```sh
"$PY" -m openpilot.tools.surround_lab.scoring view/av2 view/rig.json view/detection/boxes.json "$R/surround/bev-report.json" --overlay "$R/surround/bev-overlay.json"
"$PY" -m study.conflict_bev
"$PY" -m study.bev_governor
```

They share `surround_lab/scoring.py`. It places the road 0.34 m below the AV2 origin and merges detections only across different cameras. The older `surround_lab/bev.py` is locked. Its fusion can also merge two objects seen in one image, which lowers recall. That still applies to `bev-ring-report.json` and to the `flat` and `corrected_plane` baselines of `depth_bench`.

## Simulator versions

`e2e_sim` has a version number, now 2.0.0. `e2e_sim/CHANGELOG.md` says what each version changed.

- **Major**: an existing scenario can end differently. Scores from before and after cannot be compared.
- **Minor**: new scenarios or measurements. Existing scenarios end the same way.
- **Patch**: no outcome can change.

Every new plan and result records the version. One without a version is from 1.0.0. A plan only runs on its own version. Anything else is refused with the name of the tag to use. There is one copy of the code here, and older versions are git tags.

These are finished 1.0.0 studies. Their commands only work with the code at the tag:

- the original 25 scenarios and the older highway runs (`experiments.evaluate --split legacy`, `experiments.highway`)
- the [140-case benchmark](PROTOCOL.md) in `experiments/run/holdout`
- the [light and weather follow-up](CONDITIONS.md) and the repeated failures (`experiments.conditions`, `experiments.rechecks`)
- the 620-scene [crossing test](CROSSINGS.md) (`experiments.crossing_test`)
- the recorded results of the [memory study](MEMORY.md) (`experiments.memory_eval compare` and `publish`)

To rerun one, make a second workspace beside this one. It uses the same interpreters, weights and results.

```sh
git -C openpilot worktree add ../../advance-1.0.0/openpilot sim-v1.0.0
cd ../advance-1.0.0
python3 openpilot/openpilot/tools/drive_lab/stage.py
for name in .venv sim experiments/run view/detection; do ln -s "$PWD/../advance/$name" "$name"; done
source experiments/environment.sh
"$SP" -m experiments.evaluate run experiments/run/holdout experiments/run/road/road_r2.pt
```

Episodes that are already there are checked and kept. To drive them again, copy the `design.json` to a new folder. The README in that workspace has the other commands. Training there also needs the files in `e2e_planner` and `study` that git does not hold.

Finished 1.0.0 results can still be checked from here. `experiments.aggregate` and `experiments.audit_release` compare the source that a design recorded with the files at its tag, then recount the episodes.

```sh
"$PY" -m experiments.aggregate experiments/run/holdout "$R/sim/holdout"
"$PY" -m experiments.aggregate experiments/run/legacy "$R/sim/legacy"
```

## The 2.0.0 benchmark

One registered design answers every question: 280 general worlds, 40 from each of seven families, and 480 pedestrian crossings. It compares the current policy `road_r2.pt` with the retrained `c2.pt`. In the general worlds both also run with simulator tracks, three forward cameras and one camera, and stock openpilot drives with its own camera view, a set cruise speed and turn requests. A blind driver, which sees no lights, vehicles or people, drives every world too.

```sh
bash experiments/linux.sh experiments.benchmark register
bash experiments/linux.sh experiments.benchmark run --jobs 12
"$SP" -m experiments.benchmark score
```

`register` needs the three earlier test designs: `holdout/design.json`, `conditions/protocol.json` and `crossing-test/design.json`, all in `experiments/run`. Run it on Linux like the drives, because a few worlds end differently on a Mac. It draws worlds that no earlier test used. It then drives the general worlds without rendering, once with the blind driver and once with the reference driver. If the blind driver passes too many of the worlds that need a reaction, or the reference driver fails too many, it stops and shows the table. In that case fix the timing in `challenge.py`. Do not register again until a draw passes. Registration fixes the worlds, both models, the source, the scoring and the questions, so finish every code change first.

`run` needs Linux. To share the work between machines, give each one a part, such as `--part 0 2` and `--part 1 2`. All drivers meet a world on the same machine. A run that stops can be started again and only drives what is missing. Each machine needs:

- `experiments/run/2.0.0/benchmark/design.json`, exactly as registered
- `experiments/run/road/road_r2.pt` and `experiments/run/crossing-models/c2.pt`
- `view/detection/yolox_s.onnx`
- `driving_supercombo.onnx`, in `../../outputs/EyeSight-lab/models` or the folder named by `MODELS`

Copy the `episodes` folders of all machines together before scoring. Scoring does not need the simulator, but it reads `crossing-test/results.json` for the comparison with 1.0.0. `score` refuses missing, extra or changed episodes. It writes `results.json`, `episodes.csv` and `report.md` beside the design.

## Training and selection

The planner uses projected distance along the route, signed offset, filtered velocity, crossing risk, class and measurement uncertainty. The simulator supports seven fixed cameras. Every arm has the same forward image, an upper crop, odometry, navigation geometry, legal-stop metadata and speed target interface. Camera arms raise if they read simulator actor positions. Ground-truth signals and availability are used for training supervision or scoring. No oracle drives the evaluated policy.

`experiments.train` is the training entry point. `e2e_planner.train_dagger` only holds the parts it shares with the other training modules.

```sh
"$SP" -m experiments.train
for round in 0 1 2 3; do "$SP" -m experiments.screen screen --round "$round"; done
"$SP" -m experiments.screen select
"$SP" -m experiments.adapt collect
"$SP" -m experiments.adapt fit
"$SP" -m experiments.qualify
```

Train new models in a workspace without the 1.0.0 run folders. These commands refuse to add to them or to train on their drives, because the same world numbers mean different worlds now.

A model from 1.0.0 gets distances along the route rounded to 1.97 m, the spacing of the points that version measured from. It learned with that, and with exact distances it stops just past the line. A model trained here gets exact ones. The version saved in the checkpoint decides.

The existing models were trained in 1.0.0. The four DAgger checkpoints used 119 training instances, and each was compared on the same 21 seven-camera development cases. An additional camera-domain candidate used 40 other training instances. Selection between the base and the extra candidate used 28 additional development scenarios. All training and selection world seeds are below 20,000. No test episode is used for selecting weights. Failed episodes must stay in the score.

To compare camera layouts for one model on development worlds:

```sh
model=$("$PY" -c 'import json; print(json.load(open("experiments/run/qualification/selection.json"))["checkpoint"])')
"$SP" -m experiments.evaluate register experiments/run/2.0.0/layouts "$model" --size 4
"$SP" -m experiments.sweep experiments/run/2.0.0/layouts "$model" --jobs 2 --batch-size 5 --record
"$PY" -m experiments.aggregate experiments/run/2.0.0/layouts experiments/run/2.0.0/layouts/report
```

A resumed run verifies the design, source, model and trace digests. The four arms are simulator tracks, one camera, three forward cameras and seven cameras. All camera runs use the same detector and host-motion tracker. The recording study uses full-resolution per-camera detection while the simulation uses a tiled detector input. The simulator clock runs at 20 Hz, detections at 5 Hz and predictions between exposures. Timings are measured separately and do not imply real-time capability.

`experiments.sweep` splits the worlds into groups. Each child process drives all arms of its worlds, so memory stays bounded. It verifies finished traces before it resumes. `experiments.evaluate run` does the same in one process, and its `--case` and `--arm` flags run part of a registered design.

GPU output can vary slightly even at a fixed seed. The comparison checks road geometry, position, target, run completeness and initial-frame luminance. Rain, haze and lighting changes affect only synthetic imagery. These results cannot establish on-road safety.

## Restoring a private kit

A local kit contains the original, retrained and [crossing](CROSSINGS.md) model weights, public detector, a small training cache, registry hashes, the locked scenario designs and the crossing results. Kits made before the crossing study lack its files and still verify and restore. It never contains raw owner logs. It belongs outside the browser's served directory. The SHA-256 file is saved separately. Use a previously recorded trusted checksum. Restore to a new staged directory so that each command either writes a new file or checks identical content.

```sh
source experiments/environment.sh
"$PY" -m experiments.package verify /path/to/kit.zip --sha256 "$EXPECTED"
"$PY" -m experiments.package restore /path/to/kit.zip --sha256 "$EXPECTED"
"$PY" -m experiments.validate_kit /path/to/kit.zip --sha256 "$EXPECTED"
```

The designs in a kit are from simulator 1.0.0, so replay them in a [1.0.0 workspace](#simulator-versions) and do **not** register them again. The validation command tests the kit in a temporary export of that tag, using the existing isolated Python environment and pinned submodules. Model outputs can vary slightly with renderer and platform. A restored input hash protects provenance, not bit-for-bit determinism.

## Additional recorded-path checks

The CPU replay independently checks that the three offline seeds recover the development scores. It also scores the five-point neural forecast directly, separately from the adjusted Scarab path. The residual experiment was motivated by the previously inspected results and is exploratory. Its coefficients, regularization and speed support are determined on the original training and development folds. Its weights are separate from the simulator.

```sh
"$TP" -m experiments.forecast_audit
"$PY" -m experiments.residual fit
"$PY" -m experiments.residual score
"$PY" -m experiments.new_roads register
"$PY" -m experiments.new_roads predict
"$TP" -m experiments.new_roads seal
"$PY" -m experiments.new_roads score
```

The additional-recording roster is the remainder of the downloaded AV2 validation metadata after removing every earlier study, training record and camera recording already present. Reuse the saved roster for a specific replay. The prediction stage streams public image pairs, computes two frozen ONNX models and saves only local inputs and estimates. The next process adds the two neural forecast variants and seals all predictions. A separate process verifies the receipt before using the observed trajectories. Only one anchor per recording contributes to the paired intervals.

## Local viewer and reports

The full viewer requires the original private Drive Lab data bundle with the original recordings and metadata. Browser code is under `openpilot/tools/trajectory_lab/site`. The study keeps images, trajectories and reports outside the repository. Numeric reports are regenerated from the original files and the saved run directory.

```sh
"$PY" -m experiments.report_evidence
"$PY" -m experiments.sectors
"$PY" -m experiments.visual_replay
"$PY" -m experiments.selection_report
"$PY" web/copy_base.py
"$PY" view/packdet.py
"$PY" web/pack_research.py
"$PY" -m web.review
"$PY" -m web.check_viewer
python3 -I -B "$OUT/launch.py" --review
```

Run these from `work/advance`, in this order. `copy_base.py` copies the three recorded studies and writes `data.js`, which includes the recorded road users so that the page can test an imported forecast. `packdet.py` is the only writer of `camera.js`. `pack_research.py` bundles the study reports into `research.js` and names any report that is missing.

The master viewer and its locally served links are restricted to loopback. Use the separate camera-study launcher on macOS for the direct entry point. The optional `--draft` flag on the two viewer commands checks the layout against actual H00 and H01 diagnostic files and explicitly labels them as development results. The normal build requires every registered test trial.

## Outputs and acceptance checks

Use `"$PY" -m experiments.selection_report` for the recorded 1.0.0 selection, which it describes, and `"$PY" -m experiments.audit_release` after generating the complete local viewer. The final audit enforces disjoint seeds, including the crossing study and the image-condition scenes, recounts the crossing results from their episodes, verifies every stored rollout summary and trace against its registration, decodes sample video frames, verifies original hashes and checks the public replay against the passive interface configuration.

The optional private CAN audit defaults to `private/forester` and refuses to save private reports or individual traces under the local site. Local JSON and Markdown files are owner-only and write-once. For one or more already-recorded Sport segments, pass each as a positional argument to `forester.can_audit_cli` in the separate opendbc interpreter. All participating recordings must have consistent passive configuration and firmware evidence. Unsupported recordings are rejected without fallback.

Final aggregation refuses missing, extra or altered trajectories. Timings and descriptive comparisons are specific to the tested Mac, renderer, simulated traffic and video sampling rates.

## Rendering checks

The local runner uses the original renderer and three detector threads. A development-only experiment with scheduled camera buffers is available through `"$SP" -m experiments.verify_render 4 5 0 --ticks 145`. The detector microbenchmark reads previously captured development mosaics when present.

The end-to-end release checks are `"$PY" -m web.check_viewer`, `"$PY" -m experiments.audit_release` and `"$PY" -m experiments.summary` after all of the study reports and trial media are in place. The summary is written to the local viewer's README. It stops if a fixed sentence no longer matches the results.

`results/provenance/checks.json` is a record of one test run on 2026-12-19, written by hand. It predates the crossing and memory tests. No command creates it, and the summary leaves out its sentence when the file is absent. Use `experiments/check.sh` for current results.

## Fast simulation on Linux

`experiments/linux.sh` runs a simulation module on a Linux machine with an NVIDIA GPU. It builds its own environments and updates them when a requirements file changes. It starts one detector for the machine and holds a lock so that jobs cannot overlap. If the detector fails, the job fails with it. The detector log stays in `experiments/run/logs`.

```sh
bash experiments/linux.sh experiments.benchmark run --jobs 12 --part 0 2
```

`e2e_sim/lean.py` removes work that never reaches a camera image. Stock MetaDrive paints road markings into a 2 km square, about 2 GB per world, for a road a few hundred meters long. It also renders every camera on every tick, renders a hidden main window and decodes every texture again for each world. `experiments/workers.py` forks one process per world from a parent that has loaded everything shared. `experiments/detector_server.py` batches detector calls on the GPU in half precision.

The benchmark and the crossing and memory studies use these paths. `experiments.evaluate` keeps the stock renderer and the CPU detector. In 1.0.0 about 0.007% of pixels differed from stock, against 0.0001% between two stock runs. Outcomes matched on 240 of 240 crossing runs and 163 of 166 general runs. The three that differed are borderline scenes that also change between repeats.

## Pedestrians who pause

The [crossing study](CROSSINGS.md) trains and tests a policy for people who stop beside the lane and then step out.

```sh
for round in 0 1 2; do
  bash experiments/linux.sh experiments.crossing_train register --round $round
  bash experiments/linux.sh experiments.crossing_train collect --round $round --jobs 12
  bash experiments/linux.sh experiments.crossing_train fit --round $round
done
```

The first round starts from `camera_adapted.pt` and each later one from the model before it. The three models are saved as `c0.pt`, `c1.pt` and `c2.pt` in `experiments/run/crossing-models`. The learning rate of each round is in `crossing_train.py`.

`c2.pt` was trained and first tested in 1.0.0. Its test, `experiments.crossing_test`, only runs from the tag. The 2.0.0 benchmark has 480 crossings of the same kinds.

## Memory for people out of sight

The [memory study](MEMORY.md) asks whether the driving network needs a memory of people who walk out of view. It needs `c2.pt` and the crossing-training drives from the section above, on the same machine.

```sh
bash experiments/linux.sh experiments.memory_train run --seed 1 --seed 2 --seed 3
c2=experiments/run/crossing-models/c2.pt
models=()
for name in {memory,erased,recall}-{1,2,3}; do models+=(--model experiments/run/memory/models/$name.pt); done
bash experiments/linux.sh experiments.memory_eval run --set hidden --repeats 3 "${models[@]}"
bash experiments/linux.sh experiments.memory_eval run --set crossing --set general "${models[@]}" --model $c2
bash experiments/linux.sh experiments.memory_eval run --set hidden --model $c2
"$SP" -m experiments.memory_eval compare
"$SP" -m experiments.memory_eval publish
```

Each result names its simulator and checkpoint, and a run stops if the folder already holds results from another one. Give a new run its own folder with `--out`. The results recorded on December 22, 2026 are from 1.0.0, so `compare` and `publish` only read them from the tag. The scenes have the same names now, but the walkers cross in other places.

## Repeatability and image conditions

**This is a finished 1.0.0 study. Its commands only run from the tag.** The original study used a fixed factor schedule that coupled rain with left turns. The [separate protocol](CONDITIONS.md) crosses three image effects with two exposure settings on 24 new, direction-balanced templates. It draws no cases from the primary holdout. The instrumented crossing and repeat checks are retrospective examples. None contribute to training, selection or the original score.

```sh
"$SP" -m experiments.rechecks
"$SP" -m experiments.conditions sweep
"$SP" -m experiments.conditions score
```

The sweep needs the original local `protocol.json` under `experiments/run/conditions`. It restores each camera group from a new environment and loads the locked checkpoint. The motion and light conditions, full trial traces and videos remain local.

The completed site includes a timeline of model acceleration and speed, a case-level comparison for each registered input, and examples from all seven families. A separate diagnostic replay shows the pedestrian crossing. During a run, `python -m web.review --primary-only` can display a completed primary study once both original highway cases have been verified. Use the standard publication commands after the remaining reports finish.
