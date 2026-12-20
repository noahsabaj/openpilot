# Drive Lab

This is an offline research workspace for camera perception, recorded forecasts, MetaDrive closed-loop evaluation and passive U.S. 2023 Forester Sport log analysis. It has no on-road installer. The programs in this folder do not publish vehicle commands. The simulated actions have no hardware interface.

## Recreate the workspace

Use Python 3.12 on an Apple Silicon Mac with an active graphics session. The pinned MetaDrive environment renders offscreen. The library versions record the test machine. The computer vision, learning, simulation and vehicle decoders have separate dependencies.

From a new directory, keep the names in this example so scripts can find their siblings. The only files staged beside the checkout are reviewed source files. The staging helper refuses to overwrite different files.

```sh
mkdir -p work/advance
cd work/advance
git clone --branch research/offline-trajectory-lab https://github.com/noahsabaj/openpilot.git openpilot
git clone --branch research/forester-2023-safety https://github.com/noahsabaj/opendbc.git opendbc-forester
git -C opendbc-forester checkout --detach bdc8cc1be95b5cc27cca00dd881320cccdd83b34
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

The second check also verifies the 125 sealed camera inputs and runs a counterfactual motion test. It requires the restored data. The test changes every future trajectory twice in memory and compares all non-outcome shadow fields. The passive tests include damaged data, duplicate vehicle records, invalid clocks, unsupported firmware, disabled transport, redaction and write-once file permissions. The two full-corpus fixture tests are optional when the public cache is absent.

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

C, E and S are previously inspected regression sets. Their predictions and seals stay intact. The current speed input uses only the preceding half-second of AV2 poses or the most recent valid C state. The upper and narrow images both end at the decision frame. Future positions are supervision or evaluation targets. The offline report describes a learned correction to a Scarab path. The simulator uses separate neural control heads.

Use a fresh workspace for a new training run. Re-running training can replace the working copies of the new checkpoints. The preserved historical weights use different names.

```sh
"$PY" -m experiments.receipts
"$PY" -m e2e_planner.causal
"$TP" -m e2e_planner.train_offline
"$PY" -m shadow_lab.ring_replay
"$TP" -m shadow_lab.shadow_logger
"$PY" -m shadow_lab.mine_failures
"$TP" -m experiments.verify_causal
```

The data dependencies are the original sealed inputs in `bench/task`, `study/task` and `study/signals/task`, the corresponding selection and result files, AV2 poses, `study/probe/test_features.npz`, `study/probe/test_meta.json`, `study/probe_v2/train_v2.npz`, its metadata, and `study/probe_v2/test_rgb.npz`. The archived extraction scripts are `study/probe_extract.py` and `study/extract_v2.py`. Some of those programs download public research data. Shadow camera analysis uses 20 existing windows under `study/conflict_rings`. Other clips have missing camera coverage. No zero-alert outcome is imputed.

## Camera analysis

The detector expects [YOLOX-S ONNX](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) at `view/detection/yolox_s.onnx`. It checks SHA-256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`. The full camera replay uses the AV2 rig calibration, detections, timestamps and host poses. Object labels only enter scoring. Every available group uses the most recent host pose by its last exposure.

The 20 held-out recordings are disjoint from development camera clips, the earlier road studies and the training cache. Both temporal and sparse views refer to the same recordings. The former have 25 adjacent exposures per camera. Sparse samples are used for geometry only. To reconstruct the new input lists from the original AV2 metadata cache, run `holdout_extra.py` then `holdout_temporal.py` in `study`. The scripts download the selected public camera images. The following examples assume compiled msgq bindings for the isolated VisionIPC path.

```sh
"$PY" -m openpilot.tools.surround_lab.ring_study study/rings_extra/sample.json study/raw view/detection/yolox_s.onnx study/ring_extra_results --threads 2
"$PY" -m openpilot.tools.surround_lab.ring_study study/rings_continuous/sample.json study/raw view/detection/yolox_s.onnx study/ring_continuous_results --threads 2
"$PY" -m experiments.depth_bench dev
"$PY" -m experiments.depth_bench freeze
"$PY" -m experiments.depth_bench test
```

Freezing locks the estimator and scorer source hashes. The test refuses to overwrite existing results. For a replay, choose a fresh `--folder` for the three commands. Published percentages include eligible label recall and the matched fraction of predictions because the reference labels are filtered by range, class and lidar support.

## Closed-loop experiments

The original `eval25` seeds are development regressions. `experiments.highway` changes only the coordinate encoding with the earlier weights. The new planner uses projected distance along the route, signed offset, filtered velocity, crossing risk, class and measurement uncertainty. The simulator supports seven fixed cameras. Every arm has the same forward image, an upper crop, odometry, navigation geometry, legal-stop metadata and speed target interface. Camera arms raise if they read simulator actor positions. Ground-truth signals and availability are used for training supervision or scoring. No oracle drives the evaluated policy.

```sh
"$SP" -m experiments.train
for round in 0 1 2 3; do "$SP" -m experiments.screen screen --round "$round"; done
"$SP" -m experiments.screen select
"$SP" -m experiments.adapt collect
"$SP" -m experiments.adapt fit
"$SP" -m experiments.qualify
```

The four DAgger checkpoints use 119 training instances. Each is compared on the same 21 seven-camera development cases. The two well-known highway cases are diagnostics only. An additional camera-domain candidate uses 40 other training instances. Selection between the base and the extra candidate uses 28 additional development scenarios. All training and selection world seeds are below 20,000.

Lock the selected checkpoint before sampling test cases. A new design receives a fresh seed. Copy an existing design and keep its hashes intact to reproduce a specific benchmark. No test episode is used for selecting weights. Failed episodes must stay in the score.

```sh
model=$("$PY" -c 'import json; print(json.load(open("experiments/run/qualification/selection.json"))["checkpoint"])')
"$SP" -m experiments.evaluate register experiments/run/holdout "$model" --split test --size 20
"$SP" -m experiments.evaluate run experiments/run/holdout "$model" --record
"$PY" -m experiments.aggregate experiments/run/holdout "$R/sim/holdout"
```

A resumed run verifies the design, source, model and trace digests. The four arms are simulator tracks, one camera, three forward cameras and seven cameras. The primary comparison is seven cameras versus simulator tracks. The secondary comparisons vary camera coverage. All camera runs use the same detector and host-motion tracker. The recording study uses full-resolution per-camera detection while the simulation uses a tiled detector input. The simulator clock runs at 20 Hz, detections at 5 Hz and predictions between exposures. Timings are measured separately and do not imply real-time capability.

For the original 25 scenarios use a different run directory and register with `--split legacy --arm sim --arm seven`. Concrete results belong to a specific checkpoint, design and renderer. GPU output can vary slightly even at a fixed seed. The comparison checks road geometry, position, target, run completeness and initial-frame luminance. Rain, haze and lighting changes affect only synthetic imagery. These results cannot establish on-road safety.

## Restoring a private kit

A local kit contains the original and retrained model weights, public detector, a small training cache, registry hashes and the locked scenario designs. It never contains raw owner logs. It belongs outside the browser's served directory. The SHA-256 file is saved separately. Use a previously recorded trusted checksum. Restore to a new staged directory so that each command either writes a new file or checks identical content.

```sh
source experiments/environment.sh
"$PY" -m experiments.package verify /path/to/kit.zip --sha256 "$EXPECTED"
"$PY" -m experiments.package restore /path/to/kit.zip --sha256 "$EXPECTED"
"$PY" -m experiments.validate_kit /path/to/kit.zip --sha256 "$EXPECTED"
```

For a replay from the complete kit, use the saved qualification choice and run the two `experiments.evaluate run` and `experiments.aggregate` commands above. Do **not** re-register the restored designs. The validation command tests the kit in a temporary Git export using the existing isolated Python environment and pinned submodules. Model outputs can vary slightly with renderer and platform. A restored input hash protects provenance, not bit-for-bit determinism.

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
"$PY" web/pack_research.py
"$PY" -m web.review
"$PY" -m web.check_viewer
python3 -I -B "$OUT/launch.py" --review
```

The master viewer and its locally served links are restricted to loopback. Use the separate camera-study launcher on macOS for the direct entry point. The optional `--draft` flag on the two viewer commands checks the layout against actual H00 and H01 diagnostic files and explicitly labels them as development results. The normal build requires every registered test trial.

## Outputs and acceptance checks

Use `"$PY" -m experiments.selection_report` after checkpoint selection and `"$PY" -m experiments.audit_release` after generating the complete local viewer. The final audit enforces disjoint seeds, verifies every stored rollout summary and trace against its registration, decodes sample video frames, verifies original hashes and checks the public replay against the passive interface configuration.

The optional private CAN audit defaults to `private/forester` and refuses to save private reports or individual traces under the local site. Local JSON and Markdown files are owner-only and write-once. For one or more already-recorded Sport segments, pass each as a positional argument to `forester.can_audit_cli` in the separate opendbc interpreter. All participating recordings must have consistent passive configuration and firmware evidence. Unsupported recordings are rejected without fallback.

The synthetic trial runner can resume using the original folder and exact model hash. The optional `--case` and `--arm` flags run subsets of the already registered design. Final aggregation refuses missing, extra or altered trajectories. Timings and descriptive comparisons are specific to the tested Mac, renderer, simulated traffic and video sampling rates.

## Running in batches

For a long local replay, replace the single test runner command with the following command. It partitions the registered roster into disjoint groups. Each child handles all comparison arms of its assigned scenarios. It verifies completed traces before resuming, never changes a score, and requires the full roster for the final aggregate.

```sh
"$SP" -m experiments.sweep experiments/run/holdout "$model" --jobs 2 --batch-size 5 --record
```

The four-arm study uses the original renderer and three detector threads. A development-only experiment with scheduled camera buffers is available through `"$SP" -m experiments.verify_render 4 5 0 --ticks 145`. This optional timing experiment does not change the registered evaluation. The detector microbenchmark reads previously captured development mosaics when present.

The end-to-end release checks are `"$PY" -m web.check_viewer`, `"$PY" -m experiments.audit_release` and `"$PY" -m experiments.summary` after all of the study reports and trial media are in place. The summary is written to the local viewer's README.

## Repeatability and image conditions

The original study used a fixed factor schedule that coupled rain with left turns. The [separate protocol](CONDITIONS.md) crosses three image effects with two exposure settings on 24 new, direction-balanced templates. It draws no cases from the primary holdout. The instrumented crossing and repeat checks are retrospective examples. None contribute to training, selection or the original score.

```sh
source experiments/environment.sh
"$SP" -m experiments.rechecks
"$SP" -m experiments.conditions register
"$SP" -m experiments.conditions sweep
"$SP" -m experiments.conditions score
```

Registration uses a fresh seed and refuses to replace the current protocol. To reproduce the recorded follow-up, place its original local `protocol.json` under `experiments/run/conditions` instead of registering again. The independent sweep restores each camera group from a new environment and loads the locked checkpoint. The motion and light conditions, full trial traces and videos remain local.

The completed site includes a timeline of model acceleration and speed, a case-level comparison for each registered input, and examples from all seven families. A separate diagnostic replay shows the pedestrian crossing. During a run, `python -m web.review --primary-only` can display a completed primary study once both original highway cases have been verified. Use the standard publication commands after the remaining reports finish.
