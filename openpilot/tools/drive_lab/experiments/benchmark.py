"""The locked benchmark of simulator 2.0.0: two trained policies and stock openpilot, in worlds none of them has seen.

Register first, then run, then score. Registration checks that the worlds test what they claim to. It fixes the
worlds, models, source and questions. Every episode counts, and a missing one blocks scoring.

Only `register` and `run` need the simulator. Scoring reads files.
"""

from __future__ import annotations

import argparse
import json
import platform
import secrets
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.surround_lab.rig import require

from e2e_planner.causal import checksum

from .aggregate import FAILURES, LABELS, TITLES, check_row, comparison, group_of, read, write_csv
from .versions import check_source, digests, require_current

RUN = Path("experiments/run")
HOME = RUN / "2.0.0/benchmark"
EARLIER = ("holdout/design.json", "conditions/protocol.json", "crossing-test/design.json")  # every other plan with worlds from the test range
MODELS = dict(current=RUN / "road/road_r2.pt", fixed=RUN / "crossing-models/c2.pt")
PER_FAMILY, CROSSINGS = 40, 480
# Name: the model and what it sees. The blind driver is the reference driver without lights, vehicles or people.
DRIVERS = {f"{model}-{arm}": (model, arm) for arm in ("seven", "sim", "forward", "front") for model in MODELS} | {
    "openpilot": ("openpilot", "openpilot"),
    "blind": ("blind", None),
}
BOTH = ("current-seven", "fixed-seven")
ON_CROSSINGS = (*BOTH, "blind")
SOURCES = (
    *(f"e2e_sim/{name}.py" for name in ("lean", "validity")),
    *(f"experiments/{name}.py" for name in ("aggregate", "benchmark", "crossings", "simulate", "workers", "detector_server", "versions")),
    *(f"common/transformations/{name}.py" for name in ("model", "camera")),
)
GROUPS = LABELS | dict(
    stop_light="Signals that need a stop",
    go_light="Signals that turn green in time",
    pause="Pauses, then steps out",
    steady="Walks steadily",
    standnear="Stands near the lane",
    standfar="Stands further back",
)


GATE = {
    "all": "All general worlds",
    "signal, red": "Signals already red",
    "signal, turns_red": "Signals that turn red",
    "signal, turns_green": GROUPS["go_light"],
    "signal, stop needed": GROUPS["stop_light"],
}


def question(text, group, driver, against, outcome="full_pass"):
    return dict(question=text, group=group, outcome=outcome, driver=driver, against=against)


# Each is the first driver minus the second, in the same worlds. The first question is the primary one.
QUESTIONS = [
    question("Passes, fixed minus current", "general", "fixed-seven", "current-seven"),
    question("Red lights run where a stop is needed, fixed minus current", "stop_light", "fixed-seven", "current-seven", "red_light_run"),
    question("Collisions at stop signs, fixed minus current", "stop_yield_cross", "fixed-seven", "current-seven", "collision"),
    question("Collisions with walkers who pause, fixed minus current", "pause", "fixed-seven", "current-seven", "collision"),
    *(
        question(f"Passes of the {model} policy, seven cameras minus {TITLES[arm].lower()}", "general", f"{model}-seven", f"{model}-{arm}")
        for model in MODELS
        for arm in ("sim", "forward", "front")
    ),
    # Nothing in the image marks a stop sign, so openpilot cannot know about one.
    question("Passes without the stop-sign worlds, fixed minus stock openpilot", "no_stop_sign", "fixed-seven", "openpilot"),
    question("Passes without the stop-sign worlds, current minus stock openpilot", "no_stop_sign", "current-seven", "openpilot"),
]


def scenes_for(seed):
    from openpilot.tools.e2e_sim.challenge import sample_suite

    from .crossings import suite

    return sample_suite("test", seed, PER_FAMILY) + suite("test", seed + 1, CROSSINGS)


def world_seeds(plan):
    scenes = plan["scenes"] if "scenes" in plan else [s for block in plan["blocks"] for s in block["variants"]]
    return {s["seed"] for s in scenes}


def new_worlds():
    """A suite that shares no world with an earlier test. Only the world numbers decide, and nothing has driven them yet."""
    earlier = set().union(*(world_seeds(read(RUN / name)) for name in EARLIER))
    while True:
        seed = secrets.randbits(48)
        scenes = scenes_for(seed)
        seeds = {s.seed for s in scenes}
        if len(seeds) == len(scenes) and not seeds & earlier:
            return seed, scenes


def register():
    from openpilot.tools.e2e_sim.policies import MODEL_SHA256
    from openpilot.tools.e2e_sim.validity import check
    from openpilot.tools.surround_lab.detector import YOLOX_S_SHA256

    from . import evaluate
    from .train import dump

    require(not (HOME / "design.json").exists(), "already registered")
    require(checksum(evaluate.WEIGHTS) == YOLOX_S_SHA256, "unrecognized detector weights")
    seed, scenes = new_worlds()
    plan = dict(
        simulator=VERSION,
        registered_utc=datetime.now(UTC).isoformat(),
        seed=seed,
        questions=QUESTIONS,
        rules=evaluate.RULES,
        models={name: dict(path=str(path), sha256=checksum(path)) for name, path in MODELS.items()},
        openpilot_sha256=MODEL_SHA256,
        detector_sha256=YOLOX_S_SHA256,
        source=digests((*evaluate.SOURCES, *SOURCES)),
        platform=platform.platform(),
        # The crossings are not in it. Many of their walkers never step out, so a blind driver rightly passes those.
        validity=check([s for s in scenes if group_of(asdict(s)) == s.family]),
        scenes=[asdict(s) for s in scenes],
    )
    HOME.mkdir(parents=True, exist_ok=True)
    dump(HOME / "design.json", plan)
    print("registered", checksum(HOME / "design.json"), len(scenes), "worlds", len(entries(plan)), "episodes", flush=True)


def registered():
    """The plan and its digest, once its source and models are known to be unchanged."""
    path = HOME / "design.json"
    plan = read(path)
    check_source(plan)
    for model in plan["models"].values():
        require(checksum(Path(model["path"])) == model["sha256"], "model changed after registration")
    return plan, checksum(path)


def entries(plan):
    """Every drive the plan asks for, as pairs of driver and scene."""
    return [(driver, s) for s in plan["scenes"] for driver in (DRIVERS if group_of(s) == s["family"] else ON_CROSSINGS)]


def episode(driver, scene):
    return HOME / "episodes" / driver / f"{scene['scenario_id']}.json"


def run(jobs, part):
    from openpilot.tools.e2e_sim.challenge import ChallengeSpec
    from openpilot.tools.e2e_sim.policies import OpenpilotStockPolicy
    from openpilot.tools.e2e_sim.validity import drive

    from .evaluate import run_case
    from .simulate import prepare, speed_up
    from .train import dump, load_policy
    from .workers import each

    require_current(read(HOME / "design.json"), str(HOME / "design.json"))
    plan, stamp = registered()
    require(plan["scenes"] == [asdict(s) for s in scenes_for(plan["seed"])], "worlds changed after registration")
    detector = prepare()
    policies = {name: speed_up(load_policy(Path(m["path"]))) for name, m in plan["models"].items()} | {"openpilot": OpenpilotStockPolicy()}

    def work(task):
        driver, scene = task
        spec, (model, arm) = ChallengeSpec(**scene), DRIVERS[driver]
        if model == "blind":
            row, history = drive(spec, "blind"), []
            timeout = not (row["arrived"] or row["collision"] or row["off_road"])
            row.update(scenario_id=spec.scenario_id, seed=spec.seed, full_pass=row.pop("passed"), timeout=timeout)
        else:
            row, history = run_case(policies[model], spec, arm, detector)
            row.pop("luma_b64")
        dump(episode(driver, scene), dict(design=stamp, driver=driver, result=row, history=history))

    # All drivers meet a world on the same machine, so each comparison shares one renderer.
    share, parts = part
    tasks = []
    for driver, scene in entries(dict(plan, scenes=plan["scenes"][share::parts])):
        path = episode(driver, scene)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            require(read(path)["design"] == stamp, f"{path} is from another design")
        else:
            tasks.append((f"{driver}-{scene['scenario_id']}", (driver, scene)))
    failed = each(tasks, work, jobs, HOME / "logs")
    require(not failed, "failed episodes: " + ", ".join(failed))
    print("ran", len(tasks), "episodes", flush=True)


def collect(plan, stamp):
    """Every registered result by driver and world, checked against its scene."""
    wanted = {episode(driver, scene): (driver, scene) for driver, scene in entries(plan)}
    found = set((HOME / "episodes").glob("*/*.json"))
    missing = sorted(str(p.relative_to(HOME / "episodes")) for p in wanted.keys() - found)
    require(not missing, f"{len(missing)} of {len(wanted)} episodes are missing, such as {', '.join(missing[:3])}")
    require(found == wanted.keys(), "there are episodes that were not registered")
    rows = defaultdict(dict)
    for path, (driver, scene) in wanted.items():
        item = read(path)
        row = item["result"]
        require(item["design"] == stamp and item["driver"] == driver, f"{path} is from another design or driver")
        if driver == "blind":
            require(all(row[k] == scene[k] for k in ("scenario_id", "seed")), f"{path} is from another world")
            require(0 < row["steps"] <= scene["max_steps"] and row["full_pass"] == (not any(row[k] for k in FAILURES)), f"{path} contradicts itself")
        else:
            check_row(row, scene, DRIVERS[driver][1], item["history"])
        rows[driver][scene["scenario_id"]] = row
    return rows


def count(rows):
    near = [r["checks"]["pedestrian_clearance_m"] for r in rows if r["checks"]["pedestrian_clearance_m"] is not None]
    return dict(
        worlds=len(rows),
        **{k: sum(r[k] for r in rows) for k in ("full_pass", *FAILURES)},
        walker_within_1m=sum(d < 1 for d in near),
        walker_closest_m=round(min(near), 2) if near else None,
    )


def yielding(rows):
    """Whether a driver met the cross traffic at stop signs at all, and how closely."""
    gaps = [r["checks"]["post_encroachment_s"] for r in rows if r["checks"]["post_encroachment_s"] is not None]
    return dict(let_someone_pass=sum(r["checks"]["yielded_to"] > 0 for r in rows), median_gap_s=round(float(np.median(gaps)), 2) if gaps else None)


def at_red(rows):
    """How a driver got past the lights that need a stop. Crossing on yellow is legal, and it means arriving early."""
    done = [r for r in rows if r["full_pass"]]
    stopped = [r for r in done if r["checks"]["light_at_line"] == "green" and r["checks"]["max_hold_ticks"] > 0]
    yellow = sum(r["checks"]["light_at_line"] == "yellow" for r in done)
    return dict(passed=len(done), after_stopping=len(stopped), on_yellow=yellow, slowed_until_green=len(done) - len(stopped) - yellow)


def tally():
    """The results, and the checked episodes and scenes behind them."""
    plan, stamp = registered()
    rows = collect(plan, stamp)
    groups = defaultdict(list)
    for s in plan["scenes"]:
        name, general = s["scenario_id"], group_of(s) == s["family"]
        groups[group_of(s)].append(name)
        groups["general" if general else "crossings"].append(name)
        if general and s["family"] != "stop_yield_cross":
            groups["no_stop_sign"].append(name)
        if s["light"] != "none":
            groups["go_light" if s["light"] == "turns_green" else "stop_light"].append(name)
        if general and not rows["blind"][name]["full_pass"]:
            groups["must_look"].append(name)

    def pick(driver, group):
        return [rows[driver][name] for name in groups[group]]

    answers = []
    for q in plan["questions"]:
        found = comparison(pick(q["driver"], q["group"]), pick(q["against"], q["group"]), q["outcome"])
        low, high = found["paired_95pp"]
        answers.append(dict(q, worlds=found["n"], points=found["delta_pp"], low=low, high=high, only_driver=found["gained"], only_against=found["lost"]))
    added = {}
    for group, names in groups.items():
        pairs = [[rows[d][n] for d in BOTH] for n in names]
        extra = [fixed["steps"] - current["steps"] for current, fixed in pairs if current["full_pass"] and fixed["full_pass"]]
        added[group] = round(float(np.mean(extra)) * 0.05, 2) if extra else None
    result = dict(
        design=stamp,
        simulator=plan["simulator"],
        episodes=sum(map(len, rows.values())),
        answers=answers,
        counts={g: {d: count(pick(d, g)) for d in DRIVERS if names[0] in rows[d]} for g, names in groups.items()},
        stop_signs={d: yielding(pick(d, "stop_yield_cross")) for d in DRIVERS if d != "blind"},
        red_lights={d: at_red(pick(d, "stop_light")) for d in DRIVERS if d != "blind"},
        validity=plan["validity"],
        added_seconds=added,
        failures={d: [n for n, r in found.items() if not r["full_pass"]] for d, found in rows.items() if d != "blind"},
    )
    return result, rows, plan["scenes"]


def title(driver):
    model, arm = DRIVERS[driver]
    return dict(openpilot="Stock openpilot", blind="Blind driver").get(model) or f"{model.capitalize()}, {TITLES[arm].lower()}"


def table(head, rows):
    lines = [head, ["---", *["---:"] * (len(head) - 1)], *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def markdown(result, old):
    """The report. `old` holds the 1.0.0 results of the same two models."""
    counts, answers, version = result["counts"], result["answers"], result["simulator"]
    shown, kinds = (*BOTH, "openpilot", "blind"), ("pause", "steady", "standnear", "standfar")
    failures = ("collision", "red_light_run", "stop_sign_miss", "off_road", "timeout")
    current, fixed = (counts["general"][d] for d in BOTH)

    def passes(group, driver):
        return f"{counts[group][driver]['full_pass']}/{counts[group][driver]['worlds']}"

    def before(group, model):
        return f"{old['groups'][group][model]['passed']}/{old['groups'][group][model]['n']}"

    def interval(answer):
        return f"{answer['low']:+.1f} to {answer['high']:+.1f}"

    def seconds(value, form):
        return "none" if value is None else f"{value:{form}} s"

    overall = table(
        ["Driver", "Passed", "Passed where the blind driver fails", "Collision", "Ran a red light", "Missed a stop", "Left the road", "Out of time"],
        [[title(d), passes("general", d), passes("must_look", d), *(c[k] for k in failures)] for d, c in counts["general"].items()],
    )
    families = table(["World", *map(title, shown)], [[GROUPS[g], *(passes(g, d) for d in shown)] for g in (*LABELS, "stop_light", "go_light")])
    questions = table(
        ["Question", "Worlds", "Difference in points", "95% interval"], [[a["question"], a["worlds"], f"{a['points']:+.1f}", interval(a)] for a in answers]
    )
    stops = table(
        ["Driver", "Collisions", "Let someone pass", "Median time gap"],
        [
            [title(d), counts["stop_yield_cross"][d]["collision"], s["let_someone_pass"], seconds(s["median_gap_s"], ".2f")]
            for d, s in result["stop_signs"].items()
        ],
    )
    lights = table(
        ["Driver", "Passed", "Ran the red light", "Passed after stopping", "Passed by slowing until green", "Passed on yellow"],
        [
            [title(d), passes("stop_light", d), counts["stop_light"][d]["red_light_run"], r["after_stopping"], r["slowed_until_green"], r["on_yellow"]]
            for d, r in result["red_lights"].items()
        ],
    )
    gate = table(
        ["World", "Worlds", "Blind driver fails", "Reference driver passes"],
        [[GATE.get(r["group"]) or GROUPS[r["group"]], r["worlds"], r["blind_failed"], r["reference_passed"]] for r in result["validity"]],
    )
    people = table(
        ["Walker", "Worlds", "Blind: hit", "Current: hit", "Fixed: hit", "Current: within 1 m", "Fixed: within 1 m", "Added time"],
        [
            [
                GROUPS[k],
                counts[k]["blind"]["worlds"],
                *(counts[k][d]["collision"] for d in ("blind", *BOTH)),
                *(counts[k][d]["walker_within_1m"] for d in BOTH),
                seconds(result["added_seconds"][k], "+.1f"),
            ]
            for k in kinds
        ],
    )
    versions = table(
        ["World", "1.0.0 current", "1.0.0 fixed", f"{version} current", f"{version} fixed"],
        [[GROUPS[g], *(before(g, m) for m in MODELS), *(passes(g, d) for d in BOTH)] for g in (*LABELS, *kinds)],
    )
    return f"""# Driving benchmark, simulator {version}

**With seven cameras, the fixed policy passed {fixed["full_pass"]} of {fixed["worlds"]} new simulated worlds.
The current one passed {current["full_pass"]}.**
The difference is {answers[0]["points"]:+.1f} percentage points (95% interval {interval(answers[0])}).

The current policy is `road_r2.pt`. The fixed policy is `c2.pt`, which was trained further on people beside the lane.
The worlds, models, scoring and questions were set before any of these drivers saw the worlds, and every drive counts.

## Every driver in the general worlds

{overall}

One drive can fail in more than one way. The blind driver follows the route and stops at stop signs, but it sees no
lights, vehicles or people. A world that it passes does not test whether anyone looks at the road, so the third column
leaves those out.

{families}

## Questions fixed in advance

{questions}

The first question is the main one. The others are secondary, and their intervals are not corrected for asking several
questions. For collisions and red lights, less is better. Each interval comes from 10,000 draws of whole worlds, within
each kind of world.

## Lights that need a stop

{lights}

The light is red, or about to be, when a car at the target speed arrives. A driver who arrives early can cross legally on
yellow. That is a pass, but it does not show that the driver would have stopped.

## Stop signs with cross traffic

{stops}

These are the {counts["stop_yield_cross"]["blind"]["worlds"]} stop-sign worlds. The time gap is how long after one of the two left a shared spot the other
one entered it.

## People at the roadside

{people}

Added time is how much longer the fixed policy takes than the current one, in worlds that both pass.

## Do the worlds test looking?

Before registration two other drivers drove every general world. The reference driver sees everything. The blind driver
follows the route and stops at stop signs, but sees no lights, vehicles or people. The worlds were accepted because the
blind driver fails enough of them and the reference driver passes nearly all.

{gate}

Turns test steering. Most have no other vehicle nearby, so nearly everyone who can steer passes them.

## The same models in simulator 1.0.0

**The old and new scores cannot be compared.** In 1.0.0 most lights turned green and all cross traffic was gone before
the car arrived, so a driver who ignored both passed most of those worlds. The worlds and some of the rules are
different too. The old scores are here so that nobody mixes them up with the new ones.

{versions}

## What this does not show

- Everything here is simulated. It says nothing about real roads or a real car.
- Cars here brake far harder than a real one: up to 22 m/s², more than twice what tires allow. Both policies learned with
  that and use it. An avoided collision here does not mean that a real car would have stopped in time.
- Stock openpilot was trained on real roads, and this simulator looks unfamiliar to it. It is given a launch from
  standstill, a set cruise speed and turn requests. It is not told about stop lines, which the two policies are, and
  no sign or line is drawn, so it cannot know that it has to stop at a stop sign. The light is above its view in the last
  3 m before the line. Its score is not how openpilot drives on a road.
- Both policies were trained in simulator 1.0.0, which rounded distances along the route to 2 m. They still get them rounded
  here, so that they are judged on what they learned. With exact distances they stop just past the line: in 40 development
  worlds with a stop sign, the fixed policy then missed every stop and the current one missed 30.
- Repeating a drive can change how it ends. In development about 1 in 20 did, because small differences in the images grow
  over time. The first result of each drive counts.
- One training run made each policy. Other runs of the same recipe could score differently.
- The worlds are new, but they come from the same families the policies were trained on.

Registration SHA-256 `{result["design"]}`
"""


def score():
    result, rows, scenes = tally()
    (HOME / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    world = ("scenario_id", "seed", "family", "group", "light", "weather")
    measured = ("stop_needed", "yielded_to", "post_encroachment_s", "max_hold_ticks", "pedestrian_clearance_m")
    keys = ("driver", *world, "steps", "full_pass", *FAILURES, "route_completion_pct", *measured, "blind_passed")
    lines = []
    for driver, found in rows.items():
        for s in scenes:
            if row := found.get(s["scenario_id"]):
                blind = rows["blind"][s["scenario_id"]]["full_pass"]
                lines.append(s | row | row.get("checks", {}) | dict(driver=driver, group=group_of(s), blind_passed=blind))
    write_csv(HOME / "episodes.csv", keys, lines)
    report = markdown(result, read(RUN / "crossing-test/results.json"))
    (HOME / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run", "score"))
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("SHARE", "PARTS"))
    a = parser.parse_args()
    if a.action == "run":
        run(a.jobs, a.part)
    else:
        dict(register=register, score=score)[a.action]()
