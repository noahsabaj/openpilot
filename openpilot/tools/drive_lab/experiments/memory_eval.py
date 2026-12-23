"""Score drivers with and without memory on development scenes. Several models share one set of simulator workers."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.e2e_sim.challenge import sample_suite
from openpilot.tools.surround_lab.rig import require

from e2e_planner.causal import checksum

from . import evaluate, hidden
from .aggregate import kind_of
from .crossings import suite
from .memory_model import is_memory_checkpoint, policy
from .memory_train import HOME, spec_from
from .train import dump
from .versions import require_current

HIDDEN_SEED, CROSSING_SEED, GENERAL_SEED = 318840, 551203, 774411
BESIDE_M = (-20.0, 5.0)  # from the walker's line: the stretch where a driver slows for the parked vehicle
SLOWED_MPS = 4.5


def development(name):
    """Development worlds."""
    if name == "hidden":
        return hidden.suite("dev", HIDDEN_SEED, 180)
    if name == "crossing":
        return suite("dev", CROSSING_SEED, 120)
    return sample_suite("dev", GENERAL_SEED, 12)


def run(models, names, repeats, out, jobs, part):
    digests = {path.stem: checksum(path) for path in models}
    require(len(digests) == len(models), "two models have the same file name")

    from .simulate import prepare, speed_up
    from .workers import each

    detector = prepare()
    hidden.install()
    drivers = {}
    for path in models:
        drivers[path.stem] = policy(path)
        if not is_memory_checkpoint(path):
            speed_up(drivers[path.stem])
    share, parts = part

    def work(task):
        model, name, spec, k = task
        row, trace = evaluate.run_case(drivers[model], spec, "seven", detector)
        row.pop("luma_b64")
        world = hidden.HiddenWorld.latest
        row.update(speed_at_line=world.speed_at_line, confirmed_before_hiding=int(world.confirmed_before_hiding), repeat=k)
        item = dict(simulator=VERSION, model=model, checkpoint_sha256=digests[model], set=name, result=row, history=trace)
        dump(out / f"{model}_{name}_{spec.scenario_id}_{k}.json", item)

    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for name in names:
        for spec in development(name)[share::parts]:
            spec = spec_from(asdict(spec))
            for k in range(repeats):
                for model in drivers:  # every model meets a world on the same machine
                    done = out / f"{model}_{name}_{spec.scenario_id}_{k}.json"
                    if done.exists():
                        item = json.loads(done.read_text())
                        require_current(item, str(done))
                        require(item["checkpoint_sha256"] == digests[model], f"{done} is from another {model}")
                    else:
                        tasks.append((done.stem, (model, name, spec, k)))
    failed = each(tasks, work, jobs, out / "logs")
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))
    print("ran", len(tasks), "episodes", flush=True)


def results(out):
    """Every recorded episode. They must come from this simulator, and all under one model name from one checkpoint."""
    digests = {}
    for path in sorted(out.glob("*.json")):
        item = json.loads(path.read_text())
        require_current(item, str(path))  # the scenes that `tally` looks up are those of this version
        digest = item["checkpoint_sha256"]
        require(digests.setdefault(item["model"], digest) == digest, f"{path} is from another checkpoint than the other {item['model']} results")
        yield item


def report(out):
    table = defaultdict(list)
    for item in results(out):
        kind = kind_of(item["result"]["scenario_id"]) if item["set"] != "general" else "all"
        table[item["set"], kind, item["model"]].append(item)
    for (name, kind, model), items in sorted(table.items()):
        rows = [i["result"] for i in items]
        dark = [s for i in items if i["result"]["family"] != "signal_intersection" for s in i["history"] if s[8] == "none"]
        speeds = [r["speed_at_line"] for r in rows if r["speed_at_line"] is not None]
        near = [r["checks"]["pedestrian_clearance_m"] for r in rows if r["checks"].get("pedestrian_clearance_m") is not None]
        by_scene = defaultdict(list)
        for r in rows:
            by_scene[r["scenario_id"]].append(r["full_pass"])
        unsettled = sum(0 < sum(v) < len(v) for v in by_scene.values())
        parts = [
            f"{name:9s} {kind:10s} {model:12s} pass {sum(r['full_pass'] for r in rows):4d}/{len(rows):<4d} hit {sum(r['collision'] for r in rows):3d}",
            f"stuck {sum(r['timeout'] for r in rows):2d}",
            f"under 1 m {sum(c < 1 for c in near):3d}",
            f"seconds {np.mean([r['steps'] for r in rows if r['full_pass']] or [np.nan]) * 0.05:5.1f}",
            f"speed at line {np.mean(speeds or [np.nan]):4.1f}",
            f"false light {100 * np.mean([s[9] in ('nn_red', 'nn_yellow') for s in dark] or [np.nan]):4.1f}%",
            f"unsettled {unsettled}/{len(by_scene)}",
        ]
        if kind in ("emerge", "gone"):
            parts.append(f"seen before hiding {sum(r['confirmed_before_hiding'] > 0 for r in rows)}/{len(rows)}")
        print("  ".join(parts))


def tally(out):
    """One row of counts per model and kind of scene. Hits and failures are per pass over the scenes, so repeats do not inflate them."""
    groups = defaultdict(list)
    lines = {s.scenario_id: s.line_s for s in development("hidden")}
    for item in results(out):
        row, name = item["result"], item["set"]
        kind = kind_of(row["scenario_id"]) if name == "hidden" else name
        dark = [s[9] in ("nn_red", "nn_yellow") for s in item["history"] if s[8] == "none"] if row["family"] != "signal_intersection" else []
        record = dict(row, false_light=sum(dark), dark=len(dark))
        if kind == "empty":
            line = lines[row["scenario_id"]]
            record["slowest_beside"] = min((h[1] for h in item["history"] if BESIDE_M[0] <= h[2] - line <= BESIDE_M[1]), default=None)
        groups[item["model"], kind].append(record)
        if kind == "emerge" and row["confirmed_before_hiding"] > 0:
            groups[item["model"], "emerge seen"].append(record)
    table = {}
    for key, rows in groups.items():
        passes = len({r["repeat"] for r in rows})
        scenes = defaultdict(list)
        for r in rows:
            scenes[r["scenario_id"]].append(r["full_pass"])
        table[key] = dict(
            scenes=len(scenes),
            hits=sum(r["collision"] for r in rows) / passes,
            stuck=sum(r["timeout"] for r in rows) / passes,
            failures=sum(not r["full_pass"] for r in rows) / passes,
            seconds=float(np.mean([r["steps"] for r in rows if r["full_pass"]] or [np.nan])) * 0.05,
            false_light=100 * sum(r["false_light"] for r in rows) / max(1, sum(r["dark"] for r in rows)),
            unsettled=100 * sum(0 < sum(v) < len(v) for v in scenes.values()) / len(scenes) if passes > 1 else float("nan"),
        )
        if key[1] == "empty":
            slowest = np.array([r["slowest_beside"] for r in rows if r["slowest_beside"] is not None] or [np.nan])
            table[key].update(
                slowest_mean=float(slowest.mean()), slowest_median=float(np.median(slowest)), not_slowed=100 * float((slowest > SLOWED_MPS).mean()),
            )
    return table


def publish(out, path):
    """Rewrite the rows of the published memory results from the same episodes. The recorded model digests stay as they are."""
    data = json.loads(path.read_text())
    require_current(data, str(path))
    for item in results(out):
        require(item["checkpoint_sha256"] == data["models"].get(item["model"]), f"{item['model']} is not the published checkpoint")
    rows = [
        dict(model=model, scenes_of=kind, **{k: None if isinstance(v, float) and np.isnan(v) else v for k, v in row.items()})
        for (model, kind), row in sorted(tally(out).items())
    ]
    require([(r["model"], r["scenes_of"]) for r in rows] == [(r["model"], r["scenes_of"]) for r in data["rows"]], "different models or scenes")
    dump(path, dict(data, rows=rows))


def compare(out):
    """The nine predictions of MEMORY.md, in order."""
    table = tally(out)
    seeds = sorted({m.split("-")[1] for m, _ in table if "-" in m})

    def each_seed(arm, kind, value):
        return [table[f"{arm}-{s}", kind][value] for s in seeds]

    def line(number, passed, text, **values):
        shown = "  ".join(f"{k} {np.mean(v):.2f} {[round(x, 2) for x in v]}" for k, v in values.items())
        print(f"{number}  {'yes' if passed else 'NO ':3s} {text}: {shown}")

    def fewer(number, arm):
        a, b = each_seed(arm, "emerge", "hits"), each_seed("erased", "emerge", "hits")
        passed = np.mean(a) <= 0.5 * np.mean(b) and all(x < y for x, y in zip(a, b, strict=True))
        line(number, passed, "emerge hits at most half, and fewer in every pair", **{arm: a, "erased": b})

    def close(number, arm):
        for kind in ("crossing", "general"):
            a, b = each_seed(arm, kind, "failures"), each_seed("erased", kind, "failures")
            line(number, abs(np.mean(a) - np.mean(b)) <= 2, f"{kind} failures within two", **{arm: a, "erased": b})

    print("seeds", *seeds)
    fewer(1, "memory")
    a, b = each_seed("memory", "empty", "seconds"), each_seed("erased", "empty", "seconds")
    line(2, np.mean(a) - np.mean(b) <= 0.5, "empty no more than 0.5 s slower", memory=a, erased=b)
    close(3, "memory")
    kinds = sorted({k for _, k in table if k != "emerge seen"})
    a, b = ([float(np.mean([table[f"{arm}-{s}", k]["false_light"] for k in kinds])) for s in seeds] for arm in ("memory", "erased"))
    line(4, np.mean(a) < np.mean(b), "fewer false lights, % of samples", memory=a, erased=b)
    a, b = each_seed("memory", "emerge", "unsettled"), each_seed("erased", "emerge", "unsettled")
    line(5, np.mean(a) < np.mean(b), "emerge outcome changes between repeats less often, % of scenes", memory=a, erased=b)
    fewer(6, "recall")
    a, b = each_seed("recall", "emerge", "hits"), each_seed("memory", "emerge", "hits")
    line(7, np.mean(a) <= np.mean(b), "emerge hits no more than memory", recall=a, memory=b)
    a, b = each_seed("recall", "gone", "stuck"), each_seed("memory", "gone", "stuck")
    line(8, np.mean(a) <= np.mean(b) + 1, "gone stuck no more than memory plus one", recall=a, memory=b)
    close(9, "recall")
    print()
    for kind in ("emerge", "emerge seen", "gone", "bystander", "empty", "crossing", "general"):
        for arm in ("memory", "erased", "recall", "c2"):
            names = [f"{arm}-{s}" for s in seeds] if arm != "c2" else ["c2"]
            rows = [table[n, kind] for n in names if (n, kind) in table]
            if rows:
                m = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
                counts = f"hit {m['hits']:5.2f}  stuck {m['stuck']:5.2f}  failed {m['failures']:5.2f}  seconds {m['seconds']:5.1f}"
                print(f"{kind:12s} {arm:7s} scenes {m['scenes']:5.1f}  {counts}")
    print(f"\nempty, slowest speed beside the parked vehicle in m/s, and % of drives that stayed above {SLOWED_MPS}")
    for arm in ("memory", "erased", "recall", "c2"):
        rows = [table[key] for key in sorted(table) if key[1] == "empty" and key[0].split("-")[0] == arm]
        if rows:
            shown = "  ".join(
                f"{text} {np.mean([r[key] for r in rows]):.2f} {[round(r[key], 2) for r in rows]}"
                for text, key in (("mean", "slowest_mean"), ("median", "slowest_median"), ("above", "not_slowed"))
            )
            print(f"{arm:7s} {shown}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report", "compare", "publish"))
    parser.add_argument("--model", type=Path, action="append", default=[])
    parser.add_argument("--set", choices=("hidden", "crossing", "general"), action="append")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", type=Path, default=HOME / "eval")
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("SHARE", "PARTS"))
    a = parser.parse_args()
    if a.action == "run":
        run(a.model, a.set or ["hidden", "crossing", "general"], a.repeats, a.out, a.jobs, a.part)
    elif a.action == "publish":
        publish(a.out, Path("../../outputs/Drive-Lab/results/sim/memory/results.json"))
    else:
        dict(report=report, compare=compare)[a.action](a.out)
