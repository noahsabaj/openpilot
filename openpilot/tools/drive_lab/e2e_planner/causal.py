"""Motion inputs available at prediction time, in metres and seconds.

Do not derive a feature from the first forecast target. Positions after the
camera exposure are evaluation targets only. No timestamps are cast to float
until after the local nanosecond origin is subtracted.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHOD = "trailing-half-second-v1"


def validate(condition, message):
  if not condition:
    raise ValueError(message)


def past_speed(t, positions, at, window=0.5, tolerance=0.08):
  """Secant speed over the trailing window ending at the last available observation."""
  t = np.asarray(t)
  positions = np.asarray(positions)
  validate(t.ndim == 1 and positions.shape == (len(t), 2) and np.isfinite(at) and window > 0, "bad speed samples")
  eligible = (t <= at) & (t >= at - window - 2 * tolerance)
  s = t[eligible]
  p = positions[eligible]
  validate(len(s) >= 2 and 0 <= at - s[-1] <= tolerance and s[0] <= s[-1] - window, "insufficient past support")
  validate(np.isfinite(p).all() and np.all((np.diff(s) > 0) & (np.diff(s) <= tolerance)), "invalid pose clock")
  start = np.array([np.interp(s[-1] - window, s, c) for c in p.T])
  return float(np.linalg.norm(p[-1] - start) / window)


def av2_speed(path: Path, stamp: int):
  import pyarrow.feather as ft

  table = ft.read_table(path / "city_SE3_egovehicle.feather", columns=["timestamp_ns", "tx_m", "ty_m"])
  ticks = table["timestamp_ns"].to_numpy()
  pos = np.column_stack([table[k].to_numpy() for k in ("tx_m", "ty_m")])
  return past_speed((ticks - int(stamp)) * 1e-9, pos, 0.0)


def check_source(folder: Path, rec: str):
  path = (folder / rec).resolve()
  validate(path.is_relative_to(folder.resolve()) and path.is_dir(), "unknown AV2 recording")
  return path


def train_speed(rows, root=ROOT):
  train_names = [r["record"].strip("/") for r in rows]
  validate(
    len(train_names) == len(set(train_names)) and all(k.startswith("train/") for k in train_names), "duplicate or invalid recording"
  )
  for name in ("selection.json", "signals/selection.json", "rings/sample.json"):
    other = {r["record"].strip("/") for r in json.loads((root / "study" / name).read_text()).values()}
    validate(not other.intersection(train_names), "train/evaluation overlap")
  return np.array([av2_speed(check_source(root / "study/raw", r["record"]), r["stamp"]) for r in rows], dtype=np.float32)


def _load(path):
  return json.loads(path.read_text())


def test_speed(rows, root=ROOT):
  """C uses last valid logged speed. AV2 uses only preceding ego poses."""
  keys = [r["case"] for r in rows]
  validate(len(keys) == len(set(keys)), "duplicate test item")
  sources = {}
  result = []
  for row in rows:
    key = row["case"]
    study = key[0]
    validate(study in "CES" and row["study"] == study, "study mismatch")
    if study not in sources:
      home = {"C": root / "bench", "E": root / "study", "S": root / "study/signals"}[study]
      sources[study] = (home, _load(home / "task/sealed/index.json"), None if study == "C" else _load(home / "selection.json"))
    home, idx, selection = sources[study]
    ref = idx[key]
    if study == "C":
      validate(ref["source"].isalnum(), "bad segment reference")
      with np.load(home / "task/sealed" / (ref["source"] + ".npz"), allow_pickle=False) as npz:
        now = npz["t"][ref["anchor"]]
        states = npz["state"]
        valid = states[(states[:, 0] <= now) & (states[:, 0] >= now - 0.08)]
        validate(len(valid) > 0 and np.isfinite(valid[-1, 1]), "missing preceding speed")
        speed = max(0.0, float(valid[-1, 1]))
    else:
      speed = av2_speed(check_source(root / "study/raw", selection[key]["record"]), ref["stamp"])
    result.append(speed)
  return np.array(result, dtype=np.float32)


def checksum(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root=ROOT):
  dest = root / "study/probe_v2"
  rows = _load(dest / "train_v2_meta.json")["clips"]
  cases = _load(root / "study/probe/test_meta.json")["cases"]
  train = train_speed(rows, root)
  test = test_speed(cases, root)
  report = {
    "method": METHOD,
    "train_n": len(train),
    "test_n": len(test),
    "speed_available_through_s": 0,
    "source": "C carState at or before the anchor. AV2 ego poses ending at or before the anchor.",
    "train_input_sha256": checksum(dest / "train_v2_meta.json"),
    "test_input_sha256": checksum(root / "study/probe/test_meta.json"),
  }
  # These historical values are used only for the bias audit below.
  with np.load(dest / "train_v2.npz") as d:
    report["old_vs_new_train_mps_mae"] = float(np.abs(d["obs_v0"] - train).mean())
  with np.load(root / "study/probe/test_features.npz") as d:
    history = np.linalg.norm(d["obs_xy"][:, 0], axis=1)
  for k in "CES":
    mask = np.array([r["study"] == k for r in cases])
    report[k] = {"n": int(mask.sum()), "old_vs_new_mps_mae": float(np.abs(history - test)[mask].mean())}
  np.savez(dest / "motion_past.npz", train=train, test=test, keys=[x["case"] for x in cases])
  report["cache_sha256"] = checksum(dest / "motion_past.npz")
  (dest / "motion_past.json").write_text(json.dumps(report, indent=2) + "\n")
  return report


def cached(key, root=ROOT):
  home = root / "study/probe_v2"
  report = _load(home / "motion_past.json")
  validate(report["method"] == METHOD and report["cache_sha256"] == checksum(home / "motion_past.npz"), "speed cache changed")
  validate(
    report["train_input_sha256"] == checksum(home / "train_v2_meta.json")
    and report["test_input_sha256"] == checksum(root / "study/probe/test_meta.json"),
    "reference order changed",
  )
  with np.load(home / "motion_past.npz", allow_pickle=False) as d:
    out = d[key]
    validate(out.shape == (report[key + "_n"],) and np.all(np.isfinite(out)) and np.all(out >= 0), "speed cache invalid")
    return out


if __name__ == "__main__":
  print(json.dumps(prepare(), indent=2))
