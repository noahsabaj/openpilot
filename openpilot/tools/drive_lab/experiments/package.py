"""Make and verify a private, portable simulator kit. No recorded vehicle logs or identifying metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from openpilot.tools.surround_lab.rig import require

from e2e_planner.causal import checksum

RUN = Path("experiments/run")
MODEL_DIR = Path("e2e_planner")
HEADS = (
    "causal_seed_20261219.pt",
    "causal_seed_20261220.pt",
    "causal_seed_20261221.pt",
    "ckpt_offline_av2.pt",
    "ckpt_offline_causal.pt",
    *(f"ckpt_dagger_r{i}.pt" for i in range(4)),
)
CACHE = (
    "study/probe/test_meta.json",
    "study/probe_v2/train_v2_meta.json",
    "study/probe_v2/train_v2.npz",
    "study/probe_v2/motion_past.npz",
    "study/probe_v2/motion_past.json",
)
EXTRAS = (
    "screen/selection.json",
    "qualification/selection.json",
    "legacy/design.json",
    "holdout/design.json",
    "camera-training/camera_adapted.pt",
    "camera-training/camera_adapted.json",
    "camera-training/scenes.json",
)
# Added in schema 2. Kits made before it stay valid.
CROSSINGS = (
    "crossing-models/c2.pt",
    "crossing-models/c2.json",
    "crossing-test/design.json",
    "crossing-test/results.json",
)
SCHEMA = 2
LICENSE = (
    "Local research only. Includes a YOLOX-S detector from the upstream 0.1.1rc0 ONNX release, "
    "https://github.com/Megvii-BaseDetection/YOLOX. AV2 and derived material by Argo AI, LLC, CC BY-NC-SA 4.0. "
    "The training cache contains downsampled AV2 crops and research features. Keep the archive private and noncommercial. "
    "There is no vehicle executable or on-road use. Only restore a kit you trust with its independently recorded checksum."
)


def wanted(full, schema=SCHEMA):
    files = [MODEL_DIR / n for n in HEADS]
    files += [Path(f) for f in CACHE] + [Path("view/detection/yolox_s.onnx"), RUN / "road/train.json"]
    if full:
        files += [RUN / f"road/road_r{i}.{suffix}" for i in range(4) for suffix in ("pt", "json")]
        files += [RUN / name for name in EXTRAS + (CROSSINGS if schema >= 2 else ())]
    return sorted(files)


def metadata(z):
    entries = z.infolist()
    names = [f.filename for f in entries]
    require(len(names) == len(set(names)) and len(names) <= 40 and names.count("KIT.json") == 1, "invalid file list")
    require(all(0 < x.file_size < 130 * 1024**2 for x in entries), "invalid member size")
    require(z.getinfo("KIT.json").file_size < 64000, "invalid manifest size")
    info = json.loads(z.read("KIT.json"))
    require(info["schema"] in range(1, SCHEMA + 1) and info["variant"] in ("training", "complete"), "invalid manifest")
    expected = {p.as_posix() for p in wanted(info["variant"] == "complete", info["schema"])}
    require(set(info["files"]) == expected and set(names) == expected | {"KIT.json"}, "unexpected entry")
    for item, sha in info["files"].items():
        require(re.fullmatch("[0-9a-f]{64}", sha) and ".." not in PurePosixPath(item).parts, "invalid entry")
        with z.open(item) as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == sha, "damaged entry")
    return info


def verify(archive, digest):
    require(checksum(archive) == digest, "incorrect outer digest")
    with zipfile.ZipFile(archive) as z:
        info = metadata(z)
    return info


def make(archive, complete):
    require(not archive.exists() and not archive.is_symlink(), "output already exists")
    sources = wanted(complete)
    require(all(p.is_file() and not p.is_symlink() for p in sources), "missing artifact")
    info = dict(
        schema=SCHEMA,
        variant="complete" if complete else "training",
        terms=LICENSE,
        files={p.as_posix(): checksum(p) for p in sources},
    )
    if complete:
        winner = json.loads((RUN / "qualification/selection.json").read_text())
        design = json.loads((RUN / "holdout/design.json").read_text())
        require(info["files"][winner["checkpoint"]] == winner["sha256"] == design["checkpoint_sha256"], "selected model mismatch")
        crossing = json.loads((RUN / "crossing-test/design.json").read_text())
        require(all(info["files"][m["path"]] == m["sha256"] for m in crossing["models"].values()), "crossing model mismatch")
        info["model"] = winner["checkpoint"]
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as t:
        tmp = Path(t) / "kit.zip"
        with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            z.writestr("KIT.json", json.dumps(info, indent=2) + "\n")
            for p in sources:
                z.write(p, p.as_posix(), compress_type=zipfile.ZIP_STORED if p.suffix == ".npz" else zipfile.ZIP_DEFLATED)
        digest = checksum(tmp)
        verify(tmp, digest)
        os.chmod(tmp, 0o600)
        os.link(tmp, archive)
    archive.with_suffix(".sha256").write_text(digest + "  " + archive.name + "\n")
    return digest


def restore(archive, target, digest):
    target = target.resolve()
    require(target.is_dir(), "create a fresh research workspace first")
    require(checksum(archive) == digest, "archive checksum failed")
    with zipfile.ZipFile(archive) as z:
        info = metadata(z)
        pending = []
        for name, sha in info["files"].items():
            dest = target / name
            require(not dest.is_symlink() and dest.resolve() == dest and dest.is_relative_to(target), "unexpected link")
            if dest.exists():
                require(dest.is_file() and checksum(dest) == sha, "different file already exists")
            else:
                pending.append(dest)
        for dest in pending:
            dest.parent.mkdir(parents=True, exist_ok=True)
            name = dest.relative_to(target).as_posix()
            with os.fdopen(os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(z.read(name))
            require(checksum(dest) == info["files"][name], "restored file changed")
    print("Restored", len(pending), "verified files. Selected checkpoint", info.get("model", "training only"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["make", "training", "verify", "restore"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    opts = parser.parse_args()
    if opts.action in ("make", "training"):
        print(make(opts.archive, opts.action == "make"))
    elif not opts.sha256:
        parser.error("provide the recorded --sha256 digest")
    elif opts.action == "verify":
        print("Verified", len(verify(opts.archive, opts.sha256)["files"]), "files")
    else:
        restore(opts.archive, opts.root, opts.sha256)
