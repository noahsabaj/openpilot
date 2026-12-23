"""Restore the private simulator kit against a temporary Git export, then run inference in the staging directory."""

from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .package import checksum, restore, verify

# No external services or user browser are used during validation.
SMOKE = """
from pathlib import Path
import json
import numpy as np
import torch
from e2e_planner.causal import cached
from e2e_planner.train_dagger import load_real_av2_cotrain
from experiments.train import init_model,load_policy
from experiments.evaluate import read_design
from openpilot.tools.surround_lab.detector import Detector

torch.set_num_threads(1)
assert len(cached('train'))==410 and len(cached('test'))==125
probe=load_real_av2_cotrain()
net=init_model().eval()
inputs=[torch.from_numpy(probe[k][:1]) for k in ['img_n','img_u','route']]
img,upper,nav=inputs[0].float()/255.,inputs[1].float()/255.,inputs[2]
with torch.no_grad():
    pred=net(img,upper,nav)
    assert torch.isfinite(pred['plan_xy']).all()
det=Detector(Path('view/detection/yolox_s.onnx'),1)
boxes=det(np.zeros((256,512,3),np.uint8))
assert isinstance(boxes,list)
root=Path('experiments/run')
if (root/'qualification/selection.json').exists():
    choice=Path(json.loads((root/'qualification/selection.json').read_text())['checkpoint'])
    policy=load_policy(choice)
    with torch.no_grad():
        controls=policy.model(img,upper,nav,bev_tokens=torch.zeros(1,12,15),bev_mask=torch.zeros(1,12,dtype=torch.bool))
    assert torch.isfinite(controls['accel_mps2']).all()
    for name,number in (('holdout',140),('legacy',25)):
        design,scenes,_=read_design(root/name,choice)
        assert len(scenes)==number
    print('Restored selected checkpoint and both registered designs verified')
if (root/'crossing-test/design.json').exists():
    from experiments.crossing_test import design as crossing_design
    plan,scenes,_=crossing_design()
    assert len(scenes)==620
    policy=load_policy(Path(plan['models']['fixed']['path']))
    with torch.no_grad():
        controls=policy.model(img,upper,nav,bev_tokens=torch.zeros(1,12,15),bev_mask=torch.zeros(1,12,dtype=torch.bool))
    assert torch.isfinite(controls['accel_mps2']).all()
    print('Restored crossing policy and its registered design verified')
print('Verified 535 speeds, real RGB input, neural inference and the detector in the clean export')
"""


def clean(archive, digest):
    root = Path.cwd().resolve()
    info = verify(archive, digest)
    rev = subprocess.check_output(["git", "-C", "openpilot", "rev-parse", "HEAD"], text=True).strip()
    with tempfile.TemporaryDirectory(prefix="drive-lab-restore-") as d:
        home = Path(d).resolve() / "work/advance"
        repo = home / "openpilot"
        repo.mkdir(parents=True)
        paths = ["openpilot/tools/" + n for n in ("drive_lab", "trajectory_lab", "surround_lab", "e2e_sim")] + [
            "openpilot/common/transformations",
            "openpilot/selfdrive/modeld/parse_model_outputs.py",
            "openpilot/selfdrive/modeld/constants.py",
            "openpilot/cereal",
        ]
        source = home / "src.tar"
        subprocess.run(["git", "-C", "openpilot", "archive", "-o", str(source), rev, *paths], check=True)
        with tarfile.open(source) as tar:
            tar.extractall(repo, filter="data")
        for name in ("opendbc_repo", "msgq_repo"):
            (repo / name).symlink_to(root / "openpilot" / name, target_is_directory=True)
        env = {
            **os.environ,
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": os.pathsep.join(map(str, (home, repo, repo / "opendbc_repo", repo / "msgq_repo"))),
        }
        exe = root / "sim/.venv/bin/python"
        stage = str(repo / "openpilot/tools/drive_lab/stage.py")
        for extra in ([], ["--check"]):
            subprocess.run([str(exe), stage, *extra], check=True, cwd=home, env=env)
        restore(archive, home, digest)
        subprocess.run([str(exe), "-B", "-c", SMOKE], check=True, cwd=home, env=env)
        if info.get("model") and checksum(home / info["model"]) != info["files"][info["model"]]:
            raise ValueError("weight digest mismatch")
    print("Verified commit", rev, "kit", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    clean(args.archive, args.sha256)
