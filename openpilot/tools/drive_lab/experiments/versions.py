"""Which simulator a saved plan or result belongs to, and whether its source is still the source of that version.

A plan only runs on the simulator it names. After a new version its results can still be checked, against the
files at that version's git tag.
"""

from __future__ import annotations

import hashlib
import subprocess
from functools import cache
from pathlib import Path

from openpilot.tools import e2e_sim
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.surround_lab.rig import require

from e2e_planner import causal
from e2e_planner.causal import checksum

# The code that is running. On a fleet machine experiments/ and e2e_planner/ are copies beside the checkout.
TOOLS = Path(e2e_sim.__file__).resolve().parents[1]
HERE = {"experiments": Path(__file__).parent, "e2e_planner": Path(causal.__file__).parent, "common": TOOLS.parent / "common"}


def simulator(record):
    """Everything saved before the versions had numbers is from 1.0.0."""
    return record.get("simulator", "1.0.0")


def _path(name):
    folder, rest = name.split("/", 1)
    return HERE.get(folder, TOOLS / folder) / rest


def digests(names):
    """The checksum of each source file as it is now. Names are folder/file, such as e2e_sim/route.py."""
    return {name: checksum(_path(name)) for name in names}


@cache
def tagged(name, version):
    """The checksum of a source file at the tag of an earlier version."""
    folder = name.split("/")[0]
    where = "openpilot/" if folder == "common" else "openpilot/tools/drive_lab/" if folder in HERE else "openpilot/tools/"
    show = subprocess.run(["git", "-C", str(TOOLS), "show", f"sim-v{version}:{where}{name}"], capture_output=True)
    require(show.returncode == 0, f"{name} at tag sim-v{version}: {show.stderr.decode().strip()}")
    return hashlib.sha256(show.stdout).hexdigest()


def require_current(record, what):
    """Refuse to run or resume something from another simulator."""
    version = simulator(record)
    require(
        version == VERSION,
        f"{what} belongs to simulator {version} and this is {VERSION}. Use the code at tag sim-v{version}, see 'Simulator versions' in README.md",
    )


def check_source(design):
    """The source a design was registered with must be the source of its version: the files here, or those at its tag."""
    names, version = design["source"], simulator(design)
    actual = digests(names) if version == VERSION else {name: tagged(name, version) for name in names}
    changed = [name for name in names if names[name] != actual[name]]
    require(not changed, f"source registered with simulator {version} changed: " + ", ".join(changed))
