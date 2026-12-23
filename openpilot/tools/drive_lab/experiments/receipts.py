"""Revalidate the historical data seals. Never update or create a receipt."""

import argparse
import json
from pathlib import Path

from openpilot.tools.trajectory_lab import challenge, compare

from e2e_planner.causal import checksum


def verify():
    rows = {}
    for prefix, folder in (("C", Path("bench")), ("E", Path("study")), ("S", Path("study/signals"))):
        task = folder / "task"
        source = folder / "direct.jsonl"
        lock = folder / "receipt.json"
        if prefix == "C":
            entries = compare.verify(task, source, lock)
            if not compare.addendum_path(lock).is_file():
                raise ValueError("missing record of the reference data")
        else:
            entries = challenge.verify(folder, source, lock)
        manifest = json.loads((task / "sealed/index.json").read_text())
        if set(manifest) != set(entries):
            raise ValueError("changed study keys")
        for key, meta in manifest.items():
            if checksum(task / "sealed" / (key + ".npy")) != meta["paired_sha256"]:
                raise ValueError("changed input bundle")
        rows[prefix] = dict(
            cases=len(entries),
            receipt_sha256=checksum(lock),
            paired_inputs_checked=len(manifest),
            submission_sha256=checksum(source),
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="also save the summary for the evidence report")
    opts = parser.parse_args()
    text = json.dumps(verify(), indent=2) + "\n"
    if opts.out:
        spare = opts.out.with_name(opts.out.name + ".tmp")
        spare.write_text(text)
        spare.replace(opts.out)
    print(text, end="")
