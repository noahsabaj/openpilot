"""Recompute the recorded-study reports in memory and compare them with the stored files. Writes nothing."""

from __future__ import annotations

import json
import math
from unittest.mock import patch

from study import fusion_ablation, hybrid_eval, probe_train, stop_audit, structured_intent_eval, suite

SCRIPTS = (hybrid_eval, structured_intent_eval, probe_train, fusion_ablation, stop_audit)


def differences(new, old, where):
    """Paths where two JSON values differ. The last digits of a float depend on the machine, and `elapsed_s` is a timing."""
    if isinstance(new, dict) and isinstance(old, dict):
        for key in new.keys() | old.keys():
            if key not in new or key not in old:
                yield f"{where}.{key} (only in one)"
            elif key != "elapsed_s":
                yield from differences(new[key], old[key], f"{where}.{key}")
    elif isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        for i, pair in enumerate(zip(new, old, strict=True)):
            yield from differences(*pair, f"{where}[{i}]")
    elif isinstance(new, float) and isinstance(old, float):
        if not math.isclose(new, old, rel_tol=1e-9, abs_tol=1e-9):
            yield f"{where}: {new} != {old}"
    elif new != old:
        yield f"{where}: changed"


def verify():
    wrong = []
    checked = []

    def compare(path, text):
        checked.append(path.name)
        stored = path.read_text()
        if path.suffix == ".json":
            wrong.extend(sorted(differences(json.loads(text), json.loads(stored), path.stem)))
        elif text != stored:
            wrong.append(f"{path.name}: changed")

    with patch.object(suite, "save", compare):
        for script in SCRIPTS:
            script.main()
    if wrong:
        raise ValueError(f"{len(wrong)} values differ from the stored reports: " + ", ".join(wrong[:10]))
    print("Verified", len(checked), "report files.")


if __name__ == "__main__":
    verify()
