"""Independent full-cereal aggregate check on the pinned public corpus, separate from the passive reader."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import capnp
import zstandard as zstd
from openpilot.cereal import log


def aggregate_public(home: Path):
    manifest = json.loads(Path("forester/corpus.json").read_text())
    catalog = (home / "database.json").read_bytes()
    if hashlib.sha256(catalog).hexdigest() != manifest["database"]:
        raise ValueError("wrong catalog")
    paths = [home / "segments" / s.removesuffix("/s") / "rlog.zst" for s in json.loads(catalog)["SUBARU_FORESTER_2022"]]
    kinds = Counter()
    states = Counter()
    cp = Counter()
    counters = Counter()
    digests = []
    for path in paths:
        buf = path.read_bytes()
        digests.append(hashlib.sha256(buf).hexdigest())
        if digests[-1] not in manifest["sha256"]:
            raise ValueError("wrong file")
        with zstd.ZstdDecompressor().stream_reader(buf) as f:
            data = f.read(256 * 1024**2 + 1)
            if len(data) > 256 * 1024**2:
                raise ValueError("oversize segment")
        for evt in log.Event.read_multiple_bytes(data):
            try:
                k = evt.which()
            except capnp.KjException:
                counters["unknown_services"] += 1
                continue
            if k == "pandaStates":
                for state in evt.pandaStates:
                    states[str(state.safetyModel)] += 1
                    kinds[str(state.pandaType)] += 1
                    counters["controls_allowed"] += int(state.controlsAllowed)
                    counters["invalid_panda_states"] += int(not evt.valid)
            elif k == "carParams":
                for cfg in evt.carParams.safetyConfigs:
                    cp[str(cfg.safetyModel)] += 1
            elif k == "can":
                counters["can_updates"] += 1
            elif k == "sendcan":
                counters["logged_sendcan_events"] += 1
                counters["logged_sendcan_frames"] += len(evt.sendcan)
    if sorted(digests) != manifest["sha256"]:
        raise ValueError("incomplete corpus")
    return dict(segments=len(paths), safety_states=states, recorded_configurations=cp, interface_types=kinds, counts=counters)


if __name__ == "__main__":
    report = aggregate_public(Path("cache/forester_public"))
    print(json.dumps(report, indent=2))
    Path("experiments/run/cereal.json").write_text(json.dumps(report, indent=2) + "\n")
