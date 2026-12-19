"""Pinned public CAN recordings. Paths, raw frames and serial numbers stay local."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from opendbc.car import gen_empty_fingerprint
from opendbc.car.can_definitions import CanData
from opendbc.car.fw_versions import match_fw_to_car
from opendbc.car.logreader import LogReader
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR

PLATFORM = CAR.SUBARU_FORESTER_2022
MANIFEST = json.loads(Path(__file__).with_name("corpus.json").read_text())


def check(test, message):
    if not test:
        raise ValueError(message)


def files(root):
    root = Path(root)
    db = (root / "database.json").read_bytes()
    check(sha256(db).hexdigest() == MANIFEST["database"], "Dataset manifest changed")
    paths = sorted(root / "segments" / segment.removesuffix("/s") / "rlog.zst" for segment in json.loads(db)[str(PLATFORM)])
    check(sorted(sha256(f.read_bytes()).hexdigest() for f in paths) == MANIFEST["sha256"], "Unexpected or missing file")
    check(
        len({f.parents[2].name for f in paths}) == 1 and len({f.parents[1].name for f in paths}) == 19,
        "Unexpected device or route count",
    )
    return list(enumerate(paths))


def recording(path, *, corpus=True, events=None):
    if events is None:
        path = Path(path).resolve(strict=True)
        check(path.is_file() and path.stat().st_size <= 128 * 1024**2, "local segment required")
        lr = LogReader(str(path), only_union_types=True, sort_by_time=True)
        cp = lr.first("carParams")
    else:
        lr = events
        cp = next((e.carParams for e in lr if e.which() == "carParams"), None)
    check(cp is not None, "No car parameters")
    exact, candidates = match_fw_to_car(cp.carFw, cp.carVin, allow_fuzzy=False, log=False)
    check(exact and candidates == {PLATFORM}, "Firmware did not uniquely match the Forester. No forced identification.")
    check(
        cp.carVin.startswith("JF2SKA") and cp.carVin[6:7] in ("G", "H", "J") and cp.carVin[9:10] == "P",
        "Expected a 2023 Forester Sport descriptor",
    )
    if corpus:
        check(cp.carVin[6] == "J", "Unexpected option package")
        check(str(cp.carFingerprint) == str(PLATFORM), "Recorded platform differs")
        check(
            all(str(cfg.safetyModel) == "noOutput" for cfg in cp.safetyConfigs) and len(cp.safetyConfigs) > 0,
            "Unexpected recorded configuration",
        )
    fingerprint = gen_empty_fingerprint()
    count = 0
    for msg in lr:
        if msg.which() != "can":
            continue
        count += 1
        if count <= 100:
            for c in msg.can:
                if c.src < 4:
                    fingerprint[c.src][c.address] = len(c.dat)
        else:
            break
    model = CarInterface.get_params(next(iter(candidates)), fingerprint, cp.carFw, False, True, False)
    check(
        model.dashcamOnly and not model.openpilotLongitudinalControl and not model.alphaLongitudinalAvailable,
        "This analysis requires a passive platform",
    )
    ci = CarInterface(model)
    # Trigger v1.0 lazy subscriptions before the first sample. Do this in both builds.
    ci.update([])
    return ci, lr


def packets(lr):
    for m in lr:
        if m.which() == "can":
            check(m.valid, "Invalid CAN event")
            yield m.logMonoTime, [CanData(c.address, c.dat, c.src) for c in m.can if c.src in (0, 1, 2)]
