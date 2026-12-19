"""Read-only evidence about the car represented by a recording, separate from model-level research."""

from __future__ import annotations

import json
import re
from pathlib import Path

# The observed byte subsequences agree with a documented Forester software pair.
# Do not infer a part revision, board, hardware utilization or update eligibility from this comparison.
PAIRS = {
    "042108012e0721080232": ("04210801", "07210802"),
}
REFERENCES = {
    "software_pair": "https://static.nhtsa.gov/odi/tsbs/2023/MC-10237243-0001.pdf#page=4",
    "applicability": "https://static.nhtsa.gov/odi/tsbs/2025/MC-11017463-0001.pdf#page=2",
    "processor_family": "https://www.amd.com/content/dam/amd/en/documents/resources/case-studies/subaru-case-study.pdf",
    "sample_teardown": "https://www.techinsights.com/products/ddt-2202-808",
}


def read_service(path: Path):
    """Optional transcription of three non-identifying service-sheet fields. Never accept free text."""
    if path.is_symlink() or not path.is_file() or not 1 <= path.stat().st_size <= 512:
        raise ValueError("invalid service file")

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("repeated field")
        return dict(pairs)

    obj = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(obj, dict) or not obj or set(obj) - {"assembly", "control", "recognition"}:
        raise ValueError("use only assembly, control and recognition")
    for key, v in obj.items():
        pattern = r"87501SJ[0-9]{3}" if key == "assembly" else r"[0-9A-F]{8}"
        if not isinstance(v, str) or re.fullmatch(pattern, v) is None:
            raise ValueError("unsupported service value")
    return obj


def evidence(signatures, service=None):
    pair = PAIRS.get(signatures[0]) if len(signatures) == 1 else None
    known = dict(zip(("control", "recognition"), pair, strict=True)) if pair else {}
    checks = {}
    for field, value in (service or {}).items():
        if field == "assembly":
            continue
        checks[field] = ("agrees" if value == known[field] else "different") if field in known else "unmapped"
    return {
        "signature_matches_documented_pair": known or None,
        "service_transcription": service,
        "comparison": checks,
        "exact_installed_hardware": {
            "assembly_confirmed_by_log": None,
            "processor": None,
            "ram_bytes": None,
            "spare_fpga_resources": None,
            "camera_streams": None,
        },
        "family_evidence": "AMD describes Zynq UltraScale+ XA in EyeSight. A teardown identifies XAZU5EV in one SVS350 unit. "
        "The recording does not establish that it contains that board.",
        "remaining_evidence": {
            "assembly": "An existing parts invoice or stereo-camera service sheet may narrow the assembly.",
            "processor_ram": "A bill of materials or an independent teardown tied to the actual board revision is needed.",
            "fpga": "Installed fabric capacity does not reveal headroom. This needs utilization, timing and memory reports for the exact build.",
            "camera_streams": "CAN observations do not establish access to any raw video feed.",
        },
        "references": REFERENCES,
    }
