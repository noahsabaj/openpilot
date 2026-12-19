"""Fetch the pinned, public 50-segment corpus. The destination is private to this run."""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

MANIFEST = json.loads(Path(__file__).with_name("corpus.json").read_text())
BASE = "https://huggingface.co/datasets/commaai/commaCarSegments/resolve/" + MANIFEST["revision"] + "/"


def fetch(path):
    for attempt in range(3):
        try:
            with urlopen(BASE + path, timeout=60) as stream:
                content = stream.read(12_000_000)
            expected = [MANIFEST["database"]] if path == "database.json" else MANIFEST["sha256"]
            if sha256(content).hexdigest() not in expected:
                raise ValueError("Public file differs from the pinned data")
            out = root / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(content)
            return content if path == "database.json" else None
        except OSError:
            if attempt == 2:
                raise
    raise RuntimeError("Fetch failed")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    names = json.loads(fetch("database.json"))["SUBARU_FORESTER_2022"]
    if len(names) != 50 or not all(re.fullmatch("[0-9a-f]+/[0-9a-f]+--[0-9a-f]+/[0-9]+/s", n) for n in names):
        raise ValueError("Unexpected manifest entries")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, ["segments/" + p.removesuffix("/s") + "/rlog.zst" for p in names]))
    print("Fetched 50 public segments. No footage or private account required.")
