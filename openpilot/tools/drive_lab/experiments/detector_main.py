"""Serve the shared detector so that an error in any of its threads ends the process.

`detector_server.serve` computes in a background thread. If that thread alone stopped, every
simulation worker would wait for a reply that never comes. When the process ends, they fail at once.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

import detector_server


def stop(error):
    threading.__excepthook__(error)
    sys.stderr.flush()
    os._exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("path", type=Path)
    a = parser.parse_args()
    threading.excepthook = stop
    detector_server.serve(a.weights, a.path)


if __name__ == "__main__":
    main()
