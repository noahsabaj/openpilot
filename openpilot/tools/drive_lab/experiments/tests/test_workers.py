"""Forked workers and the shared detector link. No rendering or GPU."""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from experiments.detector_server import FLOOR, SHAPE_IN, SHAPE_OUT, SIZE_IN, Remote, _read, pack
from openpilot.tools.surround_lab.detector import decode
from experiments.workers import each

HERE = Path(__file__).resolve().parents[1]


class TestRemote(unittest.TestCase):
    def test_invalid_numbers_are_reported(self):
        cells, rows = np.arange(5), np.zeros((5, SHAPE_OUT[2]), np.float32)
        self.assertEqual(pack(cells, rows), b"\0\0\0\0")
        rows[:, 4] = FLOOR  # every returned cell matters, so others may be missing
        self.assertEqual(pack(cells, rows), b"\xff\xff\xff\xff")
        rows[0, 4] = np.nan
        self.assertEqual(pack(cells, rows), b"\xff\xff\xff\xff")

    def test_round_trip_and_input_checks(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            path = Path(folder) / "d.sock"
            reply = np.random.default_rng(0).random(SHAPE_OUT, dtype=np.float32)
            reply[0, :, 4] **= 40  # most cells are empty
            seen = []
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(path))
            server.listen(1)

            def answer():
                conn, _ = server.accept()
                with conn:
                    seen.append(np.frombuffer(_read(conn, SIZE_IN), np.uint8).reshape(SHAPE_IN))
                    conn.sendall(pack(np.arange(SHAPE_OUT[1]), reply[0]))

            thread = threading.Thread(target=answer)
            thread.start()
            remote = Remote(path)
            image = np.random.default_rng(1).integers(0, 256, SHAPE_IN).astype(np.float32)
            received = remote.run(["output"], {"images": image})[0]
            kept = reply[0, :, 4] >= FLOOR
            np.testing.assert_array_equal(received[0, kept], reply[0, kept])
            self.assertFalse(received[0, ~kept].any())
            for threshold in (FLOOR, 0.28):
                self.assertEqual(decode(received, 1.0, 640, 640, threshold), decode(reply, 1.0, 640, 640, threshold))
            thread.join()
            np.testing.assert_array_equal(seen[0], image)
            with self.assertRaises(ValueError):
                remote.run(["output"], {"images": image + 0.5})
            with self.assertRaises(ValueError):
                remote.run(["output"], {"images": image[:, :, :320]})
            remote.conn.close()
            server.close()


class TestDetectorProcess(unittest.TestCase):
    def test_an_inference_error_ends_the_server(self):
        """Without this every worker would wait for a reply until its time limit."""
        code = """
import detector_main, detector_server
class Net:
    calls = 0
    def run(self, *_):
        self.calls += 1
        if self.calls > 6:  # the warm-up is over
            raise RuntimeError("out of memory")
    def get_providers(self):
        return ["fake"]
detector_server.derive = lambda *_: None
detector_server.session = lambda _: Net()
detector_main.main()
"""
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            path = Path(folder) / "d.sock"
            command = [sys.executable, "-B", "-c", code, "weights", str(path)]
            with subprocess.Popen(command, cwd=HERE, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as server:
                try:
                    self.assertIn("ready", server.stdout.readline())
                    remote = Remote(path)
                    remote.conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    remote.conn.settimeout(20)
                    remote.conn.connect(str(path))
                    remote.owner = os.getpid()
                    with remote.conn, self.assertRaises((EOFError, ConnectionResetError)):
                        remote.pixels(np.zeros(SHAPE_IN, np.uint8))
                    self.assertEqual(server.wait(20), 1)
                    self.assertIn("out of memory", server.stdout.read())
                finally:
                    server.kill()


class TestLinuxScript(unittest.TestCase):
    """`linux.sh` with every program it calls replaced by a stand-in."""

    def test_updates_environments_and_keeps_the_detector_log(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tools, assets = root / "openpilot/openpilot/tools/drive_lab", root / "simenv/lib/python3.12/site-packages/metadrive/assets"
            for d in (tools, assets, root / "experiments", root / "bin", root / "simenv/bin", root / "detenv/bin"):
                d.mkdir(parents=True)
            (assets / "version.txt").touch()
            (tools / "sim-requirements.txt").write_text("a==1")
            (tools / "detector-requirements.txt").write_text("b==1")
            shutil.copy(HERE / "linux.sh", root / "experiments")
            programs = {
                "bin/uv": 'echo "$@" >> "$HOME/installed"', "bin/flock": "exit 0", "bin/sha256sum": "exec cksum", "bin/setpriv": 'shift 2; exec "$@"',
                "detenv/bin/python": "{ true >&9; } 2>/dev/null && echo has the lock\necho detector ready\necho a detail\nexec sleep 60",
                "simenv/bin/python": "exit $JOB",
            }
            for name, body in programs.items():
                (root / name).write_text(f"#!/bin/bash\n{body}\n")
                (root / name).chmod(0o755)

            def run(job=0):
                (root / "installed").write_text("")
                env = dict(PATH=f"{root / 'bin'}:/usr/bin:/bin", HOME=folder, JOB=str(job))
                done = subprocess.run(["bash", "experiments/linux.sh", "some.module"], cwd=root, env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(done.returncode, job, done.stderr)
                return (root / "installed").read_text().count("pip install"), done.stdout

            self.assertEqual(run(), (2, ""))
            self.assertEqual(run(), (0, ""))
            (tools / "sim-requirements.txt").write_text("a==2")
            self.assertEqual(run(), (1, ""))
            installed, shown = run(job=3)
            self.assertEqual(installed, 0)
            self.assertIn("a detail", shown)
            logs = [p.read_text() for p in (root / "experiments/run/logs").glob("detector-*.log")]
            self.assertTrue(logs)
            self.assertFalse([text for text in logs if "has the lock" in text])


@unittest.skipUnless(sys.platform.startswith("linux"), "forked workers need Linux")
class TestEach(unittest.TestCase):
    def test_runs_all_reports_failures_and_isolates_state(self):
        shared = [0]
        with tempfile.TemporaryDirectory() as folder:

            def work(n):
                shared[0] += 1
                assert shared[0] == 1  # every task starts from the parent's state
                if n == 3:
                    raise RuntimeError("expected")
                if n == 4:
                    os.kill(os.getpid(), 9)
                (Path(folder) / str(n)).write_text(str(os.getpid()))

            failed = each([(f"t{n}", n) for n in range(6)], work, 3, Path(folder) / "logs")
            self.assertEqual(sorted(failed), ["t3", "t4"])
            pids = {(Path(folder) / str(n)).read_text() for n in (0, 1, 2, 5)}
            self.assertEqual(len(pids), 4)
            self.assertNotIn(str(os.getpid()), pids)
            self.assertIn("expected", (Path(folder) / "logs/t3.log").read_text())
            self.assertEqual(shared, [0])


if __name__ == "__main__":
    unittest.main()
