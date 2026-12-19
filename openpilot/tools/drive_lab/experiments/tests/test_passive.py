"""Run with opendbc's isolated Python. The optional reference corpus never leaves the machine."""

import bz2
import json
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import capnp
import zstandard as zstd
from opendbc.car.logreader import capnp_log

from forester import passive
from forester.hardware import evidence, read_service

CORPUS = Path("cache/forester_public")


class PassiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.s = capnp_log.Event.new_message()
        self.s.logMonoTime = 123
        self.s.init("can", 0)
        self.sample = self.s.to_bytes()

    def test_regular_file_only(self):
        p = self.root / "record.rlog"
        p.write_bytes(self.sample)
        dest = self.root / "link.rlog"
        dest.symlink_to(p)
        for bad in (self.root, dest, "https://example.invalid", Path("nonexistent.rlog")):
            with self.assertRaises((ValueError, FileNotFoundError)):
                passive.local_path(bad)
        self.assertEqual(passive.unpack(p), self.sample)

    def test_compressed_members_and_truncation(self):
        for ext, compress in (("zst", zstd.ZstdCompressor().compress), ("bz2", bz2.compress)):
            p = self.root / ("sample." + ext)
            buf = compress(self.sample)
            p.write_bytes(buf)
            self.assertEqual(passive.unpack(p), self.sample)
            p.write_bytes(buf[:-3])
            with self.assertRaises((ValueError, zstd.ZstdError, OSError)):
                passive.unpack(p)
            p.write_bytes(buf)
            with patch.object(passive, "MAX_RAW", len(self.sample) - 1):
                with self.assertRaises((ValueError, zstd.ZstdError, OSError)):
                    passive.unpack(p)

    def test_malformed_framing(self):
        passive.validate_framing(self.sample * 2)
        for bad in (b"", b"1234", b"\xff" * 64, self.sample[:-8], self.sample + b"\0" * 8):
            with self.assertRaises(ValueError):
                passive.validate_framing(bad)
        p = self.root / "invalid.rlog"
        p.write_bytes(self.sample)
        with self.assertRaisesRegex(ValueError, "car parameters"):
            passive.validated(p)

    def test_extra_audit_private_file(self):
        from forester.can_audit_cli import write_result

        path = self.root / "private.md"
        write_result(path, "aggregate only", True)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        with self.assertRaises(ValueError):
            write_result(path, "replacement", True)
        self.assertEqual(path.read_text(), "aggregate only")

    def test_write_once_and_permissions(self):
        p = self.root / "result.json"
        passive.write_report(p, {"n": 3})
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        with self.assertRaises(ValueError):
            passive.write_report(p, {"other": 7})
        self.assertEqual(json.loads(p.read_text()), {"n": 3})
        link = self.root / "dest"
        link.symlink_to(self.root / "unknown")
        with self.assertRaises(ValueError):
            passive.write_report(link, {})

    def test_service_evidence_does_not_identify_board(self):
        p = self.root / "service.json"
        p.write_text('{"assembly":"87501SJ410","control":"04210801","recognition":"07210803"}')
        data = evidence(["042108012e0721080232"], read_service(p))
        self.assertEqual(data["comparison"], {"control": "agrees", "recognition": "different"})
        self.assertTrue(all(x is None for x in data["exact_installed_hardware"].values()))
        self.assertIsNone(evidence(["unrecognized"])["signature_matches_documented_pair"])
        for buf in [
            "{}",
            '{"control":"00000000","control":"00000001"}',
            '{"name":"a"}',
            '{"assembly":"unknown"}',
            '{"vin":"redacted"}',
        ]:
            p.write_text(buf)
            with self.assertRaises(ValueError):
                read_service(p)

    def test_camera_requires_exact_single_recognized_fingerprint(self):
        def entry(payload, logging=False):
            return SimpleNamespace(ecu="fwdCamera", address=0x787, fwVersion=payload, logging=logging)

        expected = bytes.fromhex("042108012e0721080232")
        a = entry(expected)
        summary = passive.firmware(SimpleNamespace(carFw=[a, entry(b"private", True)]))
        self.assertEqual(summary["camera_signature"], [expected.hex()])
        for bad in ([], [entry(b"bad")], [a, entry(b"unknown")], [entry(expected, True)]):
            with self.assertRaises(ValueError):
                passive.firmware(SimpleNamespace(carFw=bad))


@unittest.skipUnless((CORPUS / "database.json").exists(), "local pinned reference clips not installed")
class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = passive.files(CORPUS)[0][1]
        cls.events = {}
        for event in capnp_log.Event.read_multiple_bytes(passive.unpack(cls.source)):
            try:
                kind = event.which()
            except capnp.KjException:
                continue
            if kind in ("carParams", "can", "pandaStates") and kind not in cls.events:
                cls.events[kind] = event.as_builder().to_bytes()
            if len(cls.events) == 3:
                break

    def _change(self, name, edit):
        with capnp_log.Event.from_bytes(self.events[name]) as r:
            msg = r.as_builder()
            edit(msg)
            return msg.to_bytes()

    def _reject(self, events, expected):
        with TemporaryDirectory() as d:
            p = Path(d) / "sample.rlog"
            p.write_bytes(b"".join(events))
            with self.assertRaisesRegex(ValueError, expected):
                passive.validated(p)

    def test_disabled_controls_and_mixed_config(self):
        cp = self.events["carParams"]
        state = self.events["pandaStates"]
        can = self.events["can"]
        active = self._change("pandaStates", lambda ev: setattr(ev.pandaStates[0], "controlsAllowed", True))
        self._reject([cp, active, can], "controls enabled")
        invalid = self._change("pandaStates", lambda ev: setattr(ev, "valid", False))
        self._reject([cp, invalid, can], "invalid recorded")
        self._reject([cp, can], "missing interface")
        wrong = self._change("carParams", lambda ev: setattr(ev.carParams, "carFingerprint", "not a Forester"))
        self._reject([wrong, state, can], "not passive")
        self._reject([cp, wrong, state, can], "inconsistent platform")
        nonpassive = self._change("carParams", lambda ev: setattr(ev.carParams, "dashcamOnly", False))
        self._reject([cp, nonpassive, state, can], "inconsistent passive")
        self._reject([cp, state, can, can], "CAN clock")
        other = self._change("carParams", lambda ev: setattr(ev.carParams.safetyConfigs[0], "safetyModel", "silent"))
        self._reject([other, state, can], "noOutput")

    def test_private_replay_and_no_network(self):
        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
            result = passive.process(self.source, public=False, trace=True)
        self.assertEqual(result["control"], "noOutput")
        self.assertEqual(result["transmitted_frames"], 0)
        self.assertGreater(result["updates"]["valid"], 5000)
        self.assertEqual(result["sample_count"], len(result["trace"]))
        self.assertTrue(all(0 <= a["elapsed_ms"] < b["elapsed_ms"] for a, b in zip(result["trace"], result["trace"][1:])))
        with capnp_log.Event.from_bytes(self.events["carParams"]) as cp:
            self.assertNotIn(cp.carParams.carVin, json.dumps(result))
        self.assertNotIn(str(self.source), json.dumps(result))
        self.assertEqual(result["hardware"]["controls_allowed_samples"], 0)
        self.assertEqual(result["hardware"]["recorded_interface_modes"], {"elm327": 600})
        summary = passive.aggregate([result])
        self.assertNotIn("trace", summary)
        self.assertEqual(summary["source"], "local recording")
        self.assertIsNone(summary["hardware"]["exact_installed_hardware"]["ram_bytes"])


if __name__ == "__main__":
    unittest.main()
