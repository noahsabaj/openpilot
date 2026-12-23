"""Shared setup for forked simulation workers: lean worlds and one detector, loaded before any fork."""

from __future__ import annotations

import os

import cv2
import onnxruntime as ort
import torch
from openpilot.tools.e2e_sim import lean
from openpilot.tools.e2e_sim.challenge import ChallengeWorld
from openpilot.tools.e2e_sim.sensors import FixedRig
from openpilot.tools.surround_lab.depth import fuse, lift
from openpilot.tools.surround_lab.image_tracks import RING, Detector, ImageTracks, decode, pack_views, unpack_views
from openpilot.tools.surround_lab.rig import require
from torch.nn.utils.fusion import fuse_conv_bn_eval

from . import adapt, evaluate
from .crossings import SHOULDER_M, is_crossing
from .detector_server import Remote
from .evaluate import WEIGHTS

_ready = False


class FastTracks(ImageTracks):
    """`ImageTracks`, handing the 8-bit mosaic straight to a shared detector instead of via float32."""

    def detect(self, ns, rgb):
        if not isinstance(self.detector.model, Remote):
            return super().detect(ns, rgb)
        for role in RING:
            cam = self.cameras[role]
            require(role in rgb and rgb[role].shape[:2] == (cam.height, cam.width), "calibration does not match image")
        mosaic, tiles = pack_views(rgb, self.roles)
        raw = self.detector.model.pixels(mosaic.transpose(2, 0, 1)[None])
        self.packets = unpack_views(tiles, decode(raw, 1.0, 640, 640, self.threshold), ns)
        for view, packet in self.packets.items():
            self.detections[view] += len(packet["detections"])
        self.frames += 1
        self.measurements = fuse(lift(self.cameras, self.packets, min_score=self.threshold, ground_z=self.ground_z, ego_box=self.ego_box))
        return self.measurements


def speed_up(policy):
    """Fold each batch norm into its convolution. Same function and weights, fewer layers to call."""
    for parent in list(policy.model.modules()):
        if isinstance(parent, torch.nn.Sequential):
            for i in range(len(parent) - 1):
                if isinstance(parent[i], torch.nn.Conv2d) and isinstance(parent[i + 1], torch.nn.BatchNorm2d):
                    parent[i] = fuse_conv_bn_eval(parent[i].eval(), parent[i + 1].eval())
                    parent[i + 1] = torch.nn.Identity()
    policy.model.requires_grad_(False)
    return policy


def prepare():
    """Install the lean simulator and return a detector that is safe to fork and share."""
    global _ready
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if not _ready:
        lean.install()
        lean.preload()
        reset = ChallengeWorld.reset

        def trimmed(self):
            obs = reset(self)
            lean.release()
            return obs

        configure = FixedRig.configure

        def visible(self, cfg):
            configure(self, cfg)
            if is_crossing(self.spec):
                cfg["drivable_area_extension"] = SHOULDER_M

        ChallengeWorld.reset = trimmed
        FixedRig.configure = visible
        evaluate.ImageTracks = adapt.ImageTracks = FastTracks
        _ready = True
    detector = Detector(WEIGHTS, 1)  # verifies the weights
    server = os.environ.get("DETECTOR_SOCKET")
    if server:
        detector.model = Remote(server)
        return detector
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1  # a thread pool would not survive the fork
    options.enable_cpu_mem_arena = False
    options.log_severity_level = 3
    detector.model = ort.InferenceSession(str(WEIGHTS), options, providers=["CPUExecutionProvider"])
    return detector
