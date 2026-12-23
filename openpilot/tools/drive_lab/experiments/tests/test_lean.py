"""The cropped road map must be the stock map, cut out. No rendering or GPU."""

import unittest

import numpy as np
from metadrive.constants import MetaDriveType
from metadrive.component.map.base_map import BaseMap
from openpilot.tools.e2e_sim import lean


class Roads:
    """Just enough of a map for the stock drawing code."""

    crosswalks = {}
    sidewalks = {}

    def __init__(self, turn):
        x = np.linspace(-90, 110, 120)
        y = 12 * np.sin(x / 40) if turn else np.zeros_like(x)
        left, right = np.column_stack([x, y + 3.5]), np.column_stack([x, y - 3.5])
        self.features = {
            "lane": dict(type=MetaDriveType.LANE_SURFACE_STREET, polygon=np.concatenate([left, right[::-1]])),
            "edge": dict(type=MetaDriveType.LINE_SOLID_SINGLE_WHITE, polyline=right),
            "dash": dict(type=MetaDriveType.LINE_BROKEN_SINGLE_WHITE, polyline=np.column_stack([x, y])),
            "mid": dict(type=MetaDriveType.LINE_SOLID_SINGLE_YELLOW, polyline=left),
        }

    def get_map_features(self, interval=2):
        return self.features

    get_semantic_map = BaseMap.get_semantic_map


class TestCrop(unittest.TestCase):
    def test_matches_stock_pixels_and_ground_elsewhere(self):
        for turn in (False, True):
            for center in ((0.0, 0.0), (7.3, -2.8)):
                roads, region, scale = Roads(turn), 512, 22
                layers = ("lane", "lane_line")
                full = roads.get_semantic_map(
                    center, size=region, pixels_per_meter=scale, white_line_thickness=2, yellow_line_thickness=3, layer=layers
                )
                crop, (x, y), (w, h) = lean.draw(roads, center, region, scale)
                part = full[y * scale : (y + h) * scale, x * scale : (x + w) * scale]
                np.testing.assert_array_equal(crop, part)
                rest = full.copy()
                rest[y * scale : (y + h) * scale, x * scale : (x + w) * scale] = lean.GROUND
                self.assertTrue((rest == lean.GROUND).all())
                self.assertLess(crop.size, full.size)
                # A clamped border must read as plain ground.
                for edge in (crop[0], crop[-1], crop[:, 0], crop[:, -1]):
                    self.assertTrue((edge == lean.GROUND).all())

    def test_drawing_hooks_are_removed(self):
        import cv2
        from metadrive.component.map import base_map

        before = cv2.fillPoly, cv2.polylines
        lean.draw(Roads(False), (0.0, 0.0), 512, 22)
        self.assertEqual(before, (cv2.fillPoly, cv2.polylines))
        self.assertIs(base_map.np, np)

    def test_extent_is_exact_in_float32(self):
        rng = np.random.default_rng(4)
        for _ in range(500):
            low = float(rng.uniform(0, 1900))
            high = min(2048.0, low + float(rng.uniform(1, 700)))
            start, length = lean.extent(low, high, 2048)
            self.assertLessEqual(start, max(0, low - 1))
            self.assertGreaterEqual(start + length, min(2048, high + 1))
            self.assertEqual(2048 % length, 0)
            u = np.float32(rng.uniform(low, high) / 2048)
            exact = (float(u) - start / 2048) * (2048 / length)
            self.assertEqual(float((u - np.float32(start / 2048)) * np.float32(2048 / length)), exact)

    def test_reduction_matches_panda(self):
        self.assertEqual(lean.reduction(45056, 32768), 1)
        self.assertEqual(lean.reduction(45056, 16384), 2)
        self.assertEqual(lean.reduction(1024, 16384), 0)
        pixels = np.random.default_rng(1).integers(0, 255, (64, 128, 1), dtype=np.uint8)
        small = lean.texture_from(pixels, 1)
        p = pixels[..., 0].astype(int)
        expected = (p[::2, ::2] + p[1::2, ::2] + p[::2, 1::2] + p[1::2, 1::2]) >> 2
        actual = np.frombuffer(small.getRamImage().getData(), np.uint8).reshape(32, 64)
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
