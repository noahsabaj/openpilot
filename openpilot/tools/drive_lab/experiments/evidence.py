"""Render simulation evidence from the exact scored RGB frames and estimates. No target overlays."""

from __future__ import annotations

import math

import cv2
import numpy as np
from openpilot.tools.surround_lab.rig import View

TEXT = (246, 242, 224)
DIM = (181, 165, 146)
GREEN = (153, 226, 85)
YELLOW = (65, 187, 255)
BLUE = (255, 192, 100)


def label(frame, text, x, y, scale=0.48, color=TEXT, weight=1):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, weight, cv2.LINE_AA)


def make_frame(rig, obs, action, scenario):
    """One 1280 x 800 view of all synchronized exposures, estimated world and planner values."""
    image = np.full((800, 1280, 3), (21, 16, 12), np.uint8)
    label(image, "DRIVE LAB   /   CAMERA REPLAY", 22, 34, 0.59, GREEN)
    label(image, scenario.family.replace("_", " ").title(), 388, 35, 0.68)
    label(
        image,
        f"{scenario.scenario_id}    {obs['t_s']:05.2f} s    |   {getattr(scenario, 'weather', 'clear').upper()}",
        932,
        32,
        0.53,
        DIM,
    )
    p = rig.perception

    def tile(role, x, y, w):
        h = w // 2
        rgb = rig.rgb[role]
        view = cv2.resize(np.ascontiguousarray(rgb[..., ::-1]), (w, h))
        for d in p.packets.get(role.name, {}).get("detections", []):
            a, b, c, e = np.rint(np.array(d["box"]) * w / rgb.shape[1]).astype(int)
            cv2.rectangle(view, (a, b), (c, e), GREEN if d["label"] != "person" else YELLOW, 1, cv2.LINE_AA)
        title = role.name.replace("_", " ")
        cv2.rectangle(view, (0, 0), (int(len(title) * 8.5 + 18), 22), (25, 18, 14), -1)
        label(view, title, 6, 16, 0.41)
        image[y : y + h, x : x + w] = view

    tile(View.FRONT, 20, 56, 752)
    for i, role in enumerate((View.FRONT_LEFT, View.LEFT, View.REAR_LEFT, View.FRONT_RIGHT, View.RIGHT, View.REAR_RIGHT)):
        tile(role, 20 + 252 * (i % 3), 439 + 129 * (i // 3), 246)
    canvas=image
    image=canvas.copy()
    center = np.array([1022, 426])

    def local(x, y):
        return tuple(np.rint(center - np.array([y, x]) * 8.2).astype(int))

    cv2.rectangle(image, (788, 56), (1260, 690), (35, 26, 20), -1)
    label(image, "TRACKS   /   TOP VIEW", 806, 85, 0.51)
    for radius in (10, 20, 30):
        cv2.ellipse(image, tuple(center), (int(8.2 * radius), int(8.2 * radius)), 0, 0, 360, (54, 44, 35), 1, cv2.LINE_AA)
        label(image, str(radius) + "m", 1028, 426 - int(radius * 8.2), 0.37, DIM)
    c, s = math.cos(obs["heading"]), math.sin(obs["heading"])
    route = (obs["route"][:, :2] - obs["pos"]) @ np.array([[c, -s], [s, c]])
    pts = [local(x, y) for x, y in route if -28.0 < x < 37.0 and abs(y) < 26.0]
    if len(pts) > 1:
        cv2.polylines(image, [np.array(pts, np.int32)], False, (130, 111, 65), 2, cv2.LINE_AA)
    cv2.rectangle(image, local(2.2, 1.0), local(-2.2, -1.0), BLUE, -1)
    for tr in obs["bev_tracks"]:
        if not tr.confirmed or not (-27.0 < tr.x < 36.0 and abs(tr.y) < 24.0):
            continue
        pt = local(tr.x, tr.y)
        col = YELLOW if tr.misses or tr.tag == "person" else GREEN
        cv2.circle(image, pt, round(min(40.0, 8.2 * tr.sigma_m)), col, 1, cv2.LINE_AA)
        cv2.circle(image, pt, 4, col, -1, cv2.LINE_AA)
        cv2.arrowedLine(image, pt, local(tr.x + 0.55 * tr.vx, tr.y + 0.55 * tr.vy), col, 1, cv2.LINE_AA)
        label(image, f"{tr.track_id}  {tr.range_m:.1f}m", min(1160,pt[0] + 7), max(110,pt[1] - 9), 0.36, col)
    canvas[56:691,788:1261]=image[56:691,788:1261]
    image=canvas
    label(image, "Circles show estimated position uncertainty", 806, 671, 0.43, DIM)
    cv2.rectangle(image, (20, 707), (1260, 708), (62, 47, 38), -1)
    for i, (title, value, color) in enumerate(
        (
            ("SPEED", f"{obs['speed']:.1f} m/s", TEXT),
            ("MODEL ACCELERATION", f"{action.accel_mps2:+.2f} m/s2", YELLOW if action.accel_mps2 < -0.2 else GREEN),
            ("CONFIRMED TRACKS", str(sum(t.confirmed for t in obs["bev_tracks"])), TEXT),
            ("RESEARCH ONLY", "Simulation  /  5 Hz video", BLUE),
        )
    ):
        label(image, title, 22 + 309 * i, 735, 0.44, DIM)
        label(image, value, 22 + 309 * i, 772, 0.69, color)
    return image
