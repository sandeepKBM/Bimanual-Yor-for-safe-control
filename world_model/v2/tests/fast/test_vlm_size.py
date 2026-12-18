"""Pure helpers of runs/house/pick/vlm_size.py (no physics, no model call)."""
import math

import numpy as np

from world_model.v2.runs.house.pick import vlm_size as V


def test_parse_takes_last_json_object_and_sorts_footprint():
    t = 'first {"length_mm": 1, "width_mm": 2, "height_mm": 3} then {"object": "cube", "length_mm": 40, "width_mm": 52, "height_mm": 60}'
    a, err = V.parse_answer(t)
    assert err is None and a["object"] == "cube" and a["dims"] == [52.0, 40.0, 60.0]


def test_parse_rejects_missing_or_absurd():
    assert V.parse_answer("no json")[0] is None
    assert V.parse_answer('{"length_mm": 0, "width_mm": 5, "height_mm": 5}')[0] is None
    assert V.parse_answer('{"length_mm": "x", "width_mm": 5, "height_mm": 5}')[0] is None
    assert V.parse_answer('{"length_mm": 99999, "width_mm": 5, "height_mm": 5}')[0] is None


def test_protrusion_sign_and_yaw():
    W = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0], [0.0, 0.05, 0.0]])
    assert V.protrusion(W, [0, 0, 0], [0.12, 0.06, 0.01], 0.0) < 0           # inside
    assert abs(V.protrusion(W, [0, 0, 0], [0.08, 0.06, 0.01], 0.0) - 0.02) < 1e-12   # sticks out 2 cm along x
    assert V.protrusion(W, [0, 0, 0], [0.12, 0.06, 0.01], math.pi / 2) > 0   # rotated box no longer holds the +-0.1 m points


def test_place_box_extends_away_from_camera_and_keeps_top():
    vis = dict(extent=[0.05, 0.05, 0.10], centroid=[1.0, 0.0, 0.5], yaw=0.0, top_z=0.8)
    ctr, half, yaw = V.place_box(vis, [0.07, 0.05, 0.12], [0.0, 0.0])     # camera at -x: v = +x, the extra 2 cm goes +x
    assert abs(ctr[0] - 1.01) < 1e-12 and abs(ctr[1]) < 1e-12 and abs(ctr[2] - (0.8 - 0.06)) < 1e-12
    assert np.allclose(half, [0.035, 0.025, 0.06]) and yaw == 0.0


def test_stat_and_pad():
    assert V.stat([1.0, 2.0, 3.0])["max"] == 3.0
    assert V.pad_of([]) == 0.0 and V.pad_of([-0.1, -0.2]) == 0.0 and V.pad_of([-0.1, 0.004]) == 0.004
