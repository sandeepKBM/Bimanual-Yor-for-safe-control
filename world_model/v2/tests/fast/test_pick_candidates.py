"""planners/pick_grasp.py candidate generation (pure numpy, no scene).  The palm front relative to the TCP (-0.029 m) is the value measured from the compiled NYU gripper
collision hulls (PickClearance.hand_extents on the NERO scene); the sim test measures it again."""
import math

import numpy as np

from world_model.v2.planners import pick_grasp as PG

HAND = PG.hand_geom(-0.029)
CFG = PG.PickCfg()


def tgt(half, yaw=0.0, c=(0.4, -0.2, 0.81)):
    return PG.PickTarget(c, half, yaw, (0.2, 0.3), "")


def test_hand_numbers():
    assert abs(HAND.gap0 - 0.0822) < 1e-3 and HAND.slope > 1.0           # gripper.jaw_gap_m at the TCP, the jaws open as a V
    assert 0.12 < PG.max_pinch_width(HAND, CFG) < 0.13


def test_mug_candidates():
    cands, st = PG.generate_single(tgt((0.04, 0.04, 0.05)), HAND, CFG)
    assert st["n_generated"] == 7 + 8 and st["n_nofit"] == 0 and len(cands) == 15
    top = [c for c in cands if c.kind == "top"]
    assert len(top) == 7
    for c in top:
        a, cl, p = c.poses["any"]
        assert np.allclose(a, [0, 0, -1]) and abs(cl[2]) < 1e-12 and abs(a @ cl) < 1e-12
        assert abs(np.linalg.norm(cl) - 1) < 1e-12
        # TCP depth s below the top face: z = top - s ; the near face is exactly at the open gap = width + 2 clearance, or the palm limit
        assert abs(p[2] - (0.86 - c.depth)) < 1e-9
        need = c.width + 2 * CFG.grasp_clearance_m
        gap_at_face = HAND.gap0 + HAND.slope * (-c.depth)
        assert gap_at_face >= need - 1e-9
    assert abs(top[0].width - 0.08) < 1e-12 and abs(top[0].depth - (-(0.08 + 0.004 - HAND.gap0) / HAND.slope)) < 1e-12
    side = [c for c in cands if c.kind == "side"]
    assert len(side) == 8
    for c in side:
        a, cl, p = c.poses["any"]
        assert abs(a[2]) < 1e-12 and abs(np.linalg.norm(a) - 1) < 1e-12                      # horizontal approach
        # the approach axis points from the face into the object
        assert (np.array([0.4, -0.2, 0.81]) - p) @ a > 0
    R = PG.tool_rotation(*top[0].poses["any"][:2])
    assert np.allclose(R.T @ R, np.eye(3)) and abs(np.linalg.det(R) - 1) < 1e-12


def test_narrower_axis_and_yaw():
    yaw = math.radians(30)
    c, _ = PG.generate_single(tgt((0.03, 0.05, 0.05), yaw=yaw), HAND, PG.PickCfg(yaw_offsets_deg=(0.0,), allow_side=False))
    a, cl, p = c[0].poses["any"]
    assert np.allclose(cl, [math.cos(yaw), math.sin(yaw), 0.0])                              # across the narrower (x) extent, along the box x axis
    assert abs(c[0].width - 0.06) < 1e-12


def test_no_fit_and_squeeze():
    big = tgt((0.15, 0.15, 0.075))
    c, st = PG.generate_single(big, HAND, CFG)
    assert c == [] and st["n_nofit"] == st["n_generated"] == 15 and min(st["widths_nofit"]) > st["max_width_m"]
    sq = PG.generate_squeeze(big, HAND, CFG)
    assert len(sq) == 4
    for cand in sq:
        (a1, _, p1), (a2, _, p2) = cand.poses["left"], cand.poses["right"]
        assert np.allclose(a1, -a2) and abs(np.linalg.norm(p1 - p2) - (cand.width + 2 * (HAND.tip_rel + CFG.grasp_clearance_m))) < 1e-9     # opposite faces, finger tips one clearance short of them
    assert PG.generate_squeeze(big, HAND, CFG, arms=("left",)) == []


def test_pad_overlap_limits_depth():
    assert PG.depth_for_width(0.04, 0.10, HAND, CFG) == -HAND.palm_front_rel - CFG.palm_standoff_m     # narrow object: palm limit
    assert PG.depth_for_width(0.125, 0.10, HAND, CFG) is None                                           # beyond the widest pinch
    assert PG.depth_for_width(0.04, 0.01, HAND, CFG) is None                                            # a 1 cm thick object: pad overlap 1 cm < 2 cm
