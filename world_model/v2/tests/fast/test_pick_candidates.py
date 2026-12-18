"""planners/pick_grasp.py candidate generation (pure numpy, no scene).  The palm front relative to the TCP (-0.029 m) is the value measured from the compiled NYU gripper
collision hulls (PickClearance.hand_extents on the NERO scene); the sim test measures it again."""
import math

import numpy as np

from world_model.v2.planners import pick_grasp as PG

HAND = PG.hand_geom(-0.029)
CFG = PG.PickCfg(side_rolls_deg=(), depth_shallower_m=(), tilts_deg=())          # the base candidate set (tangent / vertical side closing; the roll and depth variants are tested below)
CFG_X = PG.PickCfg(tilts_deg=())          # the roll / depth variants only
CFG_T = PG.PickCfg(side_rolls_deg=(), depth_shallower_m=())      # the tilted pinch only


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


def test_roll_and_shallower_depth_variants():
    half = (0.04, 0.04, 0.05)
    base, st0 = PG.generate_single(tgt(half), HAND, CFG)
    cands, st = PG.generate_single(tgt(half), HAND, CFG_X)
    rolls = [c for c in cands if " roll" in c.label]
    assert len(rolls) == 4 * len(CFG_X.side_rolls_deg) and st["n_generated"] >= st0["n_generated"] + len(rolls)
    for c in rolls:
        a, cl, p = c.poses["any"]
        r = math.radians(float(c.label.split("roll")[1].split()[0]))
        tang = np.cross([0, 0, 1.0], a)
        assert abs(a[2]) < 1e-12 and abs(np.linalg.norm(cl) - 1) < 1e-12 and abs(a @ cl) < 1e-12      # the closing axis stays perpendicular to the approach axis
        assert np.allclose(cl, math.cos(r) * tang + math.sin(r) * np.array([0, 0, 1.0]))
    half = (0.02, 0.02, 0.10)                      # a slim tall object: shallower candidates exist (the mug above is too short to keep the pad overlap)
    cands, _ = PG.generate_single(tgt(half), HAND, CFG_X)
    deps = [c for c in cands if " depth-" in c.label]
    assert deps
    for c in deps:
        b = next(x for x in cands if x.label == c.label.split(" depth-")[0])
        assert abs(c.depth - (b.depth - 0.04)) < 1e-12
        assert np.allclose(c.poses["any"][2], b.poses["any"][2] - b.poses["any"][0] * 0.04)    # moved back along the approach axis
        assert np.allclose(c.poses["any"][1], b.poses["any"][1]) and c.width == b.width
        ext = 2 * half[2] if abs(b.poses["any"][0][2]) > 0.5 else 2 * half[0]
        assert min(ext, HAND.tip_rel + c.depth) >= CFG_X.pad_overlap_min_m - 1e-12                   # the pad overlap holds
    for c in cands:
        assert c.cid == cands.index(c)


def test_tilted_pinch_family():
    half = (0.025, 0.025, 0.03)                    # a 5 cm cube
    t = tgt(half, yaw=0.3)
    cands, st = PG.generate_single(t, HAND, CFG_T)
    tilt = [c for c in cands if c.kind == "tilt"]
    assert tilt and len(cands) == len(tilt) + len([c for c in cands if c.kind != "tilt"])
    assert len(tilt) == len(CFG_T.tilts_deg) * len(CFG_T.tilt_azimuths_deg) * len(CFG_T.tilt_tip_heights_m)       # the 5 cm cube fits the pinch at every azimuth
    zc = t.center[2] - half[2]                     # the support under the cube
    for c in tilt:
        a, cl, p = c.poses["any"]
        assert abs(np.linalg.norm(a) - 1) < 1e-12 and a[2] < 0 and abs(cl[2]) < 1e-12 and abs(a @ cl) < 1e-12      # approach points down and forward, the jaws are horizontal
        tdeg = math.degrees(math.acos(-a[2]))
        assert any(abs(tdeg - x) < 1e-9 for x in CFG_T.tilts_deg)
        h = float(c.label.split("tip+")[1]) * 1e-3
        tip = p + a * HAND.tip_rel                 # the fingertip point the candidate puts over the cube centre
        assert np.allclose(tip[:2], t.center[:2], atol=1e-12)
        assert abs(tip[2] - (zc + h + CFG_T.finger_half_thickness_m * math.sin(math.radians(tdeg)))) < 1e-12      # set from the SUPPORT, not from the box centre
        assert c.width <= PG.max_pinch_width(HAND, CFG_T) + 1e-12
    big, st = PG.generate_single(tgt((0.15, 0.15, 0.075)), HAND, CFG_T)
    assert big == [] and st["n_nofit"] == st["n_generated"]          # too wide for the pinch at every azimuth: no candidate


def test_candidate_stages_base_then_variants_then_tilt(monkeypatch):
    """plan_pick plans the base set first; the roll / depth variants only after a refusal, the tilted pinch only after that; a refusal is the base set's."""
    calls = []

    def fake(plan_at):
        def f(model, data, target, arms, cfg):
            stage = (bool(cfg.side_rolls_deg or cfg.depth_shallower_m), bool(cfg.tilts_deg))
            calls.append(stage)
            if stage == plan_at:
                r = object.__new__(PG.GraspPlan)
                r.grasp = {}
                return r
            return PG.PickRefusal("COLLISION", f"refused at {stage}", {})
        return f
    for plan_at, want_set, want_calls in (((False, False), "base", [(False, False)]),
                                          ((True, False), "fallback: roll / depth variants (ASSUMED)", [(False, False), (True, False)]),
                                          ((False, True), "fallback: tilted pinch (ASSUMED)", [(False, False), (True, False), (False, True)])):
        calls.clear()
        monkeypatch.setattr(PG, "_plan_pick", fake(plan_at))
        r = PG.plan_pick(None, None, None, ("left",), PG.PickCfg())
        assert r.grasp["candidate_set"] == want_set and calls == want_calls, (plan_at, calls)
    calls.clear()
    monkeypatch.setattr(PG, "_plan_pick", fake((None, None)))
    r = PG.plan_pick(None, None, None, ("left",), PG.PickCfg())
    assert isinstance(r, PG.PickRefusal) and "(False, False)" in r.why and len(calls) == 3        # the refusal is the base set's
    calls.clear()
    r = PG.plan_pick(None, None, None, ("left",), PG.PickCfg(side_rolls_deg=(), depth_shallower_m=(), tilts_deg=()))
    assert isinstance(r, PG.PickRefusal) and calls == [(False, False)]                              # no variants configured: one pass
