"""planner final leg applies the arm-track card like the grasp_approach row (USER 11-23): every sample but the hold must clear CLEARANCE_MIN + the arm geom's final-leg margin, the hold sample CLEARANCE_MIN only.
Stubbed backend + hold-certificate (no MuJoCo): the test pins the rule of _Check.final_path, not a geometry."""
import numpy as np

from world_model.v2.planners import approach as AP
from world_model.v2.robots.nero_arm import arm_track_card as ATC

CLR, MARGIN = 0.005, 0.030
ARM_GEOM = "right_arm_finger2_col4"


class _Pairs:
    """the hold-certificate routine, stubbed: everything clears CLEARANCE_MIN by 1 cm."""
    floor = None
    def path(self, Q, idx, frac, clr):
        return (0.010, clr + 0.010, ["a", "b"], clr)


class _BE:
    """backend.sweep stub: sample i is `dists[i]` from ARM_GEOM's pair; min_dist has the pair's margin subtracted (as the real sweep with pair_margin)."""
    def __init__(self, dists):
        self.dists, self.calls = dists, []
    def sweep(self, world, poses, q_per_pose=None, pair_margin=None, skip_pair=None, **kw):
        n = len(q_per_pose)
        self.calls.append(n)
        d = [self.dists[i] - (0.0 if pair_margin is None else pair_margin(ARM_GEOM)) for i in range(n)]
        k = int(np.argmin(d))
        return dict(min_dist=d[k], worst=dict(pair=[ARM_GEOM, "box_wall_s"], seg=k))


def _check(dists, margin):
    be = _BE(dists)
    c = AP._Check.__new__(AP._Check)
    c.inp, c.be, c.clr, c.clr_path, c.p0, c._pairs, c.n_sweep = type("I", (), {"world": None})(), be, CLR, CLR, (0.0, 0.0, 0.0), {(0.0, 0.0, 0.0): _Pairs()}, 0
    c.corners, c.poses = [(0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0)]                   # no pre-grasp base_move: the nominal pose only
    c.final_pair_margin = None if margin is None else ATC.const_pair_margin(margin)[0]
    return c, be


def _Q(n):
    return {s: np.cumsum(np.full((n, 7), 0.5), axis=0) for s in ("left", "right")}      # 0.5 rad per sample: every sample is swept


def test_final_leg_sample_below_clearance_plus_margin_is_refused():
    c, be = _check([0.020, 0.020, 0.006], MARGIN)                    # 20 mm clears 5 mm, not 5 + 30 mm
    r = c.final_path(_Q(3), 1.0, "final")
    assert not r["ok"] and r["pair"] == [ARM_GEOM, "box_wall_s"] and abs(r["margin_m"] - (0.020 - MARGIN - CLR)) < 1e-12
    assert be.calls == [2]                                           # the hold (last) sample is not in the margin sweep


def test_final_leg_clearing_clearance_plus_margin_is_accepted():
    c, _ = _check([0.040, 0.040, 0.006], MARGIN)
    assert c.final_path(_Q(3), 1.0, "final")["ok"]


def test_hold_sample_needs_clearance_min_only():
    c, be = _check([0.040, 0.040, 0.006], MARGIN)                    # hold 6 mm: > CLEARANCE_MIN, far below CLEARANCE_MIN + margin
    r = c.final_path(_Q(3), 1.0, "final")
    assert r["ok"] and be.calls == [2]


def test_no_card_is_todays_behaviour():
    c, be = _check([0.001, 0.001, 0.001], None)
    r = c.final_path(_Q(3), 1.0, "final")
    assert r["ok"] and be.calls == []                                # the stubbed certificate decides; no backend sweep
