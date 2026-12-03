"""Approach and hold at the base end-pose error corners (USER 11-24 "Planner checks the 8 corners"): with a pre-grasp base_move the planner's clearance evaluator (planners/approach._Check)
sweeps the legs and builds the hold scene at grasp_rows.corners() of the MEASURED box of the card entry (the job's lookup); without one it checks the nominal pose only."""
import json
import types

import numpy as np
import pytest

from world_model.v2.backends import grasp_rows as GR
from world_model.v2.planners import approach as AP

BOX = dict(dx_m=[-0.002, 0.002], dy_m=[-0.003, 0.003], dyaw_deg=[-0.2, 0.2])
COV = dict(n_segments_max=4, line_m_max=1.0, turn_deg_max=180.0)
ROUTE = (("line", 0.3), ("turn", 30.0))
SIDES = ("left", "right")


class Backend:
    CLEARANCE_MIN = 0.005

    def __init__(self):
        self.poses = []

    def start_pose(self, world):
        return (1.0, 2.0, 0.5)

    def sweep(self, world, poses, **kw):
        self.poses.append(tuple(poses[0][1:]))
        return dict(min_dist=1.0, worst=dict(seg=0, pair=["a", "b"], group="robot", pose=list(poses[0][1:])))


def _inp(pre_base):
    wp = types.SimpleNamespace(pre_base=pre_base)
    return types.SimpleNamespace(world=object(), wp=wp, q0={s: np.zeros(7) for s in SIDES})


def _card(tmp_path, monkeypatch):
    p = tmp_path / "C.json"
    p.write_text(json.dumps({"per": {"tucked/0.25": dict(box=BOX, valid=True, U_kinds=[], n=10, covered=COV)}}))
    monkeypatch.setattr(GR, "CARD", p)


def _chk(inp, be):
    chk = AP._Check(inp, be, 0.005, {s: np.zeros(7) for s in SIDES})
    chk._self = types.SimpleNamespace(min_dist=lambda Q, idx, frac: (9.0, None))
    return chk


def test_travel_sweep_at_every_corner(tmp_path, monkeypatch):
    _card(tmp_path, monkeypatch)
    be = Backend()
    chk = _chk(_inp(((ROUTE, 0.25, "tucked"),)), be)
    Q = {s: np.zeros((3, 7)) for s in SIDES}
    chk.path(Q, 1.0, "travel pose -> pre-grasp pose")
    want = {(1.0 + dx, 2.0 + dy, 0.5 + np.radians(yaw)) for dx, dy, yaw in GR.corners({k: tuple(v) for k, v in BOX.items()})}
    assert len(be.poses) == 9 and {tuple(round(v, 12) for v in p) for p in be.poses} == {tuple(round(float(v), 12) for v in p) for p in want}


def test_hold_scene_at_every_corner(tmp_path, monkeypatch):
    _card(tmp_path, monkeypatch)
    seen = []

    class Pairs:
        floor = None

        def __init__(self, inp, ex=(0.0, 0.0, 0.0)):
            seen.append(tuple(ex))

        def own_tab_at_hold(self, Q, frac):
            return 0.01

        def path(self, Q, idx, frac, clr):
            return (0.1, 0.2, ["a", "b"], clr)

    monkeypatch.setattr(AP, "_Pairs", Pairs)
    chk = _chk(_inp(((ROUTE, 0.25, "tucked"),)), Backend())
    Q = {s: np.zeros((3, 7)) for s in SIDES}
    chk.final_path(Q, 1.0, "final", hold_state=True)
    assert sorted(seen) == sorted(GR.corners({k: tuple(v) for k, v in BOX.items()})) and len(seen) == 9


def test_no_pre_base_is_nominal_only(monkeypatch):
    be = Backend()
    chk = _chk(_inp(()), be)
    Q = {s: np.zeros((3, 7)) for s in SIDES}
    chk.path(Q, 1.0, "travel pose -> pre-grasp pose")
    assert chk.corners == [(0.0, 0.0, 0.0)] and be.poses == [(1.0, 2.0, 0.5)]


def test_card_missing_refuses_at_planning(tmp_path, monkeypatch):
    monkeypatch.setattr(GR, "CARD", tmp_path / "nope.json")
    with pytest.raises(AP.CCP.PlanRefused) as e:
        _chk(_inp(((ROUTE, 0.25, "tucked"),)), Backend())
    assert e.value.info["reason"] == "missing_card"
