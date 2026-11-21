"""USER 11-21: a plan with NO pre-grasp base_move does not read the end-pose error card: grasp rows = the nominal scene pose only (n = 1).  With a pre-grasp move the card is read as before.
SIMULATION ONLY, CPU; the heavy geometry (planning world, approach, sweep, hold report) is monkeypatched."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np

from world_model.v2.adapters import grasp_rows as GR
from world_model.v2.stack.planners import approach as AP
from world_model.v2.stack.planners import closed_chain as CCP

HUGE = dict(dx_m=[-5.0, 5.0], dy_m=[-5.0, 5.0], dyaw_deg=[-90.0, 90.0])


class _BE:
    CLEARANCE_MIN = 0.005
    def start_pose(self, wpl):
        return (1.0, 2.0, 0.0)


def _patch(monkeypatch, seen):
    q = {"left": np.zeros((2, 7)), "right": np.zeros((2, 7))}
    pc = SimpleNamespace(q=q)
    monkeypatch.setattr(CCP, "planning_world", lambda w, wp: SimpleNamespace(base_dpose=(0.0, 0.0, 0.0)))
    monkeypatch.setattr(CCP, "inputs_for_world", lambda t, w, wp: None)
    monkeypatch.setattr(AP, "approach_for", lambda inp: SimpleNamespace(final=pc, to_pre=None, claw_open=1.0))
    monkeypatch.setattr(AP, "_stride_idx", lambda q: slice(None))
    monkeypatch.setattr(GR, "_shifted_sweep", lambda be, wpl, Q, p, ex, lr, claw, skip=None, **kw: (seen.append(tuple(ex)) or dict(min_dist=0.1, worst=dict(group="g", pair=("a", "b")))))
    monkeypatch.setattr(GR, "_hold_report", lambda *a: dict(ok=True, clear_min_m=0.1, pair=None, evidence=None))
    monkeypatch.setattr(GR, "grasp_capture", lambda *a, **k: None)


def _wp(pre):
    wp = CCP.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",))
    wp = dataclasses.replace(wp, grasp=(("same", None, 0.0),))
    return dataclasses.replace(wp, pre_base=pre) if pre else wp


def test_no_pre_base_nominal_only_card_not_read(tmp_path, monkeypatch):
    seen = []
    _patch(monkeypatch, seen)
    big = tmp_path / "CARD.json"
    big.write_text(json.dumps(dict(box=HUGE)))
    for card in (str(big), str(tmp_path / "no_such.json")):
        seen.clear()
        rows = GR.grasp_rows(object(), _wp(None), base_box=None, task="t", backend=_BE(), card_path=card)
        assert [r["name"] for r in rows] == ["grasp_approach", "grasp_hold"] and all(r["ok"] for r in rows)
        assert set(seen) == {(0.0, 0.0, 0.0)}
        for r in rows:
            a = r["assumptions"]
            assert a["n_corners"] == 1 and [tuple(c) for c in a["corners"]] == [(0.0, 0.0, 0.0)] and r["n"] == 1
            assert a["box_tag"].startswith("MODEL (USER 11-21)") and a["box"] == dict(dx_m=[0.0, 0.0], dy_m=[0.0, 0.0], dyaw_deg=[0.0, 0.0])
            assert "n = 1 pose" in a["guarantee_note"]


def test_with_pre_base_card_is_read(tmp_path, monkeypatch):
    seen = []
    _patch(monkeypatch, seen)
    pre = (((("line", 0.05),), "L1", "tucked"),)
    rows = GR.grasp_rows(object(), _wp(pre), base_box=None, task="t", backend=_BE(), card_path=str(tmp_path / "no_such.json"))
    assert all((not r["ok"]) and r["worst"]["reason"] == "missing_card" for r in rows) and not seen
