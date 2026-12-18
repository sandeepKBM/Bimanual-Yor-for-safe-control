"""nyu_hold's free claw tilt (the planners' model: HPP solves each claw's tilt in -10..+30 deg) and the tools' default (2026-12-15).  No physics: the solve itself runs in tests/sim/test_ac_integration.py.
PYTHONPATH=. python -m pytest -q world_model/v2/tests/fast/test_nyu_hold_free_tilt.py"""
import pytest

from world_model.v2.backends import hpp_scene as HS
from world_model.v2.backends import model_query as MQ
from world_model.v2.backends import reach_map as RM
from world_model.v2.backends.carry import nyu_hold as NH


def test_the_tilt_range_is_hpps_and_the_grid_covers_it_with_zero():
    assert tuple(NH.TILT_RANGE_DEG) == tuple(HS.TILT_RANGE_DEG) == (-10.0, 30.0)
    g = NH.tilt_grid()
    assert g[0] == -10.0 and g[-1] == 30.0 and 0.0 in g and g == sorted(g) and len(g) == 41 and NH.TILT_STEP_DEG == 1.0           # USER 2026-12-15: 1 degree
    c = NH.tilt_grid(NH.TILT_COARSE_STEP_DEG)
    assert len(c) == 9 and set(c) <= set(g)


def test_the_jitted_opening_equals_hold_opening_at_every_tilt():
    w = NH.SC.BoxWorld()
    for p in (-10.0, -3.0, 0.0, 1.0, 18.0, 30.0):
        a = NH._fast_opening(w, NH.SHIFT_M, p)
        b = NH.hold_opening(NH.SC.TAB_Z, NH.SHIFT_M, **NH._opening_kw(w, p))
        assert abs(a["theta"] - b["theta"]) < 1e-12 and abs(a["frac"] - b["frac"]) < 1e-9, (p, a, b)


def test_grasp_norm_reads_free_and_per_claw_tilts_and_keeps_the_default():
    assert NH._grasp_norm(None) is None and NH._grasp_norm(dict(side="same", roll_deg=None, pitch_deg=0.0)) is None
    assert NH._grasp_norm(dict(pitch_deg="free")) == ("same", None, "free")
    assert NH._grasp_norm(dict(pitch_deg=dict(left=18.65, right=-8.4))) == ("same", None, dict(left=18.65, right=-8.4))
    assert NH._grasp_norm(dict(pitch_deg=dict(left=0, right=0))) is not None                  # a per-claw dict is never "the default"
    assert NH._grasp_norm(dict(side="swap", pitch_deg=5)) == ("swap", None, 5.0)


def test_the_hold_cache_keys_differ_per_tilt_mode():
    w = NH.SC.BoxWorld()
    keys = {NH._hold_key(w, g) for g in (None, dict(pitch_deg="free"), dict(pitch_deg=dict(left=18.65, right=-8.4)), dict(pitch_deg=10.0), dict(pitch_deg=dict(left=0.0, right=10.0)))}
    assert len(keys) == 5


def test_the_opening_keywords_follow_the_tilt_and_the_world():
    w = NH.SC.BoxWorld()
    assert NH._opening_kw(None, 0.0) == {} and NH._opening_kw(None, 7.5) == dict(pitch=7.5)
    kw = NH._opening_kw(w, 12.0)
    assert kw["pitch"] == 12.0 and kw["grasp_y"] == w.grasp_y and kw["tab_outer"] == getattr(w, "tab_outer_y", 0.21)


def test_the_tools_default_to_the_free_tilt(monkeypatch):
    seen = []
    monkeypatch.setattr(NH, "hold_report", lambda w, grasp=None, base_pose=None, deadline=None: seen.append(grasp) or dict(ok=False, evidence=dict(step="x")))
    MQ._hold_one(NH, object(), None, None, None)                                                # no grasp named: the planner's model
    MQ._hold_one(NH, object(), None, None, dict(side="same", roll_deg=0, pitch_deg=3.0))        # a named tilt stays fixed
    assert seen[0] == dict(side="same", roll_deg=None, pitch_deg="free") and seen[1]["pitch_deg"] == 3.0
    assert MQ._grasp(dict(side="same"))["pitch_deg"] == "free" and MQ._grasp(dict(pitch_deg=None))["pitch_deg"] == "free" and MQ._grasp(dict(pitch_deg=4))["pitch_deg"] == 4
    p = MQ._parse(dict(query="grasp_room", base_pose=[0, 0, 0], side="same"))[1]
    assert p["grasp"]["pitch_deg"] == "free"


def test_the_reach_map_cells_are_solved_with_the_free_tilt_and_cached_apart(monkeypatch):
    seen = []
    monkeypatch.setattr(NH, "hold_report", lambda w, grasp=None, base_pose=None, deadline=None: seen.append(grasp) or dict(ok=False, evidence=dict(step="ik_joint_limit", sides=[])))
    RM.solve_cell(object(), (0.0, 0.0, 0.0))
    assert seen == [dict(side="same", roll_deg=None, pitch_deg="free")]

    class _GW:
        def key(self):
            return "k"
    assert "tiltfree" in str(RM._cell_dir(_GW(), "box_shelf"))
