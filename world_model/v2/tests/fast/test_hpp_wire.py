"""tests/fast/test_hpp_wire.py -- USER 2026-12-09 "HPP only" (H1.3-H1.5): the recovery programs of an HPP plan, the static rows on an HPP plan's samples, the geometry loop's run step (refusals by name).  No HPP env, no sim."""
import types

import pytest

from world_model.v2.core.types import PlanRefused
from world_model.v2.runs.carry import geom_loop as GL
from world_model.v2.runs.carry import hpp_carry as HC
from world_model.v2.tests.fast.test_hpp_recovery import _plan


def _cp():
    from world_model.v2.proposer import compile as PC
    return PC.CompiledPlan("box_stand", wp=types.SimpleNamespace(grasp=(), names=()), steps=[], fallback=(), belief={}, goal=dict(end_xy=[0.0, 0.0]))


# ---- recovery programs of an HPP plan
def _steps(*pairs):
    return types.SimpleNamespace(steps=[dict(skill=s, backup=b) for s, b in pairs])


def test_recovery_backups_cover_the_path_and_name_the_gap():
    hp, _ = _plan()
    retreat = ("retreat", 0.05, 0.8)
    out, cover = HC.recovery_backups(_steps(("lift", "retrace"), ("move", "hold"), ("place", "set_down")), hp, retreat)
    assert out["P1"][0] == ("wb_recover", dict(support="counter", region=None)) and cover["P1"]["end"] == "start"
    assert out["P2"][0] == ("wb_stop",)
    assert out["P3"][0] == ("wb_recover", dict(support="shelf", region=None)) and cover["P3"]["end"] == "goal"
    out2, _ = HC.recovery_backups(_steps(("move", "let_go")), hp, retreat)
    assert out2["P2"][0] == ("wb_stop",) and ("weld", False) in out2["P2"] and retreat in out2["P2"]
    with pytest.raises(PlanRefused) as ei:
        HC.recovery_backups(_steps(("move", "hover")), hp, retreat)
    assert ei.value.info["reason"] == "hpp_recovery_not_covered"


def test_recovery_backups_skip_the_grasp_phase_steps():
    hp, _ = _plan()
    cp = types.SimpleNamespace(steps=[dict(skill="base_move", backup="let_go", phase="pre_grasp"), dict(skill="grasp", backup="let_go", phase="grasp"), dict(skill="lift", backup="retrace")])
    out, _ = HC.recovery_backups(cp, hp, ("retreat", 0.05, 0.8))
    assert set(out) == {"P1"}


def test_target_off_the_path_is_not_covered():
    hp, _ = _plan()
    hp.start_support = "elsewhere"                   # a start support the goal id does not match: retrace to "counter" is then off the path
    with pytest.raises(PlanRefused) as ei:
        hp.plan_recovery(__import__("world_model.v2.planners.hpp_recovery", fromlist=["x"]).BranchState("P2", 0.5), __import__("world_model.v2.planners.hpp_recovery", fromlist=["x"]).RecoveryGoal("counter"))
    assert ei.value.info["reason"] == "hpp_recovery_not_covered"


# ---- static rows take the HPP plan's samples
def test_static_cell_hpp_needs_the_plan_samples(monkeypatch):
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import carry_cert as CC
    spec = types.SimpleNamespace(contents=types.SimpleNamespace(m_lo=0.5, m_hi=2.0))
    with pytest.raises(ValueError, match="needs the plan's samples"):
        CC.static_cell("box_stand", (0.5, 2.0), object(), spec=spec)
    seen = {}
    monkeypatch.setattr(HS, "admit", lambda task, world, lo, hi, ps, be: (seen.update(args=(task, lo, hi, ps, be)), dict(action="two arms", a_admit=1.0))[1])
    out = CC.static_cell("box_stand", (0.5, 2.0), "W", spec=spec, hpp=("PS", "BE"))
    assert seen["args"] == ("box_stand", 0.5, 2.0, "PS", "BE") and out["hpp"]["rows_not_covered"]


def test_rows_lists_are_stated():
    from world_model.v2.backends import hpp_static as HS
    assert len(HS.ROWS_COVERED) == 3 and any("Rule 1" in x for x in HS.ROWS_NOT_COVERED) and any("pre-grasp" in x for x in HS.ROWS_NOT_COVERED)


# ---- the geometry loop's run step
def test_refusal_codes_and_planner_reason():
    for c in ("hpp_timed_clearance", "claw_tilt_violation", "hpp_error", "hpp_recovery_not_covered", "static", "base_cmd", "planner_refused"):
        assert c in GL.REFUSAL_CODES
    assert GL._planner_reason(["x", "reason=hpp_no_path", "part=P2"]) == "hpp_no_path" and GL._planner_reason(["x"]) is None


def _run_stubs(monkeypatch, pick=(0.1, None), admit=None):
    from world_model.v2.backends import base_envelope as BE
    from world_model.v2.backends import contents_specs as CS
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import probe as P
    from world_model.v2.core import tasks as TK
    row = types.SimpleNamespace(ok=pick[1] is None, why="stub")
    import dataclasses

    @dataclasses.dataclass
    class R:
        name: str = "base_tip"
        ok: bool = True
        why: str = ""
    monkeypatch.setattr(BE, "pick_command_held", lambda task, spec, poses, cmds, src, world=None: (pick[0] if pick[1] is None else None, {cmds[0]: {"base_tip": R(ok=pick[1] is None, why="stub")}}))
    monkeypatch.setattr(HS, "held_poses", lambda segs: ["POSE"])
    monkeypatch.setattr(HS, "weld_continuity", lambda parts: 0.0)
    monkeypatch.setattr(HC, "lift_reach_row", lambda parts: types.SimpleNamespace(ok=True, why="stub", side=None, joint=None, margin_min=None, index=None, guarantee="sampled"))      # the lift row has its own tests (test_shelf_review_1215)
    monkeypatch.setattr(HC, "problem_key_error", lambda pj, key: None)         # the stub plan has no problem.json on disk (review 2026-12-15, item 22)
    monkeypatch.setattr(CS, "upper_spec", lambda *a, **k: "SPEC")
    monkeypatch.setattr(GW, "point_world", lambda gw: "POINT")
    monkeypatch.setattr(P, "prior_contents", lambda t: (0.5, 5.0))
    monkeypatch.setattr(TK, "fixed_task", lambda t: "box")
    if admit is not None:
        monkeypatch.setattr(HS, "admit_plan", lambda *a, **k: ({"planned_path": {}, "planned_path_refused": [], **admit}, "PS", "BE"))


def _cp_hpp():
    plan = types.SimpleNamespace(provenance=dict(problem="/x/problem.json", a_plan=1.0, meta=dict(key="k0", cached=True, total_s=0.1)), segments=[])
    cp = _cp()
    cp.hpp = dict(plan=plan, parts={}, cmd=0.1)
    cp.planner = dict(goal_candidate="c0")
    return cp


def test_run_refuses_by_name_before_anything_moves(monkeypatch):
    td = types.SimpleNamespace(start_support="start_counter", goal_support="counter2", base="swerve")
    log = []
    cp0 = _cp()
    assert HC.run_world("box_stand", 0, None, None, cp0, td=td, static_log=log, probe=False)["refused_by"] == "planner_refused"       # no cp.hpp
    _run_stubs(monkeypatch, pick=(None, "fail"))
    r = HC.run_world("box_stand", 0, None, None, _cp_hpp(), td=td, static_log=log, probe=False)
    assert r["refused_by"] == "base_cmd" and r["outcome"] == "refused"
    _run_stubs(monkeypatch, admit=dict(action="refuse (placement)", a_admit=None, u_nom=9.0, rows={}))
    r = HC.run_world("box_stand", 0, None, None, _cp_hpp(), td=td, static_log=log, probe=False)
    assert r["refused_by"] == "static" and "refuse (placement)" in r["refused"] and log and log[-1]["hpp"]["rows_not_covered"]
    _run_stubs(monkeypatch, admit=dict(action="ok", a_admit=0.5, u_nom=1.0, rows={}, planned_path_refused=[("hpp_obj_tilt", "planned crate tilt 63.9 deg"), ("hpp_closed_chain", "x")]))
    r = HC.run_world("box_stand", 0, None, None, _cp_hpp(), td=td, static_log=log, probe=False)          # the planned path tilts the crate: refused by name before anything moves
    assert r["refused_by"] == "hpp_obj_tilt" and "63.9" in r["refused"] and r["hpp"]["planned_path"]["rows"] == {}


# ---- the mock oracle aims without a closed-chain planner; the probe ids of a plan reach the HPP run
def test_mock_oracle_imports_no_closed_chain():
    import pathlib
    from world_model.v2.proposer import mock as MK
    src = pathlib.Path(MK.__file__).read_text()
    assert "import closed_chain" not in src and "CCP" not in src and "default_waypoint" not in src.replace("closed_chain.default_waypoint_form computed", "")


def test_probe_ids_reads_both_reply_forms():
    assert HC.probe_ids({"probes": ["weigh"]}) == ("weigh",) and HC.probe_ids({"probes": [{"skill": "weigh"}]}) == ("weigh",) and HC.probe_ids({}) == () and HC.probe_ids(None) == ()


def test_one_backup_per_part_refuses_mixed_recovery_skills():
    hp, _ = _plan()
    cp = types.SimpleNamespace(steps=[dict(skill="base_move", backup="retrace"), dict(skill="move", backup="hold")])
    with pytest.raises(PlanRefused) as ei:
        HC.recovery_backups(cp, hp, ("retreat",))
    assert ei.value.info["reason"] == "hpp_recovery_not_covered" and ei.value.info["part"] == "P2"


def test_recovery_hold_times_are_tagged_user():
    a = HC.assumptions()
    assert all(a[k]["tag"].startswith("USER 2026-12-10") for k in ("HOLD_S", "SETTLE_S", "RELEASE_HOLD_S"))


# ---- planned-path rows (USER 2026-12-10 carry-path fixes): closed chain of the timed arm references, planned crate tilt, waypoint jumps
def _timed_segs(left, right, tilt_deg=None, n=60):
    """synthetic timed carry segments (the shape hpp_plan.segments gives): part P2, refs left / right (n, 7), full_q whose last 7 columns are the crate pose."""
    import numpy as np
    fq = np.zeros((n, 27))
    fq[:, -1] = 1.0
    if tilt_deg is not None:
        a = np.radians(np.asarray(tilt_deg, float)) / 2.0
        fq[:, -4], fq[:, -1] = np.sin(a), np.cos(a)
    refs = dict(t=np.arange(n) * 0.005, left=np.asarray(left, float), right=np.asarray(right, float))
    return [types.SimpleNamespace(meta=dict(part="P2", phases=[("wb_track", refs, 1.0)], full_q=fq))]


def _arm_rows(task="box_stand"):
    import numpy as np
    from world_model.v2.robots.nero_arm import travel_pose as AP
    L = np.tile(np.asarray(AP.TUCKED_Q["left"], float), (60, 1))
    R = np.tile(np.asarray(AP.TUCKED_Q["right"], float), (60, 1))
    return L, R


def test_planned_path_rows_pass_a_still_level_hold():
    from world_model.v2.backends import hpp_static as HS
    L, R = _arm_rows()
    rows = HS.planned_path_rows("box_stand", _timed_segs(L, R))
    assert rows["closed_chain"].ok and rows["obj_tilt"].ok and rows["closed_chain"].worst["dpos_max"] < 1e-9


def test_planned_path_rows_refuse_an_arm_that_leaves_the_chain_and_a_tilted_crate():
    from world_model.v2.backends import hpp_static as HS
    L, R = _arm_rows()
    R2 = R.copy()
    R2[30:, 0] += 1.0                                          # the right arm turns on its own: the object pose it implies leaves the left arm's
    rows = HS.planned_path_rows("box_stand", _timed_segs(L, R2))
    assert not rows["closed_chain"].ok and rows["closed_chain"].assumptions["worst_part"] == "P2" and rows["obj_tilt"].ok
    rows = HS.planned_path_rows("box_stand", _timed_segs(L, R, tilt_deg=[0.0] * 30 + [40.0] * 30))
    assert not rows["obj_tilt"].ok and rows["closed_chain"].ok and rows["obj_tilt"].worst["tilt_deg"] > 39.0
    assert set(HS.PLANNED_REFUSAL.values()) <= set(GL.REFUSAL_CODES)


def test_time_part_refuses_a_waypoint_jump_in_a_carry_part():
    import numpy as np
    from world_model.v2.planners import hpp_plan as HP
    q = np.zeros((40, 18))
    q[:, 4:18] = np.linspace(0.0, 0.2, 40)[:, None]
    q[:, 3] = 0.3
    qj = q.copy()
    qj[20:, 4] += 1.5                                           # one arm joint jumps 1.5 rad between consecutive waypoints
    with pytest.raises(PlanRefused) as ei:
        HP._knots(dict(q=qj, hpp_q=np.zeros((40, 27))), "P2")
    assert ei.value.info["reason"] == "hpp_waypoint_jump"
    HP._knots(dict(q=q, hpp_q=np.zeros((40, 27))), "P2")        # the same part without the jump passes


def test_waypoint_step_needs_the_absolute_floor_to_be_a_jump():
    """USER-approved ASSUMED 2026-12-15: > JUMP_FACTOR x median AND > JUMP_ABS_RAD.  Median step 1e-4 rad: a 0.002 rad step passes, a 0.3 rad step is refused."""
    import numpy as np
    from world_model.v2.planners import hpp_plan as HP
    assert HP.JUMP_ABS_RAD == 0.05
    q = np.zeros((40, 18))
    q[:, 4:18] = (np.arange(40) * 1e-4)[:, None]
    q[:, 3] = 0.3
    for step, ok in ((0.002, True), (0.3, False)):
        qj = q.copy()
        qj[20:, 4] += step
        if ok:
            HP._knots(dict(q=qj, hpp_q=np.zeros((40, 27))), "P2")
        else:
            with pytest.raises(PlanRefused) as ei:
                HP._knots(dict(q=qj, hpp_q=np.zeros((40, 27))), "P2")
            assert ei.value.info["reason"] == "hpp_waypoint_jump"


def test_server_jump_abs_floor_is_the_planner_one():
    import pathlib
    import re
    from world_model.v2.planners import hpp_plan as HP
    src = (pathlib.Path(HP.__file__).parent / "hpp" / "server.py").read_text()
    assert float(re.search(r"^JUMP_ABS_RAD = ([0-9.]+)", src, re.M).group(1)) == HP.JUMP_ABS_RAD


def test_server_jump_factor_is_the_planner_one():
    import pathlib
    import re
    from world_model.v2.planners import hpp_plan as HP
    src = (pathlib.Path(HP.__file__).parent / "hpp" / "server.py").read_text()
    assert float(re.search(r"^JUMP_FACTOR = ([0-9.]+)", src, re.M).group(1)) == HP.JUMP_FACTOR


def test_planned_path_rows_refuse_a_timed_sample_outside_the_mjcf_joint_limits():
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.robots.nero_arm import config as C
    L, R = _arm_rows()
    assert HS.planned_path_rows("box_stand", _timed_segs(L, R))["joint_limits"].ok
    L2 = L.copy()
    L2[40:45, 6] = C.URDF_LIMITS[6, 1] + 0.02                  # left j7 over its upper limit for 5 samples (the 2026-12-10 B4 finding: 0.013-0.033 rad)
    r = HS.planned_path_rows("box_stand", _timed_segs(L2, R))["joint_limits"]
    assert not r.ok and r.worst["side"] == "left" and r.worst["joint"] == 7 and abs(r.margin + 0.02) < 1e-9 and HS.PLANNED_REFUSAL["joint_limits"] in GL.REFUSAL_CODES
    L3 = L.copy()
    L3[10, 6] = C.URDF_LIMITS[6, 1]                           # exactly on the limit: inside (no inset invented)
    assert HS.planned_path_rows("box_stand", _timed_segs(L3, R))["joint_limits"].ok
    for over, ok in ((4e-4, True), (6e-4, False)):             # USER 2026-12-14: 3 decimals -- an overshoot that rounds to 0.000 rad passes, one that rounds to 0.001 rad is refused
        L3[10, 6] = C.URDF_LIMITS[6, 1] + over
        assert HS.planned_path_rows("box_stand", _timed_segs(L3, R))["joint_limits"].ok is ok
