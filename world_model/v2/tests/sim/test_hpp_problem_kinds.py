"""tests/sim/test_hpp_problem_kinds.py -- world 0 of every carry task (box, tray2, tray4, tray6, pot, box_behind, tray6_behind, box_stand, box_stand) through
hpp_problem.build_problem and planners/hpp_planner.run with the existing budgets (hpp_problem.BUDGET_S), workers = 1.  The mode is the task's own (TaskDef.grasp): the tasks that
start with the grasp step (box_stand, box_stand) plan it (grasp mode, free arms at approach.TUCKED_Q, parts G0 G1 G2 P1 P2 P3), the others start welded (the robot holds the
object at the sim's hold pose: parts P1 P2 P3).

A task is either SOLVED (every part validated, its sampled stats ok; a fixed-base task keeps the base at the start pose in every part) or REFUSED BY NAME (PlanRefused reason
missing_card | grasp_unreachable (no hold pose at the world's start) | hpp_no_path with the server's reason no_junction / no_path / invalid_path / stats_violation).  An exception,
an "error" refusal of the server (hpp_error) or an unknown reason fails the test.  Each case prints one row: task, outcome, reason, part, solve time.

The swerve tasks box_behind, tray6_behind and box_stand have no `loaded:<task>/<cmd>` entry in the base end-error card, so they refuse missing_card at the build.  The second
test borrows the card margin of box_stand (a TEST value, not a margin of those tasks) to exercise their scenes through the server.
Needs the HPP env (westeros, planners/hpp.HPP_PYTHON).
"""
import pathlib
import time

import numpy as np
import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.core import tasks as TK
from world_model.v2.core.types import PlanRefused
from world_model.v2.envs.table_behind.worlds import behind_world
from world_model.v2.robots.nero_arm import travel_pose as AP
from world_model.v2.planners import hpp_planner as HPL
from world_model.v2.planners.hpp import HPP_PYTHON

pytestmark = pytest.mark.skipif(not pathlib.Path(HPP_PYTHON).exists(), reason="the HPP env is not installed on this host")

TASKS = ("box", "tray2", "tray4", "tray6", "pot", "box_behind", "tray6_behind", "box_stand")
SWERVE_NO_CARD = ("box_behind", "tray6_behind")
CMD = 0.25                                           # the base command of the swerve tasks (a CARD_GRID value; box_stand has its loaded card entry)
SERVER_REASONS = ("no_path", "no_junction", "invalid_path", "stats_violation")


def _case(task, tmp_path):
    """-> dict(task, outcome 'solved' | 'refused', reason, server_reason, part, solve_s, build_s, parts)."""
    t0 = time.time()
    w = behind_world(task, 0)[1]
    grasp = bool(TK.task(task).grasp)
    rec = dict(task=task, grasp_mode=grasp)
    kw = {}
    if grasp:
        try:
            seed_arms = BSW.hold_q(w)                    # a projection guess of the grasp only (HPPPlanner.plan passes it)
        except NH.GraspUnreachable:
            seed_arms = None
            rec["hold_q"] = "grasp_unreachable"
        kw = dict(grasp=True, start_arms=AP.TUCKED_Q, seed_arms=seed_arms)
    try:
        pj = HPR.build_problem(tmp_path, w, BSW, cmd=CMD if TK.task(task).base else None, task=task, **kw)
    except PlanRefused as e:
        return dict(rec, outcome="refused", reason=e.info.get("reason"), server_reason=None, part=e.info.get("part"), solve_s=0.0, build_s=time.time() - t0)
    rec["build_s"] = time.time() - t0
    t1 = time.time()
    try:
        r = HPL.run(pj)
    except PlanRefused as e:
        return dict(rec, outcome="refused", reason=e.info.get("reason"), server_reason=e.info.get("server_reason"), part=e.info.get("part"), solve_s=time.time() - t1)
    return dict(rec, outcome="solved", reason=None, server_reason=None, part=None, solve_s=time.time() - t1, result=r)


def _check(rec, task):
    print(f"\nHPP-KIND {rec['task']:16s} {'grasp' if rec['grasp_mode'] else 'welded':6s} {rec['outcome']:8s} reason={rec['reason']} server={rec['server_reason']} part={rec['part']} "
          f"build_s={rec.get('build_s', 0):.1f} solve_s={rec['solve_s']:.1f} {rec.get('hold_q', '')}")
    if rec["outcome"] == "refused":
        assert rec["reason"] in ("missing_card", "grasp_unreachable", "hpp_no_path"), rec         # hpp_error = an exception in the server or the adapter
        return
    r = rec["result"]
    parts = [k for k in r if k != "_meta"]
    assert {"P1", "P2", "P3"} <= set(parts) and (not rec["grasp_mode"] or {"G0", "G1"} <= set(parts))
    for k in parts:
        assert r[k]["validated"], k
        assert len(r[k]["q"]) >= 2 and r[k]["q"].shape[1] == 18
    if not TK.task(task).base:                                                  # a fixed-base task: the base never moves, in any part
        for k in parts:
            assert np.ptp(r[k]["q"][:, :3], axis=0).max() < 1e-9, k


@pytest.mark.parametrize("task", TASKS)
def test_world0(task, tmp_path):
    rec = _case(task, tmp_path)
    if task in SWERVE_NO_CARD:                         # the card has no loaded:<task>/<cmd> entry: the build refuses first (box_stand also has a world 0 without a hold pose)
        assert rec["outcome"] == "refused" and rec["reason"] == "missing_card"
    _check(rec, task)


@pytest.mark.parametrize("task", SWERVE_NO_CARD)
def test_world0_with_a_test_card_margin(task, tmp_path, monkeypatch):
    orig = BR.carry_tracking_margin
    monkeypatch.setattr(BR, "carry_tracking_margin", lambda cmd, t, route, card_path=None: orig(cmd, "box_stand", route, card_path))
    rec = _case(task, tmp_path)
    assert rec["reason"] != "missing_card"
    _check(rec, task)
