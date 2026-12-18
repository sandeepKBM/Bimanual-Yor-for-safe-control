"""backends/lift_reach.py against the episode's own numbers (2026-12-15, shelf review item 26).  SIMULATION ONLY, CPU, no network.

  test_row_equals_the_episodes_path   per world (box_shelf world 9: the lift reaches a joint limit; world 2: it does not): check() on the episode's hold pose gives the same IK miss and the same smallest joint margin
                                      as CarryEpisode._add_path (track path_ik_err_max / path_q_margin_min), and the same verdict as carry's path_unreachable
  test_lift_height_is_the_cards     the card's zc and the row's zc are the one function
"""
import numpy as np
import pytest

from world_model.v2.backends import lift_reach as LR
from world_model.v2.runs import end_error_card as E


def _setup(world_ix):
    old = E.WORLDS_BY_TASK["box_shelf"]
    E.WORLDS_BY_TASK["box_shelf"] = (world_ix,)            # world 9 is not in the v2 list of the shelf card (it is the lift_unreachable world)
    E.set_task("box_shelf")
    try:
        job = next(j for j in E.jobs(families=("G",), arms=("loaded",), cmds=(0.1,)) if j["world"] == world_ix)
        return E._setup(job)
    finally:
        E.set_task("box_stand")
        E.WORLDS_BY_TASK["box_shelf"] = old


@pytest.mark.parametrize("world_ix, reachable", [(9, False), (2, True)])
def test_row_equals_the_episodes_path(world_ix, reachable):
    E._lazy()
    S = _setup(world_ix)
    world, zc = S["world"], S["zc"]
    from world_model.v2.backends.carry import carry as CR
    E.set_task("box_shelf")
    try:
        ep = CR.CarryEpisode(world, base="swerve", goal_support=E.TK.task("box_shelf").goal_support, start="held", m_hat=float(world.contents_kg), fric_comp=True, weld_solref=E.CC.WELD_STIFF, strict_claw=True)
        q0 = {s: np.asarray(ep.q0[s], float).copy() for s in LR.SIDES}
        for s in LR.SIDES:
            ep._add_path(s, 0.0, 1.0, np.array([0.0, 0.0, zc]))
        r = LR.check("box_shelf", world, q0, zc=zc)
    finally:
        E.set_task("box_stand")
    tr = ep.track
    assert r.ik_err_max == pytest.approx(tr["path_ik_err_max"], abs=1e-9)
    assert r.margin_min == pytest.approx(tr["path_q_margin_min"], abs=1e-6)               # the worst arm of both worlds is the one with the smallest margin
    assert r.ok == (int(tr["path_unreachable"]) == 0) == reachable, (r, tr["path_unreachable"])
    assert (r.margin_min is not None) and r.guarantee == "sampled"


def test_lift_height_is_the_cards():
    E._lazy()
    S = _setup(2)
    E.set_task("box_shelf")
    try:
        from world_model.v2.planners.waypoint_plan import CLEAR_M
        from world_model.v2.core import tasks as TK
        assert E._lift_zc(S["world"]) == pytest.approx(LR.lift_height(S["world"], "box_shelf", CLEAR_M[TK.task("box_shelf").kind])) == pytest.approx(S["zc"])
    finally:
        E.set_task("box_stand")


@pytest.mark.parametrize("task", ["box_stand", "box_shelf"])
def test_nominal_world_of_each_grasp_task_has_a_reachable_lift(task):
    """the row runs for every grasp task (runs/carry/hpp_carry): no exception, and the nominal world's lift is reachable from its hold pose."""
    from world_model.v2.backends import base_sweep as BSW
    w = BSW.world_default(task)
    from world_model.v2.planners.waypoint_plan import CLEAR_M
    from world_model.v2.core import tasks as TK
    r = LR.check(task, w, {s: np.asarray(q, float) for s, q in BSW.hold_q(w).items()}, LR.lift_height(w, task, CLEAR_M[TK.task(task).kind]))
    assert r.ok and r.zc > 0.0 and r.margin_min > 0.0, r
