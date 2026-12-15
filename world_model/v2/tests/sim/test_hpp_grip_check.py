"""The weld of an HPP carry waits for the executor's servo check (runs/carry/hpp_carry.close_grasp).  SIMULATION ONLY, CPU."""
import numpy as np
import pytest

from world_model.v2.backends.carry import carry as CR
from world_model.v2.core import tasks as TK
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.executor import executor as EX
from world_model.v2.robots.nero_arm import travel_pose as AP
from world_model.v2.runs.carry import geom_loop as GL
from world_model.v2.runs.carry import hpp_carry as HC

SIDES = ("left", "right")


@pytest.fixture(scope="module")
def world():
    return SM.behind_world("box_stand", 2)[1]


def _ep(w):
    return CR.CarryEpisode(w, base="swerve", goal_support=TK.task("box_stand").goal_support, start="free", m_hat=0.0, fric_comp=True)


def _welds(ep):
    return [bool(ep.d.eq_active[ep.weld_id[s]]) for s in SIDES]


def test_a_missed_grip_is_not_welded(world, monkeypatch):
    monkeypatch.setattr(EX, "GRASP_SETTLE_MAX_S", 0.2)
    ep, run = _ep(world), dict(hpp={})
    why = HC.close_grasp(ep, {s: np.asarray(AP.TUCKED_Q[s], float) + 0.05 for s in SIDES}, run)
    g = run["hpp"]["grasp"]
    assert why == g["refused"] and "grasp not reached" in why
    assert g["reached"] is False and g["tcp_err_mm"] > EX.GRASP_TOL_MM and g["settle_s"] == pytest.approx(0.2)
    assert ep.grasped is False and not any(_welds(ep))
    assert "grasp_not_reached" in GL.REFUSAL_CODES


def test_a_reached_grip_is_welded(world):
    ep, run = _ep(world), dict(hpp={})
    assert HC.close_grasp(ep, AP.tucked_q(), run) is None
    g = run["hpp"]["grasp"]
    assert g["reached"] is True and g["tcp_err_mm"] <= EX.GRASP_TOL_MM and g["tcp_err_deg"] <= EX.GRASP_TOL_DEG
    assert ep.grasped is True and all(_welds(ep)) and set(g["true_claw_tab_mm"]) == set(SIDES)


def test_the_wait_lets_a_late_arm_arrive(world, monkeypatch):
    """the check polls: an error that falls inside the tolerance during the wait is welded."""
    ep, run, n = _ep(world), dict(hpp={}), [0]
    real = ep.tcp_error

    def late(q):
        n[0] += 1
        e = real(q)
        return dict(e, tcp_err_mm=18.0, tcp_err_deg=3.0) if n[0] <= 4 else e
    monkeypatch.setattr(ep, "tcp_error", late)
    assert HC.close_grasp(ep, AP.tucked_q(), run) is None
    assert run["hpp"]["grasp"]["settle_s"] == pytest.approx(4 * EX.GRASP_POLL_S) and all(_welds(ep))
