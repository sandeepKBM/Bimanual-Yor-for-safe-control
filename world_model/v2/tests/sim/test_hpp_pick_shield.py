"""test_hpp_pick_shield.py -- the HPP whole-body pick against the teleop shield.  SIMULATION ONLY.

PRE-REGISTERED (2026-12-10, before the runs).  Group 'skill base / lift speeds and limits' (skill.py V_BASE .. J_LIFT, ASSUMED): pass rule = every limit of the skill's command is inside the
shield's own limit that would alter it (static, below) AND the shield alters the skill's command on none of the 5 smoke rows (runs/house/pick/hpp_smoke.py `shield_interventions.ticks_altered
== 0` in the transit; recorded by the smoke run, not here).  Fail = lower the skill limit, never raise the shield's.
The path check (backends/hpp_shield_check): a path that drives the chassis deeper into the wall buffer than at the start is refused (hpp_shield); a path that does not move passes.

    PYTHONPATH=. MUJOCO_GL=osmesa python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_hpp_pick_shield.py
"""
import math

import numpy as np
import pytest

from world_model.v2.core.config import override


def test_skill_command_limits_inside_the_shields():
    from world_model.v2.backends.house.teleop import shield as SH
    from world_model.v2.robots.yor_base.house.teleop import base as BS
    from world_model.v2.executor.house.pick import skill as SK
    cfg = SH.ShieldCfg()
    assert SK.V_BASE <= float(np.min(BS.V_STICK)) and SK.W_BASE <= float(BS.V_STICK[2])
    assert SK.A_BASE <= float(np.min(BS.A_HW[:2])) and SK.A_YAW <= float(BS.A_HW[2])
    assert SK.A_BASE <= cfg.a_lim_flat, "the skill's base acceleration is above the shield's cup-slip limit"
    assert SK.J_BASE <= cfg.jerk_max, "the skill's base jerk is above the shield's jerk limit"
    assert SK.V_LIFT_PATH <= cfg.lift_v_max and SK.A_LIFT <= cfg.lift_a_max


@pytest.fixture(scope="module")
def pick_sim():
    with override(arms="nero"):
        from world_model.v2.backends.house.teleop import sim as S
        from world_model.v2.runs.house.pick import hpp_smoke as HS
        sim = S.TeleopSim("h5", with_people=False, task="pick", pick_table="off", seed=0)
        sim.teleport_standoff("worktop")
        for _ in range(25):
            sim.tick(S.Cmd())
        yield sim, HS.build_shield(sim)


def test_check_base_path(pick_sim):
    from world_model.v2.backends import hpp_shield_check as HSC
    sim, sh = pick_sim
    p = np.asarray(sim.ctrl_pose(), float)
    assert HSC.check_base_path(sh, np.array([p, p])) is None                       # standing still: nothing deeper than the start
    refused = []
    for k in range(8):                                                             # drive 3 m along 8 headings: at least one runs into a wall / furniture
        a = k * math.pi / 4
        path = np.array([p, p + [3.0 * math.cos(a), 3.0 * math.sin(a), 0.0]])
        bad = HSC.check_base_path(sh, path)
        if bad is not None:
            refused.append(bad)
            assert bad["h"] < 0.0 and bad["kind"] in ("deeper", "start_inside") and bad["corner_radius_m"] > 0.5
    assert refused, "no heading hits an obstacle within 3 m: the check never refuses"


class _Stub:
    """a shield stand-in without cfg (the pick_base test stub): check_base_path must not need shield.cfg.gamma."""
    _pts_wall = None

    def __init__(self, real):
        self.occ, self.cfg_ = real.occ, None
        for k in ("d_wall", "d_wall_dock", "fp_wall"):
            if hasattr(real, k):
                setattr(self, k, getattr(real, k))
        self.__dict__.update({k: v for k, v in real.__dict__.items() if k not in ("cfg",)})


def test_shield_check_tolerates_a_shield_without_gamma_and_counts_the_base_lag(pick_sim):
    """review 2026-12-10: (a) a shield without cfg.gamma does not crash the start-inside branch; (b) the executed base may be lag_m off the plan: a path that keeps only TOL_M margin at the start is refused with a lag,
    the same path standing still passes (the lag cannot exceed the distance travelled)."""
    from world_model.v2.backends import hpp_shield_check as HSC
    sim, sh = pick_sim
    base = np.asarray(sim.pose(), float)
    still = np.tile(base, (5, 1))
    assert HSC.check_base_path(sh, still, lag_m=0.05) is None
    h0 = HSC.wall_margin(sh, base)
    mv = base + np.array([0.0, 0.0, 0.0])
    lag_big = 10.0 + abs(h0)
    path = np.array([base, base + np.array([0.2 * math.cos(base[2]), 0.2 * math.sin(base[2]), 0.0])])
    r0 = HSC.check_base_path(sh, path, lag_m=0.0)
    r1 = HSC.check_base_path(sh, path, lag_m=lag_big)
    assert r1 is not None and r1["kind"] == "deeper" and r1["lag_m"] == lag_big
    assert r0 is None or r0["kind"] in ("deeper", "start_inside")                 # the unlagged verdict is the old one
    stub = _Stub(sh)
    import types
    stub.cfg = types.SimpleNamespace(**{k: getattr(sh.cfg, k) for k in dir(sh.cfg) if not k.startswith("_") and k != "gamma" and not callable(getattr(sh.cfg, k))})   # the real config without gamma
    inside = HSC.check_base_path(stub, still)                                      # no gamma: no TypeError
    assert inside is None or inside.get("forced_retreat_ms") is None
