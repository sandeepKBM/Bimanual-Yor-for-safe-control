"""tests/fast/test_wb_clock.py -- the wb_track path clock (executor._clock_step, USER 2026-11-29 "yes to ... 8"), on synthetic references.

  limits   slowing to the gate floor and speeding up again keeps the reference acceleration rdot * y_d + r^2 * y_dd within lim_a at every step,
           (within RATIO_TOL), also where the plan already uses most of its acceleration
  follows  r reaches the goal and comes back to 1; tau reaches T and never passes it
"""
import numpy as np

from world_model.v2.executor import executor as EX
from world_model.v2.planners import hpp_plan as HP

DT = 0.005
TOL = HP.RATIO_TOL  # as the timing (USER 2026-11-29): a sampled acceleration may exceed its limit by this fraction


def _refs(n=2000, yd=0.5, ydd=0.0, lim_a=1.0):
    y_d = np.full((n, 2), yd)
    y_d[:, 1] = -yd
    y_dd = np.full((n, 2), ydd)
    return dict(y_d=y_d, y_dd=y_dd, lim_a=np.array([lim_a, lim_a]), lim_v=np.array([1.0, 1.0]))


def _run(refs, goals, T):
    tau, r, out = 0.0, 1.0, []
    for g in goals:
        r0 = r
        tau, r = EX._clock_step(refs, tau, r, g, T, dt=DT)
        rd = (r - r0) / DT
        k = min(int(tau / DT), len(refs["y_d"]) - 1)
        out.append((tau, r, np.abs(rd * refs["y_d"][k] + r * r * refs["y_dd"][k]).max()))
    return out


def test_slowdown_and_back_within_limits():
    for ydd in (0.0, 0.9, -0.9):
        refs = _refs(ydd=ydd)
        T = (len(refs["y_d"]) - 1) * DT
        goals = [1.0] * 50 + [0.05] * 400 + [1.0] * 2000
        out = _run(refs, goals, T)
        assert max(a for _, _, a in out) <= 1.0 + TOL, ydd
        assert min(r for _, r, _ in out) <= 0.05 + 1e-6
        assert out[-1][1] == 1.0 or out[-1][0] == T


def test_tau_monotone_and_capped():
    refs = _refs(n=200)
    T = (len(refs["y_d"]) - 1) * DT
    out = _run(refs, [1.0] * 400, T)
    taus = [t for t, _, _ in out]
    assert all(b >= a for a, b in zip(taus, taus[1:])) and taus[-1] == T
