"""controllers/path_clock.py -- the path clock of a whole-body (wb_track) reference.  Pure numpy, no physics import.  SIMULATION ONLY.

Moved 2026-12-06 from executor/executor.py `_clock_step` (hpp_recovery_plan_2026-11-30 build step 1); this is the ONE implementation.  The executor steps it
online, and any offline stop model (the recovery planner, a future rule1_hpp) calls the same function, so the stop that is certified is the stop that runs.
"""
from __future__ import annotations

import numpy as np

from world_model.v2.core.types import DT


def clock_step(refs, tau, r, r_goal, T, dt=None):
    """one control step of the wb_track path clock -> (tau', r').  The reference is y(tau) with tau' = tau + r' dt, so its acceleration is
    rdot * y_d(tau) + r^2 * y_dd(tau).  rdot moves r toward r_goal (the base's alignment gate, in [gate_min, 1]) as fast as keeps every
    coordinate within its planned limit |.| <= lim_a (the plan's own TOPP-RA limits, no new number); r <= 1 keeps the speeds within lim_v.
    If no rdot fits (the plan sits at a limit), r is held."""
    dt = DT if dt is None else dt
    yd, ydd, a = refs["y_d"], refs["y_dd"], refs["lim_a"]
    x = min(max(tau / dt, 0.0), len(yd) - 1.0)
    k = min(int(x), len(yd) - 2) if len(yd) > 1 else 0
    w = x - k if len(yd) > 1 else 0.0
    lat = refs.get("lim_a_t")
    if lat is not None:                                  # path-varying limits (a tube part: the accel limits of the level's box at this sample): the clock never brakes harder than the plan's own box there
        a = (1 - w) * lat[k] + w * lat[min(k + 1, len(lat) - 1)]
    v = (1 - w) * yd[k] + w * yd[min(k + 1, len(yd) - 1)]
    acc = (1 - w) * ydd[k] + w * ydd[min(k + 1, len(yd) - 1)]
    def bounds(rr):
        lo, hi = -np.inf, np.inf
        for vi, ai, li in zip(v, acc, a):
            if abs(vi) < 1e-9:
                continue
            b1, b2 = (-li - rr * rr * ai) / vi, (li - rr * rr * ai) / vi
            lo, hi = max(lo, min(b1, b2)), min(hi, max(b1, b2))
        return lo, hi
    rd, r2 = 0.0, r
    for _ in range(3):                                   # the r^2 term at both ends of the step (r and the new r)
        lo, hi = bounds(r)
        lo2, hi2 = bounds(r2)
        lo, hi = max(lo, lo2), min(hi, hi2)
        rd = 0.0 if lo > hi else float(np.clip((r_goal - r) / dt, lo, hi))
        r2 = float(np.clip(r + rd * dt, 0.0, 1.0))
    return min(tau + r2 * dt, T), r2
