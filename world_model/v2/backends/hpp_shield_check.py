"""backends/hpp_shield_check.py -- validate an HPP whole-body path against the teleop shield's wall rows OFFLINE, before the skill executes it.  SIMULATION ONLY.

The shield (backends/house/teleop/shield.py) stops the base when the chassis box (cfg.fp_wall, pick_placement.CHASSIS) comes closer than d_wall (d_wall_dock within dock_radius of a stand-off)
to the occupancy grid and the command drives it deeper.  A planned path whose chassis box is inside that buffer would be stopped mid-way (SHIELD_STOP).  `check_base_path` samples the
planned base poses (<= STEP_M / STEP_RAD apart), evaluates the shield's own wall distance (GM.grid_lookup_grad on shield.occ at the chassis boundary points) and returns the first pose that is
deeper in the buffer than the START pose (the shield lets the base keep or leave a buffer violation it started in; it only blocks going deeper) by more than TOL_M.

NOT covered here (named, not silently skipped): the shield's arm-hull rows (reach_over: each arm's live xy hull vs the grid without the cells it is above) and the people rows.  Those depend on the
arm configuration along the path; a path that passes the chassis check can still be stopped by them (SHIELD_STOP at run time stays as the backstop).
The cup rows (cup_slip / cup_jerk) do not apply: no cup rides on the robot in a pick (cfg.cup_row == "attached"); the skill's own jerk / acceleration limits are checked in tests/sim/test_hpp_pick_shield.
Guarantee type: sampled (poses every STEP_M along the path), not proof.
"""
from __future__ import annotations

import math

import numpy as np

from world_model.v2.backends.house.teleop import geom as GM

STEP_M = 0.02          # ASSUMED: spacing of the FARTHEST chassis corner between two samples [m] (finer than the grid resolution of the shield's occupancy grid): samples are taken by chassis-corner motion
                       # (base translation + yaw * corner radius, corner radius = the farthest corner of the shield's wall footprint, 0.586 m for CHASSIS), not by yaw alone
LAG_FALLBACK_M = 0.03  # ASSUMED = the skill's own pause threshold WB_HOLD_POS_M (the clock waits when the base lags more), used only while the card is absent
TOL_M = 0.002          # ASSUMED: how much deeper than the start the chassis may get before the path is refused [m] (grid quantisation)


def d_wall_at(shield, x, y):
    cfg = shield.cfg
    near_dock = any(math.hypot(x - dx, y - dy) < cfg.dock_radius for dx, dy in shield.docks)
    return cfg.d_wall_dock if near_dock else cfg.d_wall


def _corner_radius(shield):
    pts = shield._pts_wall if shield._pts_wall is not None else GM.boundary_pts(GM.fixed_fp(), step=0.05)
    return float(np.max(np.hypot(pts[:, 0], pts[:, 1])))


def _samples(base, r_corner):
    """poses along the base path, <= STEP_M apart in the motion of the farthest chassis corner (|translation| + |dyaw| * r_corner)."""
    base = np.asarray(base, float)
    out = [base[0]]
    for a, b in zip(base[:-1], base[1:]):
        mv = math.hypot(*(b[:2] - a[:2])) + abs(b[2] - a[2]) * r_corner
        n = max(1, int(math.ceil(mv / STEP_M)))
        out += [a + (b - a) * i / n for i in range(1, n + 1)]
    return np.array(out)


def wall_margin(shield, pose):
    """h = (distance of the chassis boundary to the nearest obstacle cell) - d_wall at this pose [m] (the shield's own quantity); negative = inside the buffer."""
    pts = shield._pts_wall if shield._pts_wall is not None else GM.boundary_pts(GM.fixed_fp(), step=0.05)
    w = pts @ GM.rot(float(pose[2])).T + np.asarray(pose[:2], float)
    d, _, _ = GM.grid_lookup_grad(shield.occ, w[:, 0], w[:, 1])
    return float(np.min(d)) - d_wall_at(shield, float(pose[0]), float(pose[1]))


def base_lag_m():
    """how far the executed base can be from the planned base pose [m]: the larger of the MEASURED base along-path lag and base cross-track max over the cross-track card transits (core.results.HPP_CROSS_TRACK_CARD,
    sim only); card absent -> LAG_FALLBACK_M."""
    import json
    from world_model.v2.core import results as R
    try:
        ch = json.load(open(R.HPP_CROSS_TRACK_CARD))["channels"]
        return float(max(ch["along_xy_m"]["max"], ch["base_xy_m"]["max"]))
    except (OSError, KeyError, ValueError):
        return LAG_FALLBACK_M


def check_base_path(shield, base, lag_m=0.0):
    """-> None when the shield would let the path through, else dict(kind, index, pose, h, h_start, d_wall, ...).
    (1) the chassis never gets deeper into the shield's wall buffer than at the start (kind "deeper"), also when the executed base is `lag_m` off the plan: the lag cannot exceed the distance travelled, so sample i
        must keep h_i - min(lag_m, travelled_i) >= -TOL_M;
    (2) the path does not START inside the buffer: with h < 0 the shield's wall row demands a retreat speed of gamma * |h| (shield._keep_rows: beta = max(gamma h, -0.3)), which the skill's command does not give, so the
        shield would alter it from the first tick (kind "start_inside"; tolerance TOL_M).  A shield without cfg.gamma (a test stub) leaves forced_retreat_ms None."""
    r_c = _corner_radius(shield)
    S = _samples(base, r_c)
    h = np.array([wall_margin(shield, p) for p in S])
    g_ = getattr(getattr(shield, "cfg", None), "gamma", None)
    gamma = None if g_ is None else float(g_)
    travelled = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(S[:, 0]), np.diff(S[:, 1])) + np.abs(np.diff(S[:, 2])) * r_c)])
    if h[0] < -TOL_M:
        return dict(kind="start_inside", index=0, n=len(S), pose=[float(v) for v in S[0]], h=float(h[0]), h_start=float(h[0]), d_wall=d_wall_at(shield, float(S[0][0]), float(S[0][1])),
                    forced_retreat_ms=None if gamma is None else gamma * abs(float(h[0])), corner_radius_m=r_c)
    h_eff = h - np.minimum(float(lag_m), travelled)
    limit = -TOL_M
    bad = np.nonzero(h_eff < limit)[0]
    if not len(bad):
        return None
    i = int(bad[np.argmin(h_eff[bad])])
    return dict(kind="deeper", index=i, n=len(S), pose=[float(v) for v in S[i]], h=float(h[i]), h_eff=float(h_eff[i]), lag_m=float(lag_m), h_start=float(h[0]), d_wall=d_wall_at(shield, float(S[i][0]), float(S[i][1])), corner_radius_m=r_c)
