"""planners/path_timing.py -- joint limits and the jerk-limited ramp used to time a planned path (planners/hpp_plan.py).  SIMULATION ONLY."""
from __future__ import annotations

import numpy as np

from world_model.v2.robots.nero_arm import config as C

N_GRID = 160                                # TOPP-RA grid points per piece
QDD_MAX = 6.0    # ASSUMED (USER confirmed 11-17) [rad/s^2]: joint acceleration limit of all 14 arm joints in TOPP-RA (config.py has none; the datasheet publishes none).
RAMP_T_S = 0.15     # ASSUMED (USER confirmed 11-17) [s]: the TOPP-RA path acceleration s-ddot(t) is smoothed with a box filter of this width (jerk-limited ramps at piece start/end and at the accel->decel flip); +RAMP_T_S to every piece.
BIG_VEL = 1e3                               # sentinel for the object-offset dimensions' speed (no object speed limit)
BASE_STOP_MAX_S = 4.0          # ASSUMED s: base_stop timeout (= CarryEpisode.BASE_STOP_MAX_S; 11-13 F2)
JPATH_SPEED_FRAC = 0.5   # ASSUMED: joint speed of the approach legs as a fraction of the datasheet speed (config.MANUAL)


def vlim():
    return np.radians(np.asarray(C.MANUAL["joint_speed_deg_s"], float))          # datasheet speeds [rad/s] (SPEC)


def ramp_profile(jc, tr, dtf=0.00025):
    """TOPP-RA's s-ddot(t) is piecewise constant (bang-bang).  Box-filter it (causal, width tr) on a fine time grid and integrate: s-ddot becomes continuous (ramps of
    duration tr; jerk <= a/tr), s-dot returns exactly to 0 at the end (unit-area kernel), the final path position is unchanged (convolution preserves the integral of
    s-dot), |p-ddot| <= the cap (averaging), duration + tr.  -> dict(t, s, v, u, T).  Joint speed/accel limits are only approximately kept (the profile is shifted by tr/2 in
    time against the limit curves): the caller reports the qd ratio and max |qdd|."""
    T0 = float(jc.duration)
    tf = np.arange(0.0, T0 + dtf, dtf)
    uf = jc._us[np.clip(np.searchsorted(jc._ts, tf, side="right") - 1, 0, len(jc._us) - 1)]
    k = max(int(round(tr / dtf)), 1)
    L = len(uf) + k
    cs = np.r_[0.0, np.cumsum(np.r_[np.zeros(k), uf, np.zeros(k)])]
    u = (cs[k + 1:k + 1 + L] - cs[1:1 + L]) / k                                     # causal moving average: u[j] = mean(uf[j-k+1 .. j]), zeros outside
    t = np.arange(len(u)) * dtf
    v = np.r_[0.0, np.cumsum(0.5 * (u[1:] + u[:-1]) * dtf)]
    s = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * dtf)]
    s_end = float(jc._ss[-1])
    s *= s_end / s[-1]                                                              # remove the O(dtf^2) quadrature drift (relative 1e-6)
    v[-1] = 0.0
    return dict(t=t, s=s, v=v, u=u, T=float(t[-1]))
