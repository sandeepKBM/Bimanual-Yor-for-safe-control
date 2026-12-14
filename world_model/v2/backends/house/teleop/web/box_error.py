"""teleop/web/box_error.py -- how much a scanned pick box has to grow, and when the scan is stale.  SIMULATION ONLY.

USER 2026-12-09 ("everything should"; asked "don't we have state estimation and tracking"): the scan boxes are kept in the WORLD frame (session.py: scan base pose
(x, y, yaw) + robot-frame box) instead of being thrown away after a fixed 2 cm / 1 deg / 1 cm move (the old STALE_POS_M / STALE_YAW_DEG / STALE_LIFT_M of pick_link.py, in git
history, user-approved 2026-11-12).  After any robot motion a box keeps its world pose and grows by the pose error accumulated since the scan.

POSE SOURCE.  The teleop server runs `pose_source="truth"` (sim.ctrl_pose() = the mocap pose; no house/loc PoseEstimator, `loc_cfg` is not set by server.py), whose stated error
is zero.  Zero is not used: the growth is computed from the model of the estimator the real robot would run, `perception/house/loc/estimator.LocCfg` (wheel odometry + ZED VIO,
all of its numbers ASSUMED there).  With a PoseEstimator in the sim (`sim.loc`), its own LocCfg is used; otherwise `LocCfg()` defaults.  Distance travelled / rotated since the scan
comes from the base path the PickLink integrates every tick (and is never less than the straight-line displacement from the scan pose).

GROWTH (per side of the box, metres).  RELATIVE error between the pose at the scan and the pose now, 2-sigma (K_SIGMA):
    d = path length since the scan [m], th = rotation since the scan [rad], r = range of the box from the base at the scan [m]
    eps_xy  = max(POSE_RES_M, K_SIGMA * ( sig_drift_xy * sqrt(d)  +  r * ( vio_drift_yaw * sqrt(d) + vio_drift_rot * sqrt(th) ) ))
    eps_z   = LIFT_ENC_RES_M                     (the lift encoder; the arms are not in the head-camera chain, their joint encoders do not move the box)
The absolute pose noise (LocCfg.sig_floor_xy, init_xy, vio_meas_xy) is NOT added: the box and the robot are expressed in the same estimate, so what grows is the DIFFERENCE of the
estimates between scan and now.  At rest after the scan it is POSE_RES_M, never silently 0.

STALE (USER 2026-12-09, "everything should"):
  (a) the accumulated estimate error exceeds what the pick can absorb:  eps_xy > ABSORB_M or eps_z > ABSORB_M with ABSORB_M = CLEARANCE_MIN (5 mm, the planner's own clearance
      margin, backends/pick_clearance.CLEARANCE_MIN, ASSUMED there).  Reason: the planner keeps every arm pair CLEARANCE_MIN from the (grown) box; an error larger than that margin can
      turn a planned clearance into a contact.
  (b) the object may have moved: the robot touched a prop since the scan (sim contact between a robot geom and a prop geom, MODEL of a wrist force/torque contact detector) or a
      pick skill ran since the scan.  A new scan replaces the boxes (it is the 'new scan disagrees' case: the old boxes are dropped, not kept).
Lift changes are NOT a reason: the scan lift is lowered, the scan taken, the lift returned; the box z is a world height, the lift error is eps_z.
"""
from __future__ import annotations

import math

from world_model.v2.backends.pick_clearance import CLEARANCE_MIN
from world_model.v2.perception.house.loc.estimator import LocCfg

K_SIGMA = 2.0                # USER 2026-12-10 ("Approved those stuff"): 2-sigma bound; the same value as detect_v2.loc_k (ASSUMED there)
POSE_RES_M = 0.001           # USER 2026-12-10 ("Approved those stuff"): floor of the base-pose difference between two estimates (wheel-odometry / VIO quantisation), so the growth is never 0
LIFT_ENC_RES_M = 0.001       # USER 2026-12-10 ("Approved those stuff"): lift encoder resolution [m]; no datasheet value in the repo
ABSORB_M = CLEARANCE_MIN     # the pick absorbs an estimate error up to the planner's clearance margin (5 mm)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def growth(cfg: LocCfg | None, d: float, th: float, r: float):
    """-> dict(xy, z, d, th, r): per-side growth [m] of a box at range r from the base after d metres / th rad of base motion since the scan."""
    c = cfg or LocCfg()
    d, th, r = max(float(d), 0.0), max(float(th), 0.0), max(float(r), 0.0)
    s_xy = c.sig_drift_xy * math.sqrt(d)
    s_yaw = c.vio_drift_yaw * math.sqrt(d) + c.vio_drift_rot * math.sqrt(th)
    return dict(xy=max(POSE_RES_M, K_SIGMA * (s_xy + r * s_yaw)), z=LIFT_ENC_RES_M, d=d, th=th, r=r)


def stale_reason(g, touched=False):
    """None when the boxes are usable, else a short reason."""
    if touched:
        return "object may have moved (touched or picked since the scan)"
    if g["xy"] > ABSORB_M:
        return f"pose error {g['xy'] * 1e3:.1f} mm > {ABSORB_M * 1e3:.0f} mm the pick absorbs"
    if g["z"] > ABSORB_M:
        return f"height error {g['z'] * 1e3:.1f} mm > {ABSORB_M * 1e3:.0f} mm the pick absorbs"
    return None


def grown_target(center, half, yaw, g):
    """world box -> grown box: (center, half_extents, yaw).  xy grows by g['xy'] per side, z by g['z'] on the top only (the support plane does not move)."""
    cx, cy, cz = center
    a, b, h = half
    return (cx, cy, cz + 0.5 * g["z"]), (a + g["xy"], b + g["xy"], h + 0.5 * g["z"]), yaw
