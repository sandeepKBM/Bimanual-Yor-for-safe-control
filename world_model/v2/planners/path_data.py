"""planners/path_data.py -- build core.types.PathData (the planner-independent timed path of one segment, design section 5) from a planner's own samples.  SIMULATION ONLY.

One generic builder (`from_arrays`) and the two planner readers:
  closed_chain_path(seg, base_pose, lift)   from a closed_chain Segment: its Piece (q left / right, object offset) on the DT grid; the object pose from seg.x_obj
  closed_chain_base_path(seg, ...)          a base-move Segment: route samples (core/route.route_poses) spread uniformly in s over the segment's horizon -- a MODEL placeholder: the time law
                                            is the swerve tracker's (base card), not modelled here; limits["timing"] says so
  hold_path(...)                            constant rows (a release / hold segment)
  recovery_path(...)                        a recovery as a geometric path: the planned samples from the branch to the stop end, then retrace (reverse) / advance (forward) / hold, at
                                            the planned speed -- NOT the executor's rest-to-rest A_BACKUP timing (limits["timing"] says so)
  hpp_part_path(tp, ...)                    from an hpp_plan.TimedPart (base, lift, 14 arm joints, crate xyz on the carry parts) on its DT grid

Conventions: t = k * DT from the segment start; s = normalised progress (object arc length when the object moves, else joint arc length, else k / n); lift = offset of the lift joint from its start
value for closed_chain (the planner does not move it, so 0) and the lift joint value for hpp; obj_vel = [linear (3), angular (3)] by finite differences; branch keys = checks/rule1.branch_times on this
grid; stop-end key = the first sample at or beyond 0.5 v T_stop of arc length past the branch (the stop's travel; TY.STOP_T_S, read at call time), the last sample when the stop finishes the segment.
"""
from __future__ import annotations

import numpy as np

from world_model.v2.checks import rule1 as R1
from world_model.v2.core import types as TY
from world_model.v2.core.types import DT, PathData


def _yaw(quat):
    return 2.0 * np.arctan2(quat[:, 3], quat[:, 0])


def _progress(obj_pose, q):
    n = len(obj_pose)
    for a in (obj_pose[:, :3], q):
        d = np.linalg.norm(np.diff(a, axis=0), axis=1) if n > 1 else np.zeros(0)
        if d.sum() > 1e-12:
            s = np.r_[0.0, np.cumsum(d)]
            return s / s[-1]
    return np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(n)


def branch_and_stop_keys(obj_pose, dt=DT):
    """branch keys (rule1.branch_times of the segment duration, on this grid) and the stop-end key of each."""
    n = len(obj_pose)
    T = (n - 1) * dt
    pos = obj_pose[:, :3]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))] if n > 1 else np.zeros(n)
    vel = np.linalg.norm(np.gradient(pos, dt, axis=0), axis=1) if n > 1 else np.zeros(n)
    sT = float(TY.STOP_T_S)
    bks, eks = [], []
    for t in R1.branch_times(T):
        k = min(n - 1, int(round(t / dt)))
        v = float(vel[k]) if k < n - 1 else 0.0
        if v <= 1e-9:
            e = k
        elif 1e-9 < T - k * dt <= sT + 1e-9:
            e = n - 1
        else:
            want = arc[k] + 0.5 * v * sT
            e = next((i for i in range(k, n) if arc[i] >= want), n - 1)
        if k in bks:
            continue
        bks.append(k)
        eks.append(int(e))
    return tuple(bks), tuple(eks)


def from_arrays(base, lift, q, obj_pose, plan_key, limits=None, dt=DT) -> PathData:
    """PathData from rows on the DT grid: base (n, 3), lift (n,), q (n, 14), obj_pose (n, 7) [x y z qw qx qy qz].  Validates."""
    base, q, obj_pose = (np.asarray(a, float) for a in (base, q, obj_pose))
    lift = np.asarray(lift, float)
    n = len(obj_pose)
    t = np.arange(n) * dt
    lin = np.gradient(obj_pose[:, :3], dt, axis=0) if n > 1 else np.zeros((n, 3))
    ang = np.zeros((n, 3))
    if n > 1:
        ang[:, 2] = np.gradient(np.unwrap(_yaw(obj_pose[:, 3:7])), dt)
    bks, eks = branch_and_stop_keys(obj_pose, dt)
    pd = PathData(dt=dt, t=t, s=_progress(obj_pose, q), base=base, lift=lift, q=q, obj_pose=obj_pose, obj_vel=np.hstack([lin, ang]), limits=dict(limits or {}),
                  branch_keys=bks, stop_end_keys=eks, plan_key=str(plan_key))
    pd.validate()
    return pd


def _const(row, n):
    return np.repeat(np.asarray(row, float)[None, :], n, axis=0)


def hold_path(base, lift, q14, obj7, duration, plan_key, limits=None):
    n = max(int(round(float(duration) / DT)), 0) + 1
    return from_arrays(_const(base, n), np.full(n, float(lift)), _const(q14, n), _const(obj7, n), plan_key, limits)


def closed_chain_path(seg, base_pose, lift=0.0, plan_key="", a_plan=None) -> PathData:
    """PathData of an arm-move Segment of closed_chain (meta["piece"], seg.x_obj).  base_pose = (x, y, yaw) of the base during it."""
    pc = seg.meta["piece"]
    n = pc.n + 1
    q = np.hstack([np.asarray(pc.q["left"], float), np.asarray(pc.q["right"], float)])
    obj = np.array([seg.x_obj(k * DT) for k in range(n)], float)
    lim = dict(source="closed_chain Piece.summary", a_plan=a_plan, tag="MODEL timing from TOPP-RA (planners/closed_chain.py); limits ASSUMED/MEASURED there", **{k: v for k, v in seg.meta.get("summary", {}).items() if k in ("a_obj_max", "qd_ratio_max", "qdd_max", "T")})
    return from_arrays(_const(base_pose, n), np.full(n, float(lift)), q, obj, plan_key, lim)


def closed_chain_base_path(seg, route, p0, q14, obj_prev7, plan_key, lift=0.0) -> PathData:
    """PathData of a base-move Segment: route samples spread uniformly in s over the segment's duration; the welded object keeps its base-frame offset; arms hold q14.  MODEL placeholder timing."""
    from world_model.v2.core import route as RT
    pts = np.array([[x, y, yaw] for _, x, y, yaw in RT.route_poses(tuple(p0), [(k, np.radians(v) if k == "turn" else v) for k, v in route])], float)
    T = max(float(seg.t1 - seg.t0), DT)
    n = int(round(T / DT)) + 1
    u = np.linspace(0.0, 1.0, n) * (len(pts) - 1)
    i0 = np.minimum(u.astype(int), len(pts) - 2) if len(pts) > 1 else np.zeros(n, int)
    f = (u - i0)[:, None]
    base = pts[i0] * (1 - f) + pts[np.minimum(i0 + 1, len(pts) - 1)] * f if len(pts) > 1 else _const(pts[0], n)
    c, s = np.cos(p0[2]), np.sin(p0[2])
    off = np.array([[c, s], [-s, c]]) @ (np.asarray(obj_prev7[:2], float) - np.asarray(p0[:2], float))      # object in the start base frame
    yaw0 = _yaw(np.asarray(obj_prev7, float)[None, 3:7])[0]
    xy = base[:, :2] + np.stack([np.cos(base[:, 2]) * off[0] - np.sin(base[:, 2]) * off[1], np.sin(base[:, 2]) * off[0] + np.cos(base[:, 2]) * off[1]], axis=1)
    yw = yaw0 + (base[:, 2] - p0[2])
    obj = np.column_stack([xy, np.full(n, obj_prev7[2]), np.cos(yw / 2), np.zeros(n), np.zeros(n), np.sin(yw / 2)])
    lim = dict(timing="placeholder: route samples uniform in s over the segment horizon (an upper bound, base_route.route_horizon); the swerve tracker's time law is the base card, not modelled here",
               tag="MODEL")
    return from_arrays(base, np.full(n, float(lift)), _const(q14, n), obj, plan_key, lim)


def recovery_path(parts, branch_key, stop_key, duration_hold, plan_key, mode="hold") -> PathData:
    """a recovery as a geometric path.  parts = [PathData of the move the branch is in, then the PathData the recovery visits next ...]; the recovery starts at row `branch_key` of parts[0], follows
    the planned samples to `stop_key` (the stop), then: mode "retrace" = parts[0] backwards from the stop to row 0, then each later part backwards; "advance" = parts[0] forwards from the stop to its
    end, then each later part forwards; "hold" = stand at the stop for duration_hold.  Rows are at the planned speed (limits["timing"] says so)."""
    first = parts[0]
    k, e = int(branch_key), int(stop_key)
    take = lambda p, sl, rev=False: tuple((getattr(p, a)[sl][::-1] if rev else getattr(p, a)[sl]) for a in ("base", "lift", "q", "obj_pose"))
    seq = [take(first, slice(k, e + 1))]
    if mode == "retrace":
        seq += [take(first, slice(0, e + 1), True)] + [take(p, slice(None), True) for p in parts[1:]]
    elif mode == "advance":
        seq += [take(first, slice(e, None))] + [take(p, slice(None)) for p in parts[1:]]
    elif mode == "hold":
        seq.append(tuple(np.repeat(a[-1:], max(int(round(float(duration_hold) / DT)), 1), axis=0) for a in seq[0]))
    else:
        raise ValueError(f"recovery_path: mode {mode!r}")
    base, lift, q, obj = (np.concatenate([s_[i] for s_ in seq], axis=0) for i in range(4))
    lim = dict(timing="geometric: planned samples at the planned speed; NOT the executor's rest-to-rest A_BACKUP timing (the stop is the planned path up to the stop-end key)", tag="MODEL", mode=mode)
    return from_arrays(base, lift, q, obj, plan_key, lim)


def hpp_part_path(tp, plan_key, crate7_0, yaw0_base=None) -> PathData:
    """PathData of an hpp_plan.TimedPart.  q = [left 7, right 7].  The object pose: the carry parts give the crate xyz (tp.crate); the orientation is the crate's start orientation turned by the
    base's yaw change since the part started about z (MODEL: the welded level crate follows the base turn, hpp_scene's goal yaw rule).  Free parts (no crate array) keep the crate at crate7_0."""
    n = len(tp.t)
    q = np.hstack([np.asarray(tp.left, float), np.asarray(tp.right, float)])
    c7 = np.asarray(crate7_0, float)
    if tp.crate is not None:
        yw0 = _yaw(c7[None, 3:7])[0]
        dy = np.asarray(tp.base, float)[:, 2] - (np.asarray(tp.base, float)[0, 2] if yaw0_base is None else yaw0_base)
        yw = yw0 + dy
        obj = np.column_stack([np.asarray(tp.crate, float), np.cos(yw / 2), np.zeros(n), np.zeros(n), np.sin(yw / 2)])
    else:
        obj = _const(c7, n)
    lim = dict(source="hpp_plan.TimedPart", part=tp.name, **{k: v for k, v in (tp.summary or {}).items() if k in ("limits", "T")}, tag="MODEL timing: TOPP-RA in planners/hpp_plan.py")
    return from_arrays(np.asarray(tp.base, float), np.full(n, float(tp.lift)), q, obj, plan_key, lim)
