"""planners/hpp_plan.py -- H4: an HPP solution (planners/hpp_planner.run) -> timed whole-body pieces and core.types Segments.  SIMULATION ONLY.

Per part: rest-to-rest TOPP-RA over y = [base x, base y, base yaw (unwrapped), 14 arm joints (left 1..7, right 1..7)], plus the crate position
(the crate entries of the part's FULL HPP q) on the carry parts P1, P2, P3.  The knots are the server's waypoints: samples of the planned path every
validation step of path parameter, the same samples its clearance stats were taken on.  The spline passes through every knot; between knots it
may leave the straight sample-to-sample line: `knot_dev` reports by how much (mid-knot), it is not checked here (the H7 checker sweeps the timed path).

Limits (one source each):
  arms     speed planners/path_timing.vlim() (config.MANUAL, SPEC), times planners/path_timing.JPATH_SPEED_FRAC (ASSUMED there) on the free-arm
           parts G0-G2 (the approach legs); accel path_timing.QDD_MAX (ASSUMED, USER 11-17)
  base     base_limits = (v_max, a_max, w_max, alpha_max) of the base command box (core/base_box.box_of(cmd): v, a, w, alpha; the grid shape is ASSUMED
           there): x and y each <= v_max / sqrt(2) and
           a_max / sqrt(2) (MODEL: the box inside the disc |v| <= v_max, |a| <= a_max), yaw <= w_max, alpha_max
  crate    each axis of its acceleration <= a_plan on the carry parts (the caller passes a_plan), no speed limit
  ramp     path_timing.ramp_profile with RAMP_T_S (ASSUMED, USER 11-17): jerk-limited ramps
The lift is held still by every HPP part (the server locks it): a part whose lift moves more than LIFT_TOL_M is refused.

time_part(part, name, base_limits, a_plan, cmd) -> TimedPart;  segments(sol, base_limits, a_plan, cmd) -> list of Segment (mode, weld, meta["phases"] = [("wb_track", refs, T)]).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from world_model.v2.core import base_box as BX
from world_model.v2.core.types import DT, SIDES, PlanRefused, Segment
from world_model.v2.core import types as TY
from world_model.v2.planners import path_timing as PT

PART_MODE = dict(G0="approach", G1="pregrasp", G2="grasp", P1="lift", P2="carry", P3="place")
CARRY_PARTS = ("P1", "P2", "P3")
FREE_PARTS = ("G0", "G1", "G2")
ORDER = ("G0", "G1", "G2", "P1", "P2", "P3")
LIFT_TOL_M = 1e-9            # MODEL: the server locks the lift joints by equal bounds; any motion above rounding is a bug
JUMP_FACTOR = 10.0           # ASSUMED (USER 2026-12-10 carry-path fixes; = planners/hpp/server.JUMP_FACTOR): a carry part whose consecutive waypoints differ by more than this x the median spacing is refused
KNOT_EPS = 1e-9              # knots closer than this (config distance) are merged
RATIO_TOL = 1e-3             # ASSUMED (USER 2026-11-29): a sampled speed / accel may exceed its limit by this fraction (numerics of the DT sampling)
TIGHTEN_ITERS = 8            # ASSUMED (USER 2026-11-29): at most this many re-timings with tightened limits, then PlanRefused("toppra_limits")


@dataclasses.dataclass
class TimedPart:
    """arrays at the control period DT (n + 1 rows, t = k * DT, the last row at T)."""
    name: str
    T: float
    t: np.ndarray
    base: np.ndarray          # (n+1, 3) x, y, yaw
    base_d: np.ndarray
    lift: float
    left: np.ndarray          # (n+1, 7)
    right: np.ndarray
    left_d: np.ndarray
    right_d: np.ndarray
    left_dd: np.ndarray
    right_dd: np.ndarray
    crate: np.ndarray | None  # (n+1, 3) on the carry parts
    crate_dd: np.ndarray | None
    summary: dict
    full_q: np.ndarray | None = None   # (n+1, nq_full) the planned FULL HPP q at the same path parameter (spline; for the timed recheck)
    path: object = dataclasses.field(default=None, repr=False, compare=False)       # the toppra SplineInterpolator over the knots (kept for retime_slice)
    hpath: object = dataclasses.field(default=None, repr=False, compare=False)      # the same over the FULL HPP q
    s_t: np.ndarray | None = dataclasses.field(default=None, repr=False, compare=False)   # (n+1,) path parameter at every DT sample (None: still part or no ramp)
    s_knots: np.ndarray | None = dataclasses.field(default=None, repr=False, compare=False)   # the knot parameters of `path`


def limits(base_limits, a_plan=None, carry=False, cmd=None, free=False):
    """base_limits = (v_max, a_max, w_max, alpha_max) -> (vel (n,), acc (n,), tags) of the y vector of time_part.  free: a free-arm part (G0-G2)."""
    v_b, a_b, w_b, al_b = (float(x) for x in base_limits)
    v_arm, a_arm = PT.vlim() * (PT.JPATH_SPEED_FRAC if free else 1.0), float(PT.QDD_MAX)
    vel = np.r_[np.full(2, BX.INSCRIBED * v_b / np.sqrt(2.0)), w_b, v_arm, v_arm]          # per axis: |v_xy| <= INSCRIBED v, inside the MPC's 8-gon rows (review 12-03 step 5 U1)
    acc = np.r_[np.full(2, BX.INSCRIBED * a_b / np.sqrt(2.0)), al_b, np.full(14, a_arm)]
    if carry:
        vel = np.r_[vel, np.full(3, PT.BIG_VEL)]
        acc = np.r_[acc, np.full(3, float(a_plan) if a_plan is not None else PT.BIG_VEL)]
    tags = dict(base_cmd=cmd, base_limits=[v_b, a_b, w_b, al_b], base="core/base_box.box_of(cmd) (grid shape ASSUMED there); per-axis INSCRIBED v/sqrt2, INSCRIBED a/sqrt2: the reference norm stays inside the MPC's inscribed 8-gon (MODEL)",
                arm_v="path_timing.vlim (config.MANUAL, SPEC)" + (f" x path_timing.JPATH_SPEED_FRAC={PT.JPATH_SPEED_FRAC} (ASSUMED there)" if free else ""), arm_a=f"path_timing.QDD_MAX={PT.QDD_MAX} (ASSUMED, USER 11-17)",
                crate_a=None if not carry else (f"a_plan={a_plan}" if a_plan is not None else "none (a_plan not given)"),
                ramp=f"path_timing.RAMP_T_S={PT.RAMP_T_S} (ASSUMED, USER 11-17)")
    return vel, acc, tags


def _knots(part, name):
    q = np.asarray(part["q"], float)
    if q.ndim != 2 or q.shape[1] != 18:
        raise ValueError(f"{name}: q must be (n, 18), got {q.shape}")
    if np.ptp(q[:, 3]) > LIFT_TOL_M:
        raise PlanRefused(f"hpp_plan: the lift moves in {name} ({np.ptp(q[:, 3]):.2e} m)", reason="hpp_lift_moved", part=name)
    if name in CARRY_PARTS and len(q) > 2:
        dq = np.abs(np.diff(q[:, 4:18], axis=0)).max(axis=1)         # arm joints, between consecutive HPP waypoints
        pos = dq[dq > KNOT_EPS]
        if len(pos) and dq.max() > JUMP_FACTOR * float(np.median(pos)):
            k = int(np.argmax(dq))
            raise PlanRefused(f"hpp_plan: {name} jumps between waypoints {k} and {k + 1} (max arm joint change {dq[k]:.3f} rad vs median spacing {np.median(pos):.4f}, x{JUMP_FACTOR:g} limit): "
                              f"the interpolation between them leaves the closed chain", reason="hpp_waypoint_jump", part=name,
                              detail=dict(index=k, max_dq=float(dq[k]), median=float(np.median(pos)), factor=JUMP_FACTOR))
    base = q[:, :3].copy()
    base[:, 2] = np.unwrap(base[:, 2])
    Y = np.hstack([base, q[:, 4:18]])
    if name in CARRY_PARTS:
        Y = np.hstack([Y, np.asarray(part["hpp_q"], float)[:, -7:-4]])
    ds = np.linalg.norm(np.diff(Y[:, :17], axis=0), axis=1)
    keep = np.r_[True, ds > KNOT_EPS]
    H = np.asarray(part["hpp_q"], float) if "hpp_q" in part else None
    return Y[keep], float(q[0, 3]), (None if H is None or H.ndim != 2 or len(H) != len(q) else H[keep])


def _time_on_path(path, grid, vel, acc, name):
    """TOPP-RA + the jerk ramp + the limit-tightening loop on a geometric path object (one copy: time_part and retime_slice).
    -> (T, ts, y, yd, ydd, ratio_v, ratio_a, tightenings, s_arr); s_arr = the path parameter at every DT sample (None when there is no ramp)."""
    import toppra.algorithm as alg
    import toppra.constraint as tc
    s_of_t = {}

    def solve(v_eff, a_eff):
        cons = [tc.JointVelocityConstraint(np.vstack([-v_eff, v_eff]).T), tc.JointAccelerationConstraint(np.vstack([-a_eff, a_eff]).T)]
        jc = alg.TOPPRA(cons, path, gridpoints=grid, parametrizer="ParametrizeConstAccel").compute_trajectory(0, 0)
        if jc is None:
            raise PlanRefused(f"hpp_plan: TOPP-RA found no feasible time parametrization of {name}", reason="toppra", part=name)
        if PT.RAMP_T_S > 0 and jc.duration > 0:
            ramp = PT.ramp_profile(jc, PT.RAMP_T_S)
            T = float(ramp["T"])
            n = max(int(np.ceil(T / DT - 1e-9)), 1)
            ts = np.minimum(np.arange(n + 1) * DT, T)
            sv, vv, uv = (np.interp(ts, ramp["t"], ramp[k]) for k in ("s", "v", "u"))
            s_of_t["s"] = sv
            return T, ts, path(sv), path(sv, 1) * vv[:, None], path(sv, 2) * (vv ** 2)[:, None] + path(sv, 1) * uv[:, None]
        s_of_t.pop("s", None)                                          # no ramp: s(t) is not kept (no FULL q for the recheck)
        T = float(jc.duration)
        n = max(int(np.ceil(T / DT - 1e-9)), 1)
        ts = np.minimum(np.arange(n + 1) * DT, T)
        return T, ts, jc(ts, 0), jc(ts, 1), jc(ts, 2)

    # the ramp (box-filtered path acceleration) keeps the limits only approximately on curved paths (path_timing.ramp_profile doc): the limits
    # given to TOPP-RA are tightened by the measured excess until the ramped profile holds the TRUE limits at every DT sample (RATIO_TOL)
    v_eff, a_eff, it = vel.copy(), acc.copy(), 0
    while True:
        T, ts, y, yd, ydd = solve(v_eff, a_eff)
        ratio_v, ratio_a = float(np.max(np.abs(yd) / vel)), float(np.max(np.abs(ydd) / acc))
        if (ratio_v <= 1.0 + RATIO_TOL and ratio_a <= 1.0 + RATIO_TOL) or it >= TIGHTEN_ITERS:
            break
        it += 1
        v_eff = v_eff / max(1.0, ratio_v * 1.005)
        a_eff = a_eff / max(1.0, ratio_a * 1.01)
    if ratio_v > 1.0 + RATIO_TOL or ratio_a > 1.0 + RATIO_TOL:
        raise PlanRefused(f"hpp_plan: {name} exceeds its limits after {it} tightenings (speed x{ratio_v:.3f}, accel x{ratio_a:.3f})",
                          reason="toppra_limits", part=name)
    return T, ts, y, yd, ydd, ratio_v, ratio_a, it, s_of_t.get("s")


class _SlicePath:
    """the SAME spline walked over s in [s0, s1] (forward) or s0 down to s1 (reversed), as a toppra path on sigma in [0, |s1 - s0|]:
    P'(sigma) = P(s0 + d sigma), P'_sigma = d P_s, P'_sigma,sigma = P_ss, d = +1 / -1.  No spline is rebuilt: a knot at the cut would change the not-a-knot
    spline near the cut."""

    def __init__(self, base, s0, s1):
        self.base, self.s0, self.d = base, float(s0), (1.0 if s1 >= s0 else -1.0)
        self.path_interval = np.array([0.0, abs(float(s1) - float(s0))])
        self.dof = base.dof

    def __call__(self, sigma, order=0):
        x = self.s0 + self.d * np.asarray(sigma, float)
        x = np.clip(x, 0.0, 1.0)
        return self.base(x, order) * (self.d if order == 1 else 1.0)

    @property
    def duration(self):
        return float(self.path_interval[1] - self.path_interval[0])

    def eval(self, sigma, order=0):
        return self(sigma, order)

    def evald(self, sigma):
        return self(sigma, 1)

    def evaldd(self, sigma):
        return self(sigma, 2)


def retime_slice(tp, s0, s1, a_crate_axis, base_limits, cmd=None):
    """re-time the part's own spline over the path parameter s in [s0, s1] (forward, s1 > s0) or from s0 back to s1 (reversed, s1 < s0), rest to rest, with the
    crate's per-axis acceleration <= a_crate_axis and the base limits of `base_limits` (as time_part).  The arm / base / crate limits and the ramp are time_part's own
    (`_time_on_path`).  -> a TimedPart (name "<part>[s0:s1]", crate / full_q like the part; wb_refs(.) is its ("wb_track") payload; summary["slice"] = dict(s0, s1, reversed)).
    A reversed slice starts at the part's point s0 and ends at s1 (endpoints swapped against the forward slice of the same interval)."""
    import toppra as ta
    if tp.path is None:
        raise PlanRefused(f"hpp_plan.retime_slice: {tp.name} has no spline (still part)", reason="hpp_no_spline", part=tp.name)
    s0, s1 = float(s0), float(s1)
    if not (0.0 <= s0 <= 1.0 and 0.0 <= s1 <= 1.0) or abs(s1 - s0) < 1e-12:
        raise ValueError(f"retime_slice: need 0 <= s0, s1 <= 1 and s0 != s1, got {s0}, {s1}")
    carry = tp.crate is not None
    vel, acc, tags = limits(base_limits, a_crate_axis if carry else None, carry, cmd, free=tp.name in FREE_PARTS)
    sl = _SlicePath(tp.path, s0, s1)
    L = float(sl.path_interval[1])
    kn = np.abs(np.asarray(tp.s_knots, float) - s0)
    kn = kn[(kn > 0.0) & (kn < L)] if len(kn) else kn
    kn = np.unique(np.r_[0.0, kn, L])
    grid = np.unique(np.r_[np.linspace(0.0, L, PT.N_GRID), kn, 0.5 * (kn[1:] + kn[:-1])])
    T, ts, y, yd, ydd, ratio_v, ratio_a, it, s_arr = _time_on_path(sl, grid, vel, acc, tp.name)
    summ = dict(T=round(T, 4), n_knots=int(len(kn)), knot_dev={}, ratio_v_max=round(ratio_v, 4), ratio_a_max=round(ratio_a, 4), tightenings=it, limits=tags,
                lim_v=[float(x) for x in vel], lim_a=[float(x) for x in acc], slice=dict(s0=s0, s1=s1, reversed=bool(s1 < s0)))
    out = _pack(f"{tp.name}[{s0:.4f}:{s1:.4f}]", T, ts, y, yd, ydd, tp.lift, carry, summ, None)
    out.path, out.s_knots = sl, kn
    out.s_t = None if s_arr is None else s0 + sl.d * s_arr                                     # the part's own path parameter at every DT sample
    if tp.hpath is not None and out.s_t is not None:
        out.full_q = tp.hpath(np.clip(out.s_t, 0.0, 1.0))      # clamped like _SlicePath (the ramp overshoots s by ~3e-7)
        out.hpath = _SlicePath(tp.hpath, s0, s1)
    return out


def time_part(part, name, base_limits, a_plan=None, cmd=None):
    """one HPP part -> TimedPart (rest to rest).  PlanRefused(reason="toppra") when TOPP-RA finds no parametrization."""
    import toppra as ta
    import toppra.algorithm as alg
    import toppra.constraint as tc
    carry = name in CARRY_PARTS
    Y, lift, H = _knots(part, name)
    vel, acc, tags = limits(base_limits, a_plan, carry, cmd, free=name in FREE_PARTS)
    nd = Y.shape[1]
    if len(Y) < 2:                                                     # a still part (e.g. G0 when the start pose is the grasp base pose)
        z = np.zeros((1, nd))
        return _pack(name, 0.0, np.zeros(1), Y[:1], z, z, lift, carry, dict(T=0.0, n_knots=int(len(Y)), knot_dev={}, limits=tags, still=True))
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Y[:, :17], axis=0), axis=1))]
    s /= s[-1]
    if len(s) < 3:
        Y = np.vstack([Y[0], 0.5 * (Y[0] + Y[-1]), Y[-1]])
        H = None if H is None else np.vstack([H[0], 0.5 * (H[0] + H[-1]), H[-1]])
        s = np.array([0.0, 0.5, 1.0])
    path = ta.SplineInterpolator(s, Y)
    hpath = None if H is None else ta.SplineInterpolator(s, H)
    grid = np.unique(np.r_[np.linspace(0.0, 1.0, PT.N_GRID), s, 0.5 * (s[1:] + s[:-1])])   # every knot and mid-knot: the spline bends at the knots
    T, ts, y, yd, ydd, ratio_v, ratio_a, it, s_arr = _time_on_path(path, grid, vel, acc, name)
    mid = path(0.5 * (s[1:] + s[:-1]))                                 # mid-knot: spline vs the straight sample-to-sample line
    lin = 0.5 * (Y[1:] + Y[:-1])
    dev = np.abs(mid - lin)
    knot_dev = dict(base_xy_m=float(np.linalg.norm(dev[:, :2], axis=1).max()), yaw_rad=float(dev[:, 2].max()), arm_rad=float(dev[:, 3:17].max()))
    if carry:
        knot_dev["crate_m"] = float(np.linalg.norm(dev[:, 17:20], axis=1).max())
    summ = dict(T=round(T, 4), n_knots=int(len(s)), knot_dev=knot_dev, ratio_v_max=round(ratio_v, 4), ratio_a_max=round(ratio_a, 4), tightenings=it,
                limits=tags, lim_v=[float(x) for x in vel], lim_a=[float(x) for x in acc])
    full = None if hpath is None or s_arr is None else hpath(s_arr)
    tp = _pack(name, T, ts, y, yd, ydd, lift, carry, summ, full)
    tp.path, tp.hpath, tp.s_t, tp.s_knots = path, hpath, s_arr, np.asarray(s, float)      # kept for retime_slice (the SAME spline is re-timed; no spline is rebuilt from cut knots)
    return tp


def _pack(name, T, ts, y, yd, ydd, lift, carry, summ, full=None):
    return TimedPart(full_q=full, name=name, T=float(T), t=np.asarray(ts, float), base=y[:, :3], base_d=yd[:, :3], lift=float(lift),
                     left=y[:, 3:10], right=y[:, 10:17], left_d=yd[:, 3:10], right_d=yd[:, 10:17], left_dd=ydd[:, 3:10], right_dd=ydd[:, 10:17],
                     crate=y[:, 17:20] if carry else None, crate_dd=ydd[:, 17:20] if carry else None, summary=summ)


def wb_refs(tp):
    """the payload of the ("wb_track", refs, T) phase."""
    """y = [base x, y, yaw, left 7, right 7 (, crate xyz on carry parts)] with y_d, y_dd at DT and its true limits lim_v / lim_a: the executor's path clock
    (executor._clock_step) keeps |y_dd| of the slowed reference within lim_a."""
    out = dict(t=tp.t, base=tp.base, base_d=tp.base_d, lift=tp.lift, left=tp.left, right=tp.right, left_d=tp.left_d, right_d=tp.right_d,
               part=tp.name.split("[")[0], s_t=tp.s_t)           # part + path parameter at every sample: where a path-clock stop ended (executor._wb_stop)
    if "lim_v" in tp.summary:
        cols = [tp.base, tp.left, tp.right] + ([tp.crate] if tp.crate is not None else [])
        y = np.hstack(cols)
        yd = np.gradient(y, DT, axis=0) if len(y) > 1 else np.zeros_like(y)
        yd[:, 0:3], yd[:, 3:10], yd[:, 10:17] = tp.base_d, tp.left_d, tp.right_d
        ydd = np.gradient(yd, DT, axis=0) if len(y) > 1 else np.zeros_like(y)
        ydd[:, 3:10], ydd[:, 10:17] = tp.left_dd, tp.right_dd
        if tp.crate_dd is not None:
            ydd[:, 17:20] = tp.crate_dd
        n = y.shape[1]
        out.update(y_d=yd, y_dd=ydd, lim_v=np.asarray(tp.summary["lim_v"][:n]), lim_a=np.asarray(tp.summary["lim_a"][:n]))
    return out


def _q_ref(tp):
    def f(t):
        k = int(np.clip(round(float(t) / DT), 0, len(tp.t) - 1))
        return {s: (getattr(tp, s)[k], getattr(tp, f"{s}_d")[k], getattr(tp, f"{s}_dd")[k]) for s in SIDES}
    return f


def segments(sol, base_limits, a_plan=None, cmd=None):
    """an HPP solution {part: part dict} -> (list of Segment, {part: summary}).  Parts in ORDER that the solution holds; a "grasp"-mode
    solution (G0..G2 present) gets a zero-length weld-on segment between G2 and P1; every solution ends with a zero-length release segment.
    meta["claw"] = the state of both claws during the segment (binary, USER 2026-12-14): "open" in the parts that do not hold the object, "closed" from the weld-on to the release.  The weld-on closes
    them (the command is 0, the handle stops the jaws), the release of a grasp-mode plan opens them fully (checked by the server: release_open)."""
    names = [n for n in ORDER if n in sol]
    if not names:
        raise ValueError("hpp_plan.segments: no parts in the solution")
    out, summ = [], {}
    welded = {s: True for s in SIDES}
    free = {s: False for s in SIDES}
    t = 0.0

    def add(**kw):
        nonlocal t
        sg = Segment(t0=t, t1=t + kw.pop("T"), **kw)
        out.append(sg)
        t = sg.t1                                                       # cumulative start time: t0 = sum of the earlier durations

    v_b, a_b, w_b, al_b = (float(x) for x in base_limits)
    box = BX.as_dict(BX.CommandBox(v=v_b, a=a_b, w=w_b, alpha=al_b, src=f"hpp base_limits (base command {cmd})"))      # the command box the whole-body track drives inside
    for n in names:
        tp = time_part(sol[n], n, base_limits, a_plan, cmd)
        summ[n] = tp.summary
        if n == "P1" and "G2" in names:
            add(T=0.0, mode="grasp", weld=dict(welded),
                meta=dict(part="weld_on", planner="hpp", claw="closed", phases=[("claw", 0.0, None), ("weld", True)], q_hold=_q_hold(out), backup_phases=None, accel=None))
        meta = dict(part=n, planner="hpp", claw="closed" if n in CARRY_PARTS else "open", phases=[("wb_track", dict(wb_refs(tp), box=box), tp.T)], timing=tp.summary, full_q=tp.full_q,
                    backup_phases=_backup(tp, n), accel=dict(source="hpp_timed", base_cmd=cmd, a_plan=a_plan, limits=tp.summary.get("limits")))
        if n == "G2":
            meta["q_hold"] = {s: np.array(getattr(tp, s)[-1], float) for s in SIDES}   # the grasp pose the carry starts from
        add(T=tp.T, mode=PART_MODE[n], q_ref=_q_ref(tp), weld=dict(welded if n in CARRY_PARTS else free), meta=meta)
    add(T=0.0, mode="release", weld=dict(free),
        meta=dict(part="release", planner="hpp", claw="open", phases=[("hold", 0.2), ("weld", False), *([("claw", 1.0, None)] if "G2" in names else []), ("hold", 0.5)], backup_phases=None, accel=None))
    return out, summ


def _q_hold(segs):
    """the hold pose of the latest grasp part in `segs` (the weld-on segment carries it)."""
    g = next((sg for sg in reversed(segs) if sg.meta.get("part") == "G2"), None)
    return None if g is None else g.meta["q_hold"]


def _backup(tp, name):
    """meta["backup_phases"] of a timed part (the executor reads the key on every segment).  The arms-only parts that hold the object stop and hold; a part
    whose base moves stops the base first (path_timing.BASE_STOP_MAX_S); a free part that does not move the
    base has none.  No certificate backs these (the HPP plan has no Rule 1 row): they are the plain stop / hold, no retrace."""
    base_moves = bool(np.ptp(tp.base, axis=0).max() > 1e-6)           # MODEL: any base displacement above rounding
    if base_moves:
        return [("base_stop", PT.BASE_STOP_MAX_S), ("hold", 0.5)]
    if name in CARRY_PARTS:
        return [("stop", TY.STOP_T_S), ("hold", 1.0)]
    return None


def recheck_rows(segs, mapping):
    """the timed reference of every timed part of `segs` as FULL HPP rows (planners/hpp_planner.timed_full_q) -> {part: (n, nq_full)}, the input of
    planners/hpp_planner.recheck (USER 2026-11-29 "yes to 1").  A part without full_q (no hpp_q, or no ramp) raises ValueError: never skipped."""
    from world_model.v2.planners import hpp_planner as HPL
    out = {}
    for sg in segs:
        ph = sg.meta.get("phases")
        if not ph or ph[0][0] != "wb_track" or ph[0][2] <= 0:
            continue
        refs, fq = ph[0][1], sg.meta.get("full_q")
        if fq is None:
            raise ValueError(f"{sg.meta['part']}: no FULL q for the timed recheck")
        out[sg.meta["part"]] = HPL.timed_full_q(np.hstack([refs["base"], refs["left"], refs["right"]]), fq, mapping)
    return out
