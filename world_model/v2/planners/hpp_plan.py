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

Tube (USER 2026-12-15, STELA-style; the run-time obstacle problem is a planning problem): attach_tube(sol, clearance_fn, e_arm, levels) stores, per base-drive part (G0, P2), the exact planned clearance d_plan at the
knots and the tube radius r = d_plan - CLEARANCE_MIN - e_arm (tube_radius) in sol[part]["tube"]; time_part reads it: the base speed limit of the SAME TOPP-RA call becomes path-varying, <= v_allow(r(s)) (the largest
command level whose MEASURED tracking error e(level) <= r), one limit list, no post-hoc clipping; a knot whose r is below the smallest level's error refuses (PlanRefused reason "tube_too_thin"); wb_refs carries
refs["tube"] = dict(r (n+1,) at the DT samples) for the executor / follower (controllers/base_mpc tube rows, drive.BaseDriver stop).

time_part(part, name, base_limits, a_plan, cmd) -> TimedPart;  segments(sol, base_limits, a_plan, cmd) -> list of Segment (mode, weld, meta["phases"] = [("wb_track", refs, T)]).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from world_model.v2.core import base_box as BX
from world_model.v2.core import tube_error as TE
from world_model.v2.core.types import DT, SIDES, PlanRefused, Segment
from world_model.v2.core import types as TY
from world_model.v2.planners import path_timing as PT

PART_MODE = dict(G0="approach", G1="pregrasp", G2="grasp", P1="lift", P2="carry", P3="place")
CARRY_PARTS = ("P1", "P2", "P3")
FREE_PARTS = ("G0", "G1", "G2")
ORDER = ("G0", "G1", "G2", "P1", "P2", "P3")
LIFT_TOL_M = 1e-9            # MODEL: the server locks the lift joints by equal bounds; any motion above rounding is a bug
JUMP_ABS_RAD = 0.05          # USER-approved ASSUMED 2026-12-15 (= planners/hpp/server.JUMP_ABS_RAD): a step is a jump only if it is also larger than this absolute floor [rad]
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
    tube: dict | None = dataclasses.field(default=None, repr=False, compare=False)   # dict(r_knots (n_knots,), levels, e_arm, ...) of a tube part (module doc); None = no tube
    r_t: np.ndarray | None = dataclasses.field(default=None, repr=False, compare=False)   # (n+1,) tube radius at every DT sample (None: no tube)
    lim_a_t: np.ndarray | None = dataclasses.field(default=None, repr=False, compare=False)   # (n+1, nd) the true accel limits at every DT sample (the level's box on a tube part); None = the constants


def arm_scale(name):
    """the arm speed scale k of a part (USER 12-15 "0.35", core/config.arm_scale_g1): TOPP-RA's arm joint velocity and acceleration limits x k.  G1 only; every other part 1.0.
    The scale multiplies path_timing.vlim() and QDD_MAX first (as runs/arm_track_parts measured it), the free-part JPATH_SPEED_FRAC then applies as before."""
    from world_model.v2.core.config import config
    return float(config().arm_scale_g1) if name == "G1" else 1.0


def limits(base_limits, a_plan=None, carry=False, cmd=None, free=False, scale=1.0):
    """base_limits = (v_max, a_max, w_max, alpha_max) -> (vel (n,), acc (n,), tags) of the y vector of time_part.  free: a free-arm part (G0-G2).  scale: the arm speed scale k of the part (arm_scale)."""
    v_b, a_b, w_b, al_b = (float(x) for x in base_limits)
    k = float(scale)
    v_arm, a_arm = PT.vlim() * k * (PT.JPATH_SPEED_FRAC if free else 1.0), float(PT.QDD_MAX) * k
    vel = np.r_[np.full(2, BX.INSCRIBED * v_b / np.sqrt(2.0)), w_b, v_arm, v_arm]          # per axis: |v_xy| <= INSCRIBED v, inside the MPC's 8-gon rows (review 12-03 step 5 U1)
    acc = np.r_[np.full(2, BX.INSCRIBED * a_b / np.sqrt(2.0)), al_b, np.full(14, a_arm)]
    if carry:
        vel = np.r_[vel, np.full(3, PT.BIG_VEL)]
        acc = np.r_[acc, np.full(3, float(a_plan) if a_plan is not None else PT.BIG_VEL)]
    tags = dict(base_cmd=cmd, base_limits=[v_b, a_b, w_b, al_b], base="core/base_box.box_of(cmd) (grid shape ASSUMED there); per-axis INSCRIBED v/sqrt2, INSCRIBED a/sqrt2: the reference norm stays inside the MPC's inscribed 8-gon (MODEL)",
                arm_v="path_timing.vlim (config.MANUAL, SPEC)" + (f" x path_timing.JPATH_SPEED_FRAC={PT.JPATH_SPEED_FRAC} (ASSUMED there)" if free else ""), arm_a=f"path_timing.QDD_MAX={PT.QDD_MAX} (ASSUMED, USER 11-17)",
                arm_scale=k, arm_scale_tag=("USER 12-15 \"0.35\" (core/config.arm_scale_g1; MEASURED max 12.91 mm over n = 11 at 0.35 vs the 15.45 mm margin, arm_track_parts_2026-12-15)" if k != 1.0 else "1.0 (no limit)"),
                crate_a=None if not carry else (f"a_plan={a_plan}" if a_plan is not None else "none (a_plan not given)"),
                ramp=f"path_timing.RAMP_T_S={PT.RAMP_T_S} (ASSUMED, USER 11-17)")
    return vel, acc, tags


# ---- the tube (USER 2026-12-15) ------------------------------------------------------------------------------------------------------
TUBE_PARTS = ("G0", "P2")      # MODEL: the base-drive parts (the base moves with free / welded arms); P1 / P3 hold the base still
ARM_LEVER_M = 1.0              # FALLBACK only (parts attached without the geometry, e.g. test stubs): the per-joint lever of an arm.  Production attaches the computed levers (tube["arm_lever"], base_sweep joint_levers: MODEL, geometry)
H_FLOOR = 0.05                 # MODEL: |n_h| is floored at this in r = x / max(|n_h|, H_FLOOR): dividing by a LARGER number only makes r smaller, so the floor never overstates r (a pair with x < 0 is not floored: it refuses)
R_CAP_M = 0.9                  # MODEL m: tube radii are capped here (the sweep evaluates pairs within D_CAP_M = 1.0 m: an unevaluated pair has x / |n_h| >= 1.0 - clr - e_arm > R_CAP_M)
PAIR_KEEP_M = 0.1              # MODEL m: pairs whose radius exceeds R_CAP_M + this are dropped from the stored pair lists (they cannot bind between knots either: knot spacing is mm)


def tube_radius(d_plan, e_arm, clr):
    """r = d_plan - CLEARANCE_MIN - e_arm (MODEL): the planned clearance minus the 5 mm and the MEASURED arm-track deviation (the card m_move_fixed reads).  Array in, array out."""
    return np.asarray(d_plan, float) - float(clr) - np.asarray(e_arm, float)


EnvelopeError, as_error_model = TE.EnvelopeError, TE.as_error_model     # core/tube_error.py: the error-model interface (swap point: backends/tube_clearance.error_model)


def v_allow(r, levels, part=None):
    """the largest speed whose tracking error e(v) <= r (EnvelopeError of `levels`, or any error model).  r array -> v array.  A radius below the lowest level's error raises PlanRefused(reason="tube_too_thin", part, r)
    (no exemption: review F1 2026-12-15 removed the rest-end zone raise)."""
    m = as_error_model(levels)
    r = np.asarray(r, float)
    bad = r < m.e_min
    if np.any(bad):
        i = int(np.argmin(np.where(bad, r, np.inf)))
        raise PlanRefused(f"hpp_plan: the tube of {part} is too thin: r = {1e3 * float(r.flat[i]):.1f} mm at knot {i} < the lowest measured level's tracking error {1e3 * m.e_min:.1f} mm "
                          f"(r = d_plan - CLEARANCE_MIN - e_arm)", reason="tube_too_thin", part=part, detail=dict(index=int(i), r_m=float(r.flat[i]), e_min_m=float(m.e_min)))
    v = m.v_allow(r)
    return np.where(np.isnan(v), m.levels[0][0], v)


def pair_radius(x, h):
    """per-pair tube radius (MODEL, sound): base drift moves every robot point HORIZONTALLY by <= D = |dxy| + rho |dpsi|; with the pair's separating plane kept fixed, every robot point's signed distance to it changes by
    <= |n_h| D, so the pair keeps clearance c while |n_h| D <= d - c (- e_arm).  x = d - map_error - c - e_arm, h = |n_h|: r = x / max(h, H_FLOOR) (x >= 0), r = x (x < 0: already violated, refuses).  Arrays in, array out."""
    x, h = np.asarray(x, float), np.asarray(h, float)
    return np.where(x >= 0.0, x / np.maximum(h, H_FLOOR), x)


ARM_STILL_RAD = 1e-6           # ASSUMED rad (numerical zero): a knot whose planned arm joints equal both neighbours' within this has STILL arms (the hold error applies, not the travel deviation).  Raised to the user with the e_hold value.


def arm_still(q_arms, tol=None):
    """(n,) bool per waypoint: the planned arm joints (n, 14) do not move over the intervals on both sides of the waypoint (max |dq| <= tol, default ARM_STILL_RAD)."""
    tol = ARM_STILL_RAD if tol is None else float(tol)
    dq = np.abs(np.diff(np.asarray(q_arms, float), axis=0)).max(axis=1) if len(q_arms) > 1 else np.zeros(0)
    mv = dq > tol
    out = np.ones(len(q_arms), bool)
    out[:-1] &= ~mv
    out[1:] &= ~mv
    return out


def attach_tube(sol, clearance_fn, e_arm, levels, clr, map_error_m=0.0, parts=TUBE_PARTS, rho=None, arm_lever=None, e_hold=None):
    """store the tube of every base-drive part of `sol` in place: sol[name]["tube"] = dict(d (n,), r (n,), x / h (per-waypoint pair lists), e_arm, model, levels, clr, map_error_m, rho, arm_lever).
    clearance_fn.pairs(name, part, idxs) -> per waypoint (d (m,), h (m,), names (m,)): EVERY pair within reach of the FULL planned configuration (base pose, both arms, on the carry part the load at its planned pose, vs
    the believed scene) with its horizontal normal part h = |n_h|; r_k = min over pairs of pair_radius(d - map_error - c - e_arm, h), capped at R_CAP_M.  A clearance_fn without .pairs (only .many or a plain
    callable: distance only) is the isotropic special case h = 1.  levels = [(cmd, e_m)] or an error model.  rho = the run's lever (tube_clearance.run_lever); arm_lever = (14,) computed per-joint levers (base_sweep
    joint_levers) for the between-knot bound.  map_error_m (MODEL set half-width, not drift) is subtracted from every d.  Between waypoints: _tube_record.
    e_arm = the MEASURED arm-track TRAVEL deviation, applied at the waypoints where the planned arm joints move (arm_still false); e_hold (None = e_arm everywhere) = the MEASURED arm HOLD error (tube_clearance.
    arm_hold), applied where the planned arms are still: the per-waypoint value is stored as tube["e_arm_k"]."""
    out = {}
    for name in parts:
        part = sol.get(name)
        if part is None or "q" not in part or len(part["q"]) < 2:
            continue
        n = len(part["q"])
        idx = np.arange(n)
        pr = getattr(clearance_fn, "pairs", None)
        still = arm_still(np.asarray(part["q"], float)[:, 4:18]) if e_hold is not None else np.zeros(n, bool)
        e_k = np.where(still, float(e_hold) if e_hold is not None else 0.0, float(e_arm))
        shift_k = float(map_error_m) + float(clr) + e_k
        if pr is not None:
            P = pr(name, part, idx)
            xs, hs, rk, dk, names = [], [], np.empty(n), np.empty(n), []
            for i, (d_, h_, nm_) in enumerate(P):
                d_, h_ = np.asarray(d_, float), np.asarray(h_, float)
                x_ = d_ - shift_k[i]
                rp = pair_radius(x_, h_)
                j = int(np.argmin(rp)) if len(rp) else -1
                rk[i] = min(float(rp[j]) if j >= 0 else R_CAP_M, R_CAP_M)
                dk[i] = float(d_.min()) if len(d_) else float("inf")
                names.append((tuple(nm_[j]), float(h_[j])) if j >= 0 else (("", ""), 1.0))
                keep = rp < R_CAP_M + PAIR_KEEP_M
                xs.append(x_[keep])
                hs.append(h_[keep])
            d, r = dk, rk
        else:
            many = getattr(clearance_fn, "many", None)
            d = np.asarray(many(name, part, idx), float) if many is not None else np.array([float(clearance_fn(name, part, int(i))) for i in idx])
            r = np.minimum(tube_radius(d - float(map_error_m), e_k, clr), R_CAP_M)
            xs, hs, names = None, None, None
        model = as_error_model(levels)
        part["tube"] = out[name] = dict(d=d, r=r, x=xs, h=hs, pair_at=names, e_arm=float(e_arm), e_hold=None if e_hold is None else float(e_hold), e_arm_k=e_k, model=model, levels=list(model.levels), clr=float(clr), map_error_m=float(map_error_m), n_eval=int(n),
                                       rho=None if rho is None else float(rho), arm_lever=None if arm_lever is None else np.asarray(arm_lever, float))
    return out


def _keep_mask(part, name):
    """the knots `_knots` keeps (consecutive waypoints closer than KNOT_EPS are merged)."""
    q = np.asarray(part["q"], float)
    base = q[:, :3].copy()
    base[:, 2] = np.unwrap(base[:, 2])
    Y = np.hstack([base, q[:, 4:18]])
    if name in CARRY_PARTS:
        Y = np.hstack([Y, np.asarray(part["hpp_q"], float)[:, -7:-4]])
    ds = np.linalg.norm(np.diff(Y[:, :17], axis=0), axis=1)
    return np.r_[True, ds > KNOT_EPS]


def _tube_chords(Y, path, s, rho, lever):
    """per knot interval: (pt, arm, dev_pt, dev_arm): pt = the base's robot-point travel |dxy| + rho |dyaw| (horizontal); arm = sum_j lever_j |d arm joint j| (the distance any distal point moves, any direction; lever
    (14,) = the computed per-joint levers); dev_* = the spline's deviation from the straight knot-to-knot line in the same two measures, the max over 3 interior samples (sampled, not a bound)."""
    q = Y[:, :17]
    dq = np.diff(q, axis=0)
    pt = np.linalg.norm(dq[:, :2], axis=1) + rho * np.abs(dq[:, 2])
    arm = np.abs(dq[:, 3:17]) @ lever
    dev_pt, dev_arm = np.zeros(len(dq)), np.zeros(len(dq))
    for f in (0.25, 0.5, 0.75):
        dv = np.abs(np.asarray(path(s[:-1] + f * np.diff(s)))[:, :17] - (q[:-1] + f * dq))
        dev_pt = np.maximum(dev_pt, np.linalg.norm(dv[:, :2], axis=1) + rho * dv[:, 2])
        dev_arm = np.maximum(dev_arm, dv[:, 3:17] @ lever)
    return pt, arm, dev_pt, dev_arm


def _half_bound(x, h, arm_h, pt_h):
    """the radius bound valid over a half interval from the knot whose pairs are (x, h): the planes of the pairs stay fixed; the planned motion over the half moves points by <= pt_h horizontally (signed distance
    change <= |n_h| pt_h) and arm_h in any direction: D <= (x - arm_h) / max(h, H_FLOOR) - pt_h for x - arm_h >= 0, else the (negative) x - arm_h - pt_h.  Min over the pairs; R_CAP_M when none."""
    if len(x) == 0:
        return R_CAP_M
    num = x - arm_h
    return float(min(R_CAP_M, np.min(np.where(num >= 0.0, num / np.maximum(h, H_FLOOR), num) - pt_h)))


def _binding(pairs, names, wp_idx, i, arm_h, pt_h, tube):
    """the pair that sets r_int[i] (the tighter of the two half-interval bounds, knots i and i + 1): -> dict(text, knot, pair, h, x_m, d_m).  The named pair, |n_h|, and x = d - map_error - CLEARANCE_MIN - e_arm with its terms."""
    best = None
    for k in (i, i + 1):
        x, h = np.asarray(pairs[k][0], float), np.asarray(pairs[k][1], float)
        if len(x) == 0:
            continue
        num = x - arm_h
        rr = np.where(num >= 0.0, num / np.maximum(h, H_FLOOR), num) - pt_h
        j = int(np.argmin(rr))
        if best is None or rr[j] < best[0]:
            best = (float(rr[j]), k, j, float(x[j]), float(h[j]))
    if best is None:
        return dict(text="no pair (distance-only tube)", knot=None, pair=None, h=None, x_m=None, d_m=None)
    _, k, j, x, h = best
    nm = None                                                  # names[waypoint] = ((robot geom, obstacle), |n_h|) of the pair with the smallest r at that waypoint; the binding one over a half interval can be another pair
    if names is not None and wp_idx is not None and k < len(wp_idx) and int(wp_idx[k]) < len(names):
        (rg, ob), hn = names[int(wp_idx[k])]
        nm = f"({rg}, {ob})" if abs(float(hn) - h) < 1e-9 else f"(a pair with |n_h| {h:.2f}; the knot's tightest pair is ({rg}, {ob}), |n_h| {float(hn):.2f})"
    ek = tube.get("e_arm_k")
    ea_kind = "e_arm"
    if ek is not None and wp_idx is not None and k < len(wp_idx) and int(wp_idx[k]) < len(ek):
        ea = float(ek[int(wp_idx[k])])
        ea_kind = "e_hold (arms still)" if tube.get("e_hold") is not None and abs(ea - float(tube["e_hold"])) < 1e-12 and abs(ea - float(tube.get("e_arm", 0.0))) > 1e-12 else "e_arm (travel)"
    else:
        ea = float(tube.get("e_arm", 0.0))
    me, clr = float(tube.get("map_error_m", 0.0)), float(tube.get("clr", 0.0))
    d = x + me + clr + ea
    mp_name, mp_val = ("map_error - ", f" - map_error {1e3 * me:.1f}") if me else ("", "")                    # 0 since USER 2026-12-15 ("Both"): d is measured in the GROWN scene, no scalar is subtracted
    txt = (f"binding pair {nm} at knot {k}: |n_h| = {h:.2f}, x = d - {mp_name}CLEARANCE_MIN - e_arm = {1e3 * x:.1f} mm "
           f"(d {1e3 * d:.1f}{mp_val} - CLEARANCE_MIN {1e3 * clr:.1f} - {ea_kind} {1e3 * ea:.1f})")
    return dict(text=txt, knot=int(k), pair=nm, h=h, x_m=x, d_m=d, map_error_m=me, clr_m=clr, e_arm_m=ea)


def _tube_record(tube, rk, pairs, Y, s, path, name, base_limits, wp_idx=None):
    """the tube of a part at its TOPP-RA knots: r at the knots (true: per-pair, horizontal normal), the sound radius over each knot interval
        r_int = min( bound from knot i's pairs over the first half, bound from knot i+1's pairs over the second half )   (_half_bound: planes fixed at the knot, planned base + arm motion over the half and the spline's
        deviation subtracted; the base motion scales with |n_h|, the arm motion does not),
    and r_eff = r_int = the radius the plan AND the run-time rows use (ONE function: tube_r_at).
    pairs = [(x (m,), h (m,))] per knot (x = d - map - c - e_arm); None = distance only (h = 1, one pair x = r).
    ONE rule everywhere (review F1, 2026-12-15): admit only if r_int >= e_min at every interval, and send r_int itself to run time.  There is no rest-end exemption: a raise of r_int to e_min near the ends would let the
    run accept a deviation of e_min where the geometry proves only r_int (which can be 0), and "the error is smaller below the lowest level's speed" is not measured.  r_int < e_min anywhere refuses (tube_too_thin)."""
    model = as_error_model(tube.get("model") or tube["levels"])
    rho = float(tube.get("rho") or 0.0)
    lever = np.asarray(tube["arm_lever"], float) if tube.get("arm_lever") is not None else np.full(14, ARM_LEVER_M)
    pt, arm, dev_pt, dev_arm = _tube_chords(Y, path, s, rho, lever)
    cum = np.r_[0.0, np.cumsum(pt)]
    tot = float(cum[-1])
    if pairs is None:
        pairs = [(np.array([float(r_)]), np.array([1.0])) for r_ in rk]
    r_int = np.empty(len(pt))
    for i in range(len(pt)):
        a_h, p_h = 0.5 * arm[i] + dev_arm[i], 0.5 * pt[i] + dev_pt[i]
        r_int[i] = min(_half_bound(*pairs[i], a_h, p_h), _half_bound(*pairs[i + 1], a_h, p_h))
    bad = (r_int < 0.0) | (r_int < model.e_min)
    if np.any(bad):
        i = int(np.argmin(np.where(bad, r_int, np.inf)))
        bind = _binding(pairs, tube.get("pair_at"), wp_idx, i, 0.5 * arm[i] + dev_arm[i], 0.5 * pt[i] + dev_pt[i], tube)
        raise PlanRefused(f"hpp_plan: the tube of {name} is too thin: r = {1e3 * float(r_int[i]):.1f} mm between knots {i} and {i + 1} (knot r {1e3 * float(min(rk[i], rk[i + 1])):.1f} mm, planned motion over the half "
                          f"interval: base {1e3 * float(0.5 * pt[i]):.1f} mm + arms {1e3 * float(0.5 * arm[i]):.1f} mm, spline dev {1e3 * float(dev_pt[i] + dev_arm[i]):.1f} mm) < "
                          f"{'0' if r_int[i] < 0 else f'the lowest measured level error {1e3 * model.e_min:.1f} mm'} (r = min over pairs of (d - CLEARANCE_MIN - e_arm) / |n_h|, d in the grown scene); {bind['text']}",
                          reason="tube_too_thin", part=name, detail=dict(index=i, r_m=float(r_int[i]), e_min_m=float(model.e_min), pt_m=float(pt[i]), arm_m=float(arm[i]),
                                                                      dev_m=float(dev_pt[i] + dev_arm[i]), binding=bind))
    r_eff = r_int
    lvl = model.v_allow(r_eff)
    lvl = np.where(np.isnan(lvl), model.levels[0][0], lvl)
    return dict(s_knots=np.asarray(s, float), r_knots=rk, r_int=r_int, r_eff_int=r_eff, level_int=lvl, chord=pt + arm, pt=pt, arm=arm, dev=dev_pt + dev_arm, pt_total=tot,
                model=model, levels=list(model.levels), part=name, e_arm=tube["e_arm"], clr=tube["clr"], map_error_m=tube["map_error_m"], rho=tube.get("rho"), arm_lever=lever,
                pair_at=tube.get("pair_at"), h_floor=H_FLOOR, r_cap_m=R_CAP_M)


def _tube_pick(tk, s, arr):
    """arr (one value per knot interval) at the path parameters s: the interval's value inside it, the MIN of the two neighbours at a knot."""
    sk, tol = tk["s_knots"], 1e-9
    s = np.asarray(s, float)
    lo = np.clip(np.searchsorted(sk, s - tol, side="right") - 1, 0, len(arr) - 1)
    hi = np.clip(np.searchsorted(sk, s + tol, side="right") - 1, 0, len(arr) - 1)
    return np.minimum(arr[lo], arr[hi])


def tube_r_at(tk, s):
    """r_eff at the part's path parameters s: THE radius of the part (the plan's speed limit, wb_refs' r (n+1,) rows, the driver's stops read this one function)."""
    return _tube_pick(tk, s, tk["r_eff_int"])


def tube_level_at(tk, s):
    """the speed level (command x of the card grid / the model) allowed at s: the largest v with e(v) <= r_eff(s)."""
    return _tube_pick(tk, s, tk["level_int"])


class _AccVarying:
    """toppra acceleration constraint with limits that vary along the path: alim(s array) -> (n, dof) magnitudes (Interpolation discretisation, as JointAccelerationConstraint)."""

    def __new__(cls, alim, dof):
        import toppra.constraint as tc
        from toppra.constraint import canlinear_colloc_to_interpolate

        class _C(tc.JointAccelerationConstraint):
            def compute_constraint_params(self, path, gridpoints, *args, **kwargs):
                g_ = np.asarray(gridpoints, float)
                ps, pss = path(g_, order=1).reshape((-1, path.dof)), path(g_, order=2).reshape((-1, path.dof))
                A = np.asarray(alim(g_), float)
                F = np.tile(np.vstack([np.eye(dof), -np.eye(dof)]), (len(g_), 1, 1))
                return canlinear_colloc_to_interpolate(ps, pss, np.zeros_like(ps), F, np.hstack([A, A]), None, None, g_, identical=False)
        c = _C(np.tile([-1.0, 1.0], (dof, 1)))
        c.identical = False                                       # F, g differ per grid point
        return c


class _Lims:
    """the ONE path-varying limit list of a base-moving part (joint speed v_i(s), joint accel a_i(s)) for the single TOPP-RA call:
      the tube: at s the allowed level x = tube_level_at; the WHOLE base box of that level, box_of(x) = (v, a, w, alpha), scales the planned box: base x, y speed and accel by min(1, x / v_plan) and min(1, x / a_plan), the
        yaw rate and yaw accel by min(1, w(x) / w_plan), min(1, alpha(x) / alpha_plan) (each card level x was measured at box_of(x), so its error e(x) holds only inside that box);
      the steer swing: s_dot <= STEER_SWING_RATE / max_m |theta_m'(s)|, written |q_i'(s)| * B(s) on every joint (sampled at the TOPP-RA grid points; the eps_u hold floor swing_eps is an ASSUMPTION)."""

    def __init__(self, path, tk, base_limits, moves, eps_u, s_of=lambda s: s):
        self.path, self.tk, self.moves, self.eps_u, self.s_of = path, tk, moves, eps_u, s_of
        self.bl = tuple(float(x) for x in base_limits)
        self._sw = {}

    def mult(self, s):
        s = np.atleast_1d(np.asarray(s, float))
        if self.tk is None:
            return np.ones((len(s), 4))
        x = tube_level_at(self.tk, self.s_of(s))
        v, a, w, al = self.bl
        return np.column_stack([np.minimum(1.0, x / v), np.minimum(1.0, x / a), np.minimum(1.0, np.minimum(2.0 * x, BX.YAW_CAP) / w), np.minimum(1.0, np.minimum(2.0 * x, BX.YAW_CAP) / al)])

    def _swing(self, s):
        key = float(s)
        g = self._sw.get(key)
        if g is None:
            sv = np.array([key])
            g = np.abs(self.path(sv, 1))[0] * (STEER_SWING_RATE / max(float(swing_rate(self.path, sv, self.eps_u)[0]), 1e-9))
            self._sw[key] = g
        return g

    def v(self, s, v_eff, scale=1.0):
        s = np.atleast_1d(np.asarray(s, float))
        L = np.tile(np.asarray(v_eff, float), (len(s), 1))
        m = self.mult(s)
        L[:, :2] *= m[:, 0:1]
        L[:, 2] *= m[:, 2]
        if self.moves and STEER_SWING_RATE:
            for i, si in enumerate(s):
                L[i] = np.minimum(L[i], scale * self._swing(si))
        return L

    @property
    def a_varies(self):
        return self.tk is not None

    def a(self, s, a_eff):
        s = np.atleast_1d(np.asarray(s, float))
        A = np.tile(np.asarray(a_eff, float), (len(s), 1))
        m = self.mult(s)
        A[:, :2] *= m[:, 1:2]
        A[:, 2] *= m[:, 3]
        return A


# ---- the steer swing (USER 2026-12-15 item 3): the plan never asks a module to turn faster than it can ----------------------------------------
STEER_SWING_RATE = 1.5         # rad/s MEASURED (sim, 2026-12-15, 4 steady-direction-rate arcs at v = 0.1 m/s, n = 1 each, box_stand, translation only): the alignment gate (swerve gate_e0 = 0.30 rad) never dropped at 0.5, 1.0, 1.5 rad/s and dropped (min 0.85, 6 steps) at 2.5 rad/s; this is the largest tested rate without a drop, not a bound.  The swerve steer_rate_max = 4 rad/s is only a TARGET slew (ASSUMED) and is not what the servo follows
SWING_CAP = 1.0e4              # MODEL cap [rad per unit path parameter] of |d theta_m / d s| (numerical guard; the hold floor swing_eps already bounds it)


SWING_V_HOLD = 0.005           # m/s: swerve.Limits.v_hold (ASSUMED there): a module whose pivot speed is below it keeps its steer angle, so a direction change at ~0 module speed costs nothing; sets the floor of |u|^2 below


def swing_eps(lxy, vb_max):
    """the floor eps_u [m per unit s] of a module's pivot-velocity magnitude |u|: module speed = |u| s_dot, cruise s_dot ~ vb_max / lxy (lxy = the base path's xy length), the module holds below SWING_V_HOLD."""
    return SWING_V_HOLD * float(lxy) / max(float(vb_max), 1e-9)


def swing_rate(path, s, eps_u=0.0):
    """max over the 4 modules of |d theta_m / d s| [rad per unit path parameter] at the path parameters s (array): theta_m = the direction of the module pivot's velocity.  MODEL: the pivot of module m is at
    p + R(yaw) r_m (r_m = core/base_box.MODULE_OFFSETS_M, robot frame), its velocity u_m(s) = p' + yaw' J R r_m (J = rotation by +90 deg); the direction does not depend on the speed s_dot, so
    theta_m' = (u x u') / (|u|^2 + eps_u^2) (eps_u = swing_eps: the hold floor) and the module's direction rate is theta_m' s_dot.  0 where the base does not move."""
    s = np.atleast_1d(np.asarray(s, float))
    q, q1, q2 = path(s), path(s, 1), path(s, 2)
    c, sn = np.cos(q[:, 2]), np.sin(q[:, 2])
    out = np.zeros(len(s))
    for rx, ry in BX.MODULE_OFFSETS_M:
        rw = np.column_stack([c * rx - sn * ry, sn * rx + c * ry])
        jr = np.column_stack([-rw[:, 1], rw[:, 0]])
        u = q1[:, :2] + q1[:, 2:3] * jr
        du = q2[:, :2] + q2[:, 2:3] * jr - (q1[:, 2:3] ** 2) * rw
        nn = np.einsum("ij,ij->i", u, u)
        th = np.where(nn > 1e-18, (u[:, 0] * du[:, 1] - u[:, 1] * du[:, 0]) / np.maximum(nn + eps_u ** 2, 1e-18), 0.0)
        out = np.maximum(out, np.minimum(np.abs(th), SWING_CAP))
    return out


def _knots(part, name):
    q = np.asarray(part["q"], float)
    if q.ndim != 2 or q.shape[1] != 18:
        raise ValueError(f"{name}: q must be (n, 18), got {q.shape}")
    if np.ptp(q[:, 3]) > LIFT_TOL_M:
        raise PlanRefused(f"hpp_plan: the lift moves in {name} ({np.ptp(q[:, 3]):.2e} m)", reason="hpp_lift_moved", part=name)
    if name in CARRY_PARTS and len(q) > 2:
        dq = np.abs(np.diff(q[:, 4:18], axis=0)).max(axis=1)         # arm joints, between consecutive HPP waypoints
        pos = dq[dq > KNOT_EPS]
        if len(pos) and dq.max() > JUMP_FACTOR * float(np.median(pos)) and dq.max() > JUMP_ABS_RAD:
            k = int(np.argmax(dq))
            raise PlanRefused(f"hpp_plan: {name} jumps between waypoints {k} and {k + 1} (max arm joint change {dq[k]:.3f} rad vs median spacing {np.median(pos):.4f}, x{JUMP_FACTOR:g} limit and > {JUMP_ABS_RAD:g} rad): "
                              f"the interpolation between them leaves the closed chain", reason="hpp_waypoint_jump", part=name,
                              detail=dict(index=k, max_dq=float(dq[k]), median=float(np.median(pos)), factor=JUMP_FACTOR, abs_floor_rad=JUMP_ABS_RAD))
    base = q[:, :3].copy()
    base[:, 2] = np.unwrap(base[:, 2])
    Y = np.hstack([base, q[:, 4:18]])
    if name in CARRY_PARTS:
        Y = np.hstack([Y, np.asarray(part["hpp_q"], float)[:, -7:-4]])
    ds = np.linalg.norm(np.diff(Y[:, :17], axis=0), axis=1)
    keep = np.r_[True, ds > KNOT_EPS]
    H = np.asarray(part["hpp_q"], float) if "hpp_q" in part else None
    return Y[keep], float(q[0, 3]), (None if H is None or H.ndim != 2 or len(H) != len(q) else H[keep])


def _time_on_path(path, grid, vel, acc, name, lims=None):
    """TOPP-RA + the jerk ramp + the limit-tightening loop on a geometric path object (one copy: time_part and retime_slice).
    -> (T, ts, y, yd, ydd, ratio_v, ratio_a, tightenings, s_arr); s_arr = the path parameter at every DT sample (None when there is no ramp).
    lims (base-moving parts, _Lims): the path-varying joint speed / accel limits (the tube's level box and the steer swing): ONE limit list in this TOPP-RA call (JointVelocityConstraintVarying + _AccVarying);
    the tightening loop measures the ratios against the varying limits at the DT samples."""
    import toppra.algorithm as alg
    import toppra.constraint as tc
    s_of_t = {}

    def solve(v_eff, a_eff):
        if lims is None:
            vcon = tc.JointVelocityConstraint(np.vstack([-v_eff, v_eff]).T)
        else:
            def vfun(s):
                v = lims.v(s, v_eff, float(np.min(v_eff / vel)))[0]
                return np.vstack([-v, v]).T
            vcon = tc.JointVelocityConstraintVarying(vfun)
        acon = _AccVarying(lambda g: lims.a(g, a_eff), len(a_eff)) if (lims is not None and lims.a_varies) else tc.JointAccelerationConstraint(np.vstack([-a_eff, a_eff]).T)
        cons = [vcon, acon]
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
        lim_v = vel[None, :] * np.ones((len(yd), 1))
        lim_a = acc[None, :] * np.ones((len(ydd), 1))
        if lims is not None and s_of_t.get("s") is not None:
            lim_v = np.maximum(lims.v(s_of_t["s"], vel), 1e-4 * vel[None, :])
            if lims.a_varies:
                lim_a = np.maximum(lims.a(s_of_t["s"], acc), 1e-4 * acc[None, :])
        ratio_v, ratio_a = float(np.max(np.abs(yd) / lim_v)), float(np.max(np.abs(ydd) / lim_a))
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
    vel, acc, tags = limits(base_limits, a_crate_axis if carry else None, carry, cmd, free=tp.name in FREE_PARTS, scale=arm_scale(tp.name))
    sl = _SlicePath(tp.path, s0, s1)
    L = float(sl.path_interval[1])
    kn = np.abs(np.asarray(tp.s_knots, float) - s0)
    kn = kn[(kn > 0.0) & (kn < L)] if len(kn) else kn
    kn = np.unique(np.r_[0.0, kn, L])
    grid = np.unique(np.r_[np.linspace(0.0, L, PT.N_GRID), kn, 0.5 * (kn[1:] + kn[:-1])])
    moves = bool(np.ptp(np.asarray(tp.base, float), axis=0).max() > 1e-6)
    lxy = float(np.linalg.norm(np.diff(np.asarray(tp.base, float)[:, :2], axis=0), axis=1).sum())
    lims = _Lims(sl, tp.tube, base_limits, moves, swing_eps(lxy, base_limits[0]), s_of=lambda sl_: s0 + sl.d * np.asarray(sl_, float)) if (tp.tube is not None or moves) else None   # the part's tube rides on its own path parameter
    T, ts, y, yd, ydd, ratio_v, ratio_a, it, s_arr = _time_on_path(sl, grid, vel, acc, tp.name, lims)
    summ = dict(T=round(T, 4), n_knots=int(len(kn)), knot_dev={}, ratio_v_max=round(ratio_v, 4), ratio_a_max=round(ratio_a, 4), tightenings=it, limits=tags,
                lim_v=[float(x) for x in vel], lim_a=[float(x) for x in acc], slice=dict(s0=s0, s1=s1, reversed=bool(s1 < s0)))
    out = _pack(f"{tp.name}[{s0:.4f}:{s1:.4f}]", T, ts, y, yd, ydd, tp.lift, carry, summ, None)
    out.path, out.s_knots = sl, kn
    out.s_t = None if s_arr is None else s0 + sl.d * s_arr                                     # the part's own path parameter at every DT sample
    if tp.tube is not None and out.s_t is not None:
        out.tube = tp.tube
        out.r_t = tube_r_at(tp.tube, np.clip(out.s_t, 0.0, 1.0))
        out.lim_a_t = lims.a(s_arr, acc)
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
    vel, acc, tags = limits(base_limits, a_plan, carry, cmd, free=name in FREE_PARTS, scale=arm_scale(name))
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
    dxy = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Y[:, :2], axis=0), axis=1))]      # xy path length at the knots
    tube = part.get("tube")                                            # the tube of a base-drive part (attach_tube): the base speed limit varies along the path
    tk = None
    if tube is not None:
        rk = np.asarray(tube["r"], float)[_keep_mask(part, name)]
        if len(rk) != len(s) and len(s) == 3:                          # the 2-knot part got a mid knot above
            rk = np.array([rk[0], min(rk[0], rk[-1]), rk[-1]])
        keep = _keep_mask(part, name)
        pairs = None if tube.get("x") is None else [(tube["x"][i], tube["h"][i]) for i in np.where(keep)[0]]
        if pairs is not None and len(pairs) != len(s) and len(s) == 3:     # the 2-knot part got a mid knot: its pairs = both ends' (conservative)
            pairs = [pairs[0], (np.r_[pairs[0][0], pairs[-1][0]], np.r_[pairs[0][1], pairs[-1][1]]), pairs[-1]]
        tk = _tube_record(tube, rk, pairs, Y, s, path, name, base_limits, wp_idx=np.where(_keep_mask(part, name))[0])     # refuses (tube_too_thin) before the TOPP-RA call
    moves = bool(np.ptp(Y[:, :3], axis=0).max() > 1e-6)
    eps_u = swing_eps(dxy[-1], base_limits[0])
    lims = _Lims(path, tk, base_limits, moves, eps_u) if (tk is not None or moves) else None
    T, ts, y, yd, ydd, ratio_v, ratio_a, it, s_arr = _time_on_path(path, grid, vel, acc, name, lims)
    mid = path(0.5 * (s[1:] + s[:-1]))                                 # mid-knot: spline vs the straight sample-to-sample line
    lin = 0.5 * (Y[1:] + Y[:-1])
    dev = np.abs(mid - lin)
    knot_dev = dict(base_xy_m=float(np.linalg.norm(dev[:, :2], axis=1).max()), yaw_rad=float(dev[:, 2].max()), arm_rad=float(dev[:, 3:17].max()))
    if carry:
        knot_dev["crate_m"] = float(np.linalg.norm(dev[:, 17:20], axis=1).max())
    summ = dict(T=round(T, 4), n_knots=int(len(s)), knot_dev=knot_dev, steer_swing=dict(rate_rad_s=STEER_SWING_RATE, applied=moves, enforced="at the TOPP-RA grid points only (sampled, not between them; a cusp between two grid points can exceed it); eps_u hold floor ASSUMED", eps_u=float(eps_u), max_dtheta_ds=float(swing_rate(path, grid, eps_u).max()) if moves else 0.0), ratio_v_max=round(ratio_v, 4), ratio_a_max=round(ratio_a, 4), tightenings=it,
                limits=tags, lim_v=[float(x) for x in vel], lim_a=[float(x) for x in acc])
    full = None if hpath is None or s_arr is None else hpath(s_arr)
    tp = _pack(name, T, ts, y, yd, ydd, lift, carry, summ, full)
    if tk is not None:
        tp.tube = tk
        tp.r_t = None if s_arr is None else tube_r_at(tk, s_arr)
        tp.lim_a_t = None if s_arr is None else lims.a(s_arr, acc)
        k_min = int(np.argmin(tk["r_int"]))
        kn = int(np.argmin(tk["r_knots"]))
        wp_idx = np.where(_keep_mask(part, name))[0]
        pa = tk.get("pair_at")
        pair_min = None if pa is None or kn >= len(wp_idx) else dict(knot=kn, waypoint=int(wp_idx[min(kn, len(wp_idx) - 1)]), robot_geom=pa[int(wp_idx[min(kn, len(wp_idx) - 1)])][0][0],
                                                                    obstacle=pa[int(wp_idx[min(kn, len(wp_idx) - 1)])][0][1], n_h=pa[int(wp_idx[min(kn, len(wp_idx) - 1)])][1])
        tp.summary["tube"] = dict(pair_min=pair_min, r_min_m=float(tk["r_int"].min()), r_knot_min_m=float(tk["r_knots"].min()), r_min_at_s=float(np.asarray(s)[k_min]), e_arm_m=tk["e_arm"], levels=tk["levels"], map_error_m=tk["map_error_m"],
                                  v_allow_min=float(tk["level_int"].min()), chord_max_m=float(tk["chord"].max()), dev_max_m=float(tk["dev"].max()),
                                  rule="r_int = min(r_i, r_i+1) - chord/2 - dev; level(s) = the largest v with e(v) <= r_eff(s); the whole base box of that level in the one TOPP-RA call")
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
    if tp.r_t is not None:
        rho_ = float(tp.tube.get("rho") or 0.0)
        out["tube"] = dict(r=np.asarray(tp.r_t, float), rho=tp.tube.get("rho"), part=tp.name, e_arm=tp.tube["e_arm"], levels=tp.tube["levels"], e_min=float(tp.tube["model"].e_min),
                           v_point_max=float(np.max(np.hypot(tp.base_d[:, 0], tp.base_d[:, 1]) + rho_ * np.abs(tp.base_d[:, 2]))),
                           rule="r_eff = tube_r_at (planners/hpp_plan): r_int = min(r_i, r_i+1) - chord/2 - dev with r = d_plan - CLEARANCE_MIN - e_arm")      # rho: the driver computes RHO_MAX from the geometry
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
        if tp.lim_a_t is not None:
            out["lim_a_t"] = np.asarray(tp.lim_a_t, float)[:, :n]      # per sample: the accel limits of the box of the level allowed there (the clock brakes within THIS, never harder)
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
                meta=dict(part="weld_on", planner="hpp", claw="closed", phases=[("claw", 0.0, None), ("weld", True)], q_hold=_q_hold(out), backup_phases=None, accel=None,
                          claw_tilt=(sol.get("_meta") or {}).get("tilt"),     # the solved claw tilt per claw [deg] and the jaw angle each claw's fingers were locked at in the plan's collision model (None: no tilt block)
                          claw_close_note="the executor closes the claw to command 0 and the tab stops the jaws (hpp_carry.close_grasp); the plan's closed jaw angle is the collision model (MODEL: nyu_hold.hold_opening(pitch=) at the solved tilt), the real stop opening is set by contact"))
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
