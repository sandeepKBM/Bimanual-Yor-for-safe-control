"""checks/base_motion.py -- rows for a MOVING base (table-behind design 3a, 3c).  SIMULATION ONLY; pure math, no sim imports.

Base kinematics (as checks/base_tip): the arms hold their joints, so every point at r (horizontal, from the rotation centre) moves with the base:
    a(r) = a_b + alpha z x r - w^2 r          (flat floor, no vertical acceleration; Coriolis = 0 because the arms hold)
Segment kinds of route R1 (same Accel boxes as base_tip), each a JOINT box (USER 2026-12-03): |a_b| <= a_lin (disc), alpha in +-alpha, w^2 in [0, w^2],
all at once (line: the max over the disc adds a_lin |G_xy| exactly; the alpha / w^2 corners are exact).
Acceleration source: Accel.source "measured" (achieved peaks of the base card, max over n) -> row guarantee "sampled"; "command" (the level caps; the
card contradicts that premise) -> "proof" of the model only: reported, never used to admit (as base_tip).

Row `base_torque` (3a).  Per arm: tau = ID_arm(base motion; arm qd = qdd = 0) + J^T h, h = the LEVER split of the object wrench with acc = a - g.  Everything
is AFFINE in mu = (a_bx, a_by, alpha, w^2) for a fixed contents vertex (rne is affine in the base acceleration and in w^2; the object wrench too), so the
backend is only asked for loads at mu = 0 and the 4 unit steps; the maximum of |tau_j| over the line disc is then exact (|t0_j| + a |g_j|) and over the turn box
exact at its 4 corners.  Contents set: vertices (m_lo / m_hi x COM polytope), as checks/payload.  u = max(max_j |tau_j| / tau_lim_j, |F_claw,z| / F_cap)
over both arms; margin = U_ADMIT - u (the payload u definition, unchanged).  The bodies' own spread about their lumped point enters as an upper bound
(`spread`, an |extra torque| per joint added in the worst direction).  NOT covered: base pitch/bounce and the tracker's feedback torque (MEASURED excess
belongs on the base card), joint friction, contact between segments.

Row `claw_dynamic` (USER 11-22; the per-claw payload row evaluated ON THE BASE MOTION; refuses a load BEFORE the drive).  base_torque's claw term (u_Fz) is the LEVER split of the force, so its Fz does not
move with the base acceleration (measured: u_Fz identical at the commands 0.25, 0.5 and 1.0); this row adds the one acceleration term that moves Fz, the overturning moment of the crate about the claw axis.  Geometry (backend):
claws at q +- g_y u (q = claw midpoint, u = unit claw axis, g_y = half span, both claws at one height), n = u x z (horizontal, perpendicular to u), crate = point masses m_i at p_i (empty crate + contents vertex),
a_i = a_b + alpha z x r_i - w^2 r_i (r_i from the rotation centre; flat floor, a_z = 0).  The claws carry F_z = sum m_i (a_iz + g) = M g and the moment T_q = sum m_i (p_i - q) x (a_i + g z); every
horizontal force is at the claw height or off it by h_i = p_iz - q_z, and only the component of T_q about n is carried by an Fz couple:
    Fz_{L,R} = F_z / 2 +- (T_q . n) / (2 g_y) +- dT / (2 g_y)
      = M g (g_y +- y_c) / (2 g_y)  [static: y_c = COM offset along u]  -  (sum m_i h_i a_i,u) / (2 g_y) [moment of the horizontal acceleration along the claw axis]  +- dT / (2 g_y) [body spread bound, backend].
MODEL assumptions (all tagged): the claws carry the whole n-moment as an Fz couple (the lever rule's own assumption; the real welds also carry some as claw torque, so this is an upper estimate of the static part);
rigid crate and welds; no vertical acceleration (flat floor, base bounce / pitch NOT covered); the arm tracker's lag and vibration are NOT covered; acceleration box = the SAME Accel boxes as base_tip (line: |a_b| <= a_lin, any
direction; turn: a_b = 0, alpha in +-alpha_max, w^2 in {0, w_max^2}; "measured" = the base card).  Fz is affine in (a_bx, a_by, alpha, w^2) for a vertex: the max over the line disc is exact (|f0| + a |G_xy|), over the turn box exact at
its 4 corners.  Refused iff max over vertices x kinds x box of |Fz| > F_cap (the strict_claw cap, carry.py).  margin = F_cap - max |Fz| [N].

Row `base_open_content` (3c, tray of mugs).  Specific force at each mug position (the corners given): f = a - g, |f_xy| / f_z = |a_xy| / g.
Spill |f_xy|/f_z <= 2 (H - h) / D at the fullest fill (open_content.spill_limit / g), slide <= mu_cup (ASSUMED), tip <= D / (2 z_c) with z_c the highest mug COM
over the fill interval.  Quasi-static: slosh, jerk, chatter and creep are NOT covered.  margin = min over the three of (limit - ratio) * g  [m/s^2].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from world_model.v2.checks.base_tip import Accel
from world_model.v2.checks.open_content import spill_limit
from world_model.v2.checks.payload import U_ADMIT
from world_model.v2.checks.row import Row

G = 9.81          # MODEL

GUARANTEE_TORQUE = ("proof under MODEL: rigid weld ASSUMED, quasi-static arms (joint velocities 0 at the hold pose), floating-model inverse dynamics of the arm "
                    "chains under the base motion, lever split of the object wrench (point masses at the lumped COMs + a spread bound), flat level floor, "
                    "no claw rows (user 11-02), the level's acceleration box; base pitch/bounce and the tracker's feedback torque are NOT covered")
GUARANTEE_OPEN = ("proof under MODEL, quasi-static: specific force at the listed positions from the base motion; liquid surface tilt (spill), Coulomb slide, rigid "
                  "mug tip; slosh, jerk, chatter and creep NOT covered")


class BaseLoads(Protocol):
    """physics backend of the torque row (backends/base_envelope.BaseEnvelope)."""
    arms: tuple
    tau_lim: np.ndarray                 # (7,) per joint [Nm]
    F_cap: float                        # per-claw vertical load cap [N]

    def loads(self, vertex, a_b, alpha, w2) -> dict: ...         # vertex = (m, c object frame) -> {arm: (tau (7,), fz)}
    def spread(self, vertex, alpha, w2) -> dict: ...             # {arm: (7,) extra |tau| bound}, alpha >= 0 magnitude


class ClawLoads(Protocol):
    """physics backend of the claw_dynamic row (backends/base_envelope.BaseEnvelope)."""
    F_cap: float                        # per-claw vertical load cap [N]

    def claw_fz(self, vertex, a_b, alpha, w2) -> dict: ...       # {arm: signed Fz (couple model, no spread term)}
    def claw_spread(self, vertex, alpha, w2) -> float: ...       # extra |Fz| bound of the bodies' spread [N], alpha >= 0 magnitude


def _affine(env: BaseLoads, vertex):
    """{arm: (t0 (7,), Gt (7,4), fz0, Gf (4,))} from mu = 0 and the four unit steps (exact: the map is affine)."""
    base = env.loads(vertex, (0.0, 0.0), 0.0, 0.0)
    steps = [env.loads(vertex, (1.0, 0.0), 0.0, 0.0), env.loads(vertex, (0.0, 1.0), 0.0, 0.0),
             env.loads(vertex, (0.0, 0.0), 1.0, 0.0), env.loads(vertex, (0.0, 0.0), 0.0, 1.0)]
    out = {}
    for arm, (t0, f0) in base.items():
        out[arm] = (np.asarray(t0, float),
                    np.stack([np.asarray(s[arm][0], float) - t0 for s in steps], 1),
                    float(f0), np.array([s[arm][1] - f0 for s in steps], float))
    return out


def _claw_static(contents, arm, f0):
    """the claw's static vertical load [N] the rows use: the lever model's f0 plus the MEASURED lever-model residual (contents.meas.eps_lever_N, CALIB "COM" EPS_LEVER_N; A2 2026-12-14) when the
    contents carry a measured COM box, else f0 (unchanged).  The dynamic increments (acceleration gains) stay the model's."""
    meas = getattr(contents, "meas", None)
    return f0 if meas is None else f0 + meas.lever_eps()


def _vertices(contents):
    """(m, c) pairs of the contents set: masses {m_lo, m_hi} x COM polytope vertices (exact for the affine map, sign of the margin)."""
    return [(float(mm), np.asarray(v, float)) for mm in sorted({contents.m_lo, contents.m_hi}) for v in contents.P]


# ---------------------------------------------------------------------------------------------------------------------------
# Closed-form acceleration-bound inverses of the rows below (Part C step 1; pure functions of the row's own inputs, no change to any row).
# Each returns {"line": a_lin_max [m/s^2], "alpha": alpha_max [rad/s^2] at the given w, "w": w_max [rad/s] at the given alpha}: the largest box
# component for which the row passes with zero margin, for the Accel boxes the row takes (line: |a_b| <= a_lin; turn: alpha in +-A, w^2 in {0, w^2}).
# Convention: +inf = unbounded by this row; -inf = the row refuses even at zero acceleration (static load alone), no admissible a exists.
def _line_bound(L, base, gain):
    """largest a >= 0 with |base| + a gain <= L, elementwise arrays, min over elements; -inf if some |base| > L; +inf if all gains are 0."""
    L, base, gain = np.broadcast_arrays(np.asarray(L, float), np.asarray(base, float), np.asarray(gain, float))
    num = L - np.abs(base)
    if np.any(num < 0.0):
        return -np.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(gain > 0.0, num / gain, np.inf)
    return float(np.min(r))


def _alpha_bound(L, t0, ga, gw, c, d, w2s):
    """largest A >= 0 with |t0 + gw x + s ga A| + c A + d x <= L for s = +-1 and every x in w2s (the row's four turn corners).  max over s = |t0 + gw x| + |ga| A."""
    out = np.inf
    for x in w2s:
        out = min(out, _line_bound(np.asarray(L, float) - d * x, np.asarray(t0, float) + gw * x, np.abs(ga) + c))
    return out


def _w2_bound(L, t0, ga, gw, c, d, A):
    """largest x = w^2 >= 0 with |t0 + s ga A + gw x| + c A + d x <= L for s = +-1 (and the x = 0 corner).  The left side is convex in x, so the set is [0, x*]: each of the two
    linear pieces b + h x + d x <= L' and -(b + h x) + d x <= L' (b = t0 + s ga A, L' = L - c A) bounds x only when its coefficient is positive."""
    Lp = np.asarray(L, float) - c * A
    out = np.inf
    for sg in (-1.0, 1.0):
        b = np.asarray(t0, float) + sg * ga * A
        if np.any(np.abs(b) > Lp):
            return -np.inf
        with np.errstate(divide="ignore", invalid="ignore"):
            r1 = np.where(gw + d > 0.0, (Lp - b) / (gw + d), np.inf)
            r2 = np.where(d - gw > 0.0, (Lp + b) / (d - gw), np.inf)
        out = min(out, float(np.min(r1)), float(np.min(r2)))
    return out


def _spread_affine(fn, vert):
    """(z, c, d) with spread(vert, alpha, w2) = z + c alpha + d w2 for alpha, w2 >= 0 ({arm: (7,)} dicts or a float).  MODEL: every backend's spread is (alpha + w2) * const (z = 0);
    the affine form is checked at (1,0), (0,1), (1,1), (2,0), (0,2) and (0.7,1.9) (to 1e-9 relative) and raises ValueError if the backend is not affine (the inverse would then not be closed-form)."""
    pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, 0.0), (0.0, 2.0), (0.7, 1.9)]     # last: a fixed interior point
    v = [fn(vert, a_, x_) for a_, x_ in pts]
    z, sa, sw = v[0], v[1], v[2]
    if isinstance(z, dict):
        c = {k: np.asarray(sa[k], float) - np.asarray(z[k], float) for k in z}
        d = {k: np.asarray(sw[k], float) - np.asarray(z[k], float) for k in z}
        ok = all(np.allclose(np.asarray(vi[k], float), np.asarray(z[k], float) + c[k] * a_ + d[k] * x_, rtol=1e-9, atol=1e-12) for vi, (a_, x_) in zip(v, pts) for k in z)
        z = {k: np.asarray(z[k], float) for k in z}
    else:
        c, d = float(sa) - float(z), float(sw) - float(z)
        ok = all(abs(float(vi) - (float(z) + c * a_ + d * x_)) <= 1e-9 * max(1.0, abs(float(vi))) for vi, (a_, x_) in zip(v, pts))
        z = float(z)
    if not ok:
        raise ValueError("spread is not affine in (alpha, w2): no closed-form inverse")
    return z, c, d


BACKOFF = 1e-9      # MODEL (numerical back-off): returned bounds are shrunk by this relative amount so the row PASSES at the returned value (the exact edge can sit a few ulps on the refusing side)


BACKOFF_ABS = 1e-9  # MODEL (numerical back-off, absolute, in the bound's unit): when the co-acting components use up almost all the margin the bound is tiny and the
                    # relative back-off is below the rounding of the row (review 12-03 joint U4)


def _bo(x):
    return max(0.0, float(x) * (1.0 - BACKOFF) - BACKOFF_ABS) if (np.isfinite(x) and x > 0.0) else float(x)


def _nan_inputs(*xs):
    """an inverse with a NaN co-acting input returns NaN entries (the caller refuses NaN; min() and comparisons would drop it: review 12-03 joint U3)."""
    return any(x != x for x in map(float, xs))


NAN3 = dict(line=float("nan"), alpha=float("nan"), w=float("nan"))


def _w_from_w2(x):
    return -np.inf if x < 0.0 else (np.inf if np.isinf(x) else float(np.sqrt(x)))


def torque_row(env: BaseLoads, contents, accs: dict, name="base_torque") -> Row:
    """accs: {"line": Accel, "turn": Accel}.  Worst utilisation over contents vertices x segment kinds x the acceleration box."""
    lim = np.asarray(env.tau_lim, float)
    best, wv = -1.0, None
    for vert in _vertices(contents):
        aff = _affine(env, vert)
        for kind, acc in accs.items():
            if kind not in ("line", "turn"):
                raise ValueError(kind)
            # JOINT (USER 2026-12-03 "Joint rows (Rec.)"): all components of the kind's box at once; |a_b| <= a_lin adds a_lin |G_xy| (exact over the disc),
            # alpha in +-alpha and w^2 in {0, w^2} are the exact corners (affine).  A line box with alpha = w = 0 / a turn box with a_lin = 0 = the separate kinds.
            cases = [(al, w2) for al in ((-acc.alpha, acc.alpha) if acc.alpha else (0.0,)) for w2 in ((0.0, acc.w ** 2) if acc.w else (0.0,))]
            for al, w2 in cases:
                spr = env.spread(vert, abs(al), w2)
                for arm, (t0, Gt, f0, Gf) in aff.items():
                    f0 = _claw_static(contents, arm, f0)
                    g = np.hypot(Gt[:, 0], Gt[:, 1])
                    tau = np.abs(t0 + Gt[:, 2] * al + Gt[:, 3] * w2) + acc.a_lin * g
                    fz = abs(f0 + Gf[2] * al + Gf[3] * w2) + acc.a_lin * float(np.hypot(Gf[0], Gf[1]))
                    tau = tau + np.asarray(spr[arm], float)
                    r_t = tau / lim
                    j = int(np.argmax(r_t))
                    u_t, u_f = float(r_t[j]), float(fz / env.F_cap)
                    u = max(u_t, u_f)
                    if u > best or u != u:
                        info = dict(kind=kind, arm=arm, binding="torque" if u_t >= u_f else "claw_Fz", joint=j + 1, u_tau=round(u_t, 4),
                                    u_Fz=round(u_f, 4), contents_m=round(vert[0], 3), contents_com_obj=np.round(vert[1], 4).tolist())
                        if acc.a_lin:
                            gj = Gt[j, :2]
                            sgn = 1.0 if (t0[j] + Gt[j, 2] * al + Gt[j, 3] * w2) >= 0 else -1.0
                            info["a_b"] = (sgn * acc.a_lin * gj / (np.linalg.norm(gj) + 1e-12)).round(3).tolist()
                        if acc.alpha or acc.w:
                            info.update(alpha=al, w2=round(w2, 4))
                        best, wv = u, info
    ok = bool(best <= U_ADMIT)
    meas = [a for a in accs.values() if a.source == "measured"]
    g = "sampled" if meas else "proof"
    n = min(a.n for a in meas if a.n is not None) if meas and any(a.n is not None for a in meas) else None
    srcs = {k: dict(a_lin=a.a_lin, alpha=a.alpha, w=a.w, source=a.source, src=a.src) for k, a in accs.items()}
    return Row(name, ok, margin=float(U_ADMIT - best), unit="utilisation", guarantee=g, worst=wv, n=n,
               assumptions=dict(model=GUARANTEE_TORQUE, accel=srcs, u_admit=f"MODEL {U_ADMIT} (payload.U_ADMIT)"),
               why="" if ok else f"utilisation {best:.3f} > {U_ADMIT} ({wv['kind']}, arm {wv['arm']}, {wv['binding']}, contents {wv['contents_m']} kg)")


def _line_bound_joint(L, z, c, d, t0, ga, gw, gain, A, w2):
    """largest a >= 0 with |t0 + s ga A + gw x| + z + c A + d x + a gain <= L at every turn corner (s = +-1, x in {0, w2}): the line entry of a JOINT box
    (USER 2026-12-03).  A = w2 = 0 gives _line_bound(L - z, t0, gain)."""
    out = np.inf
    for sg in ((-1.0, 1.0) if A else (1.0,)):
        for x in ((0.0, w2) if w2 else (0.0,)):
            out = min(out, _line_bound(np.asarray(L, float) - z - c * A - d * x, np.asarray(t0, float) + sg * np.asarray(ga, float) * A + np.asarray(gw, float) * x, gain))
    return out


def a_torque(env: BaseLoads, contents, w: float = 0.0, alpha: float = 0.0, a_lin: float = 0.0) -> dict:
    """Closed-form inverse of `torque_row` (MODEL): {"line": a_lin_max [m/s^2], "alpha": alpha_max [rad/s^2] for the turn box with w fixed [rad/s], "w": w_max [rad/s] with alpha fixed [rad/s^2]}.
    The row passes iff u = max(max_j tau_j / tau_lim_j, |Fz| / F_cap) <= U_ADMIT for every contents vertex and arm, so with L_j = U_ADMIT tau_lim_j, L_F = U_ADMIT F_cap and the affine
    loads (t0, Gt, f0, Gf) of `_affine`, the spread s = z + c alpha + d w^2 (z, c, d >= 0 per joint, `_spread_affine`):
      line:  |t0_j| + a hypot(Gt_j0, Gt_j1) + z_j <= L_j,  |f0| + a hypot(Gf_0, Gf_1) <= L_F          ->  a = min over (vertex, arm, j) of (L - |t0| - z) / gain
      turn:  max over s = +-1 of |t0_j + s Gt_j2 A + Gt_j3 x| + c_j A + d_j x + z_j <= L_j (x = w^2 in {0, w^2}); the claw term the same with c = d = z = 0, Gf, L_F
             alpha: A = min over x in {0, w^2} of (L - z - d x - |t0 + Gt_j3 x|) / (|Gt_j2| + c_j)
             w:     x* = min of (L' - b) / (Gt_j3 + d_j) [if > 0 den] and (L' + b) / (d_j - Gt_j3) [if > 0 den], b = t0 + s Gt_j2 A, L' = L - z - c A; w = sqrt(x*)
    Monotone: the load is |affine| of the box components, convex and equal to the static value at 0, so the pass set is an interval [0, bound] in each component.  +inf = unbounded, -inf = refused at zero acceleration.
    CONTRACT: the "alpha" and "w" entries are NOT jointly admissible: fix one component and read the other at that value (alpha_max(w=0) with w_max(alpha=0) fails).
    Returned bounds carry the numerical back-off BACKOFF (MODEL, relative 1e-9) so the row passes at the value.  Fixed w / alpha enter by magnitude.
    base_envelope.torque_row / claw_row take the worst over the crate-size vertices (CS.size_vertices): a caller takes the min of these inverses over the same vertex set.
    """
    if _nan_inputs(w, alpha, a_lin):
        return dict(NAN3)
    w, alpha, a_lin = abs(float(w)), abs(float(alpha)), abs(float(a_lin))   # fixed components enter by magnitude (|alpha|, w^2, |a_b| in the row)
    lim = U_ADMIT * np.asarray(env.tau_lim, float)
    Lf = U_ADMIT * float(env.F_cap)
    out = dict(line=np.inf, alpha=np.inf, w2=np.inf)
    for vert in _vertices(contents):
        aff = _affine(env, vert)
        z, c, d = _spread_affine(env.spread, vert)
        for arm, (t0, Gt, f0, Gf) in aff.items():
            f0 = _claw_static(contents, arm, f0)
            za, ca, da = z[arm], c[arm], d[arm]
            gt, gf = np.hypot(Gt[:, 0], Gt[:, 1]), float(np.hypot(Gf[0], Gf[1]))
            out["line"] = min(out["line"], _line_bound_joint(lim, za, ca, da, t0, Gt[:, 2], Gt[:, 3], gt, alpha, w * w),
                              _line_bound_joint(Lf, 0.0, 0.0, 0.0, f0, Gf[2], Gf[3], gf, alpha, w * w))
            out["alpha"] = min(out["alpha"], _alpha_bound(lim - za - a_lin * gt, t0, Gt[:, 2], Gt[:, 3], ca, da, (0.0, w * w)),
                               _alpha_bound(Lf - a_lin * gf, f0, Gf[2], Gf[3], 0.0, 0.0, (0.0, w * w)))
            out["w2"] = min(out["w2"], _w2_bound(lim - za - a_lin * gt, t0, Gt[:, 2], Gt[:, 3], ca, da, alpha), _w2_bound(Lf - a_lin * gf, f0, Gf[2], Gf[3], 0.0, 0.0, alpha))
    return dict(line=_bo(out["line"]), alpha=_bo(out["alpha"]), w=_bo(_w_from_w2(out["w2"])))


GUARANTEE_CLAW = ("proof under MODEL: rigid crate + welds, point masses at the lumped COMs (+ a spread bound), the claws carry the n-moment as an Fz couple, flat level floor (no vertical acceleration), "
                  "the level's acceleration box; base bounce / pitch and the arm tracker's lag / vibration are NOT covered")


def claw_dynamic_row(env: ClawLoads, contents, accs: dict, name="claw_dynamic") -> Row:
    """worst per-claw |Fz| over contents vertices x segment kinds x the acceleration box of `accs` ({"line": Accel, "turn": Accel}) against env.F_cap; margin = F_cap - worst [N]."""
    best, wv = -1.0, None
    for vert in _vertices(contents):
        z0 = env.claw_fz(vert, (0.0, 0.0), 0.0, 0.0)
        st = [env.claw_fz(vert, (1.0, 0.0), 0.0, 0.0), env.claw_fz(vert, (0.0, 1.0), 0.0, 0.0), env.claw_fz(vert, (0.0, 0.0), 1.0, 0.0), env.claw_fz(vert, (0.0, 0.0), 0.0, 1.0)]
        for kind, acc in accs.items():
            if kind not in ("line", "turn"):
                raise ValueError(kind)
            # JOINT (USER 2026-12-03): as torque_row; the spread term enters where the box turns (turn kind, or alpha / w > 0), as before for the separate kinds.
            cases = [(al, w2) for al in ((-acc.alpha, acc.alpha) if acc.alpha else (0.0,)) for w2 in ((0.0, acc.w ** 2) if acc.w else (0.0,))]
            for al, w2 in cases:
                spr = float(env.claw_spread(vert, abs(al), w2)) if (kind == "turn" or acc.alpha or acc.w) else 0.0
                for arm, f0 in z0.items():
                    G_ = np.array([s_[arm] - f0 for s_ in st], float)
                    f0 = _claw_static(contents, arm, f0)
                    fz = abs(f0 + G_[2] * al + G_[3] * w2) + acc.a_lin * float(np.hypot(G_[0], G_[1]))
                    fz += spr
                    if fz > best or fz != fz:
                        info = dict(kind=kind, arm=arm, Fz_N=round(fz, 3), Fz_static_N=round(abs(f0), 3), F_cap_N=round(float(env.F_cap), 3), contents_m=round(vert[0], 3), contents_com_obj=np.round(vert[1], 4).tolist())
                        if kind == "turn" or acc.alpha or acc.w:
                            info.update(alpha=al, w2=round(w2, 4), spread_N=round(spr, 3))
                        if acc.a_lin:
                            info["a_xy_gain_N_per_mps2"] = round(float(np.hypot(G_[0], G_[1])), 4)
                        best, wv = fz, info
    cap = float(env.F_cap)
    ok = bool(best <= cap)
    meas = [a for a in accs.values() if a.source == "measured"]
    g = "sampled" if meas else "proof"
    n = min(a.n for a in meas if a.n is not None) if meas and any(a.n is not None for a in meas) else None
    srcs = {k: dict(a_lin=a.a_lin, alpha=a.alpha, w=a.w, source=a.source, src=a.src) for k, a in accs.items()}
    return Row(name, ok, margin=float(cap - best), unit="N", guarantee=g, worst=wv, n=n,
               assumptions=dict(model=GUARANTEE_CLAW, accel=srcs, f_cap="MODEL (payload 3 kg MEASURED-spec minus gripper) g = the strict_claw cap of carry.py"),
               why="" if ok else f"per-claw |Fz| {best:.1f} N > cap {cap:.1f} N ({wv['kind']}, arm {wv['arm']}, static {wv['Fz_static_N']:.1f} N, contents {wv['contents_m']} kg)")


def a_claw_dynamic(env: ClawLoads, contents, w: float = 0.0, alpha: float = 0.0, a_lin: float = 0.0) -> dict:
    """Closed-form inverse of `claw_dynamic_row` (MODEL): {"line": a_lin_max [m/s^2], "alpha": alpha_max [rad/s^2] with w fixed [rad/s], "w": w_max [rad/s] with alpha fixed}.
    The row passes iff |Fz| + spread <= F_cap for every vertex and arm; Fz is affine in (a_bx, a_by, alpha, w^2) with f0 and gains G (four unit steps), spread = z + c alpha + d w^2 (scalar,
    only added on the turn kind; the line kind has none, as in the row):
      line:  |f0| + a hypot(G_0, G_1) <= F_cap                              ->  a = min over (vertex, arm) of (F_cap - |f0|) / hypot(G_0, G_1)
      turn:  |f0 + s G_2 A + G_3 x| + z + c A + d x <= F_cap (s = +-1, x in {0, w^2}); same alpha / w^2 solves as `a_torque` with L = F_cap, t0 = f0, ga = G_2, gw = G_3 (scalars).
    Convention and monotonicity as `a_torque`.
    CONTRACT: the "alpha" and "w" entries are NOT jointly admissible: fix one component and read the other at that value (alpha_max(w=0) with w_max(alpha=0) fails).
    Returned bounds carry the numerical back-off BACKOFF (MODEL, relative 1e-9) so the row passes at the value.  Fixed w / alpha enter by magnitude.
    base_envelope.torque_row / claw_row take the worst over the crate-size vertices (CS.size_vertices): a caller takes the min of these inverses over the same vertex set.
    """
    if _nan_inputs(w, alpha, a_lin):
        return dict(NAN3)
    w, alpha, a_lin = abs(float(w)), abs(float(alpha)), abs(float(a_lin))   # fixed components enter by magnitude
    L = float(env.F_cap)
    out = dict(line=np.inf, alpha=np.inf, w2=np.inf)
    for vert in _vertices(contents):
        z0 = env.claw_fz(vert, (0.0, 0.0), 0.0, 0.0)
        st = [env.claw_fz(vert, (1.0, 0.0), 0.0, 0.0), env.claw_fz(vert, (0.0, 1.0), 0.0, 0.0), env.claw_fz(vert, (0.0, 0.0), 1.0, 0.0), env.claw_fz(vert, (0.0, 0.0), 0.0, 1.0)]
        z, c, d = _spread_affine(env.claw_spread, vert)
        for arm, f0 in z0.items():
            G_ = np.array([s_[arm] - f0 for s_ in st], float)
            f0 = _claw_static(contents, arm, f0)
            g = float(np.hypot(G_[0], G_[1]))
            if alpha or w:                                   # the row adds the spread where the box turns (claw_dynamic_row)
                out["line"] = min(out["line"], _line_bound_joint(L, z, c, d, f0, G_[2], G_[3], g, alpha, w * w))
            else:
                out["line"] = min(out["line"], _line_bound(L, f0, g))
            out["alpha"] = min(out["alpha"], _alpha_bound(L - z - a_lin * g, f0, G_[2], G_[3], c, d, (0.0, w * w)))
            out["w2"] = min(out["w2"], _w2_bound(L - z - a_lin * g, f0, G_[2], G_[3], c, d, alpha))
    return dict(line=_bo(out["line"]), alpha=_bo(out["alpha"]), w=_bo(_w_from_w2(out["w2"])))


# ---------------------------------------------------------------------------------------------------------------------------
@dataclass
class MugGeom:
    D: float                    # mug diameter [m]
    H: float                    # mug height [m]
    fill_h_max: float           # fullest fill height [m] (spill limit)
    mu: float                   # mug-on-tray friction (ASSUMED, the caller tags it)
    zc_max: float               # highest mug COM above its base over the fill interval [m] (tip limit)
    labels: dict = None


def ratio_limits(mug: MugGeom) -> dict:
    """limits on |f_xy| / f_z."""
    return dict(spill=spill_limit(mug.D, mug.H, mug.fill_h_max) / G, slide=float(mug.mu), tip=mug.D / (2.0 * mug.zc_max))


def planar_accel_max(corners, kind: str, acc: Accel):
    """(max |a_xy| over the acceleration box and the corner positions [m/s^2], binding corner index).  corners: (k, 2) positions from the rotation centre.
    JOINT (USER 2026-12-03): |a_b + alpha z x r - w^2 r| <= a_lin + |r| sqrt(alpha^2 + w^4), attained when a_b points along the turn term (exact)."""
    if kind not in ("line", "turn"):
        raise ValueError(kind)
    corners = np.asarray(corners, float).reshape(-1, 2)
    if any(x != x for x in (acc.a_lin, acc.alpha, acc.w)) or np.isnan(corners).any():
        return float("nan"), 0                                  # NaN refuses (the row's margin is NaN -> ok False; review 12-03 joint U2)
    if not (acc.alpha or acc.w) or len(corners) == 0:
        return float(acc.a_lin), 0                              # no turn term, or no positions: the line term alone
    best, arg = -1.0, 0
    for i, r in enumerate(corners):
        for al in (-acc.alpha, acc.alpha):
            for w2 in (0.0, acc.w ** 2):
                a = acc.a_lin + float(np.linalg.norm(al * np.array([-r[1], r[0]]) - w2 * r))
                if a > best:
                    best, arg = a, i
    return best, arg


def open_content_base_row(mug: MugGeom, corners, accs: dict, name="base_open_content") -> Row:
    lim = ratio_limits(mug)
    worst, wv = np.inf, None
    for kind, acc in accs.items():
        a_h, ci = planar_accel_max(corners, kind, acc)
        ratio = a_h / G                                         # f_z = g: no vertical acceleration (flat floor)
        for term, l in lim.items():
            mg = (l - ratio) * G
            if mg < worst or mg != mg:
                worst, wv = float(mg), dict(kind=kind, term=term, a_xy=round(a_h, 4), ratio=round(ratio, 4), limit=round(l, 4), corner=ci,
                                            limits={k: round(v, 4) for k, v in lim.items()})
    ok = bool(worst >= 0.0)
    meas = [a for a in accs.values() if a.source == "measured"]
    g = "sampled" if meas else "proof"
    n = min(a.n for a in meas if a.n is not None) if meas and any(a.n is not None for a in meas) else None
    srcs = {k: dict(a_lin=a.a_lin, alpha=a.alpha, w=a.w, source=a.source, src=a.src) for k, a in accs.items()}
    return Row(name, ok, margin=float(worst), unit="m/s^2", guarantee=g, worst=wv, n=n,
               assumptions=dict(model=GUARANTEE_OPEN, accel=srcs, corners=np.asarray(corners, float).round(4).tolist(),
                                mug=dict(D=mug.D, H=mug.H, fill_h_max=mug.fill_h_max, mu=mug.mu, zc_max=mug.zc_max), **(mug.labels or {})),
               why="" if ok else f"{wv['term']} limit exceeded ({wv['kind']}): |a_xy|/g {wv['ratio']:.3f} > {wv['limit']:.3f}")


def a_open_content_base(mug: MugGeom, corners, w: float = 0.0, alpha: float = 0.0, a_lin: float = 0.0) -> dict:
    """Closed-form inverse of `open_content_base_row` (MODEL): {"line": a_lin_max [m/s^2], "alpha": alpha_max [rad/s^2] with w fixed [rad/s], "w": w_max [rad/s] with alpha fixed}.
    The row passes iff the worst planar acceleration a_h satisfies a_h / G <= l for every limit l in ratio_limits (spill, slide, tip), i.e. a_h <= A_lim = G min(l).
      line:  a_h = a_lin                                              ->  a_lin = A_lim
      turn:  a = alpha z x r - w^2 r with z x r perpendicular to r, so |a| = |r| sqrt(alpha^2 + w^4); worst corner = the largest |r| = rho:
             alpha = sqrt((A_lim / rho)^2 - w^4),   w = ((A_lim / rho)^2 - alpha^2)^(1/4)     (-inf when the radicand is negative; +inf when rho = 0)
    Monotone: a_h is increasing in alpha and in w^2.  Same -inf / +inf convention as `a_torque`.
    CONTRACT: the "alpha" and "w" entries are NOT jointly admissible: fix one component and read the other at that value (alpha_max(w=0) with w_max(alpha=0) fails).
    Returned bounds carry the numerical back-off BACKOFF (MODEL, relative 1e-9) so the row passes at the value.  Fixed w / alpha enter by magnitude.
    base_envelope.torque_row / claw_row take the worst over the crate-size vertices (CS.size_vertices): a caller takes the min of these inverses over the same vertex set.
    """
    if _nan_inputs(w, alpha, a_lin):
        return dict(NAN3)
    w, alpha, a_lin = abs(float(w)), abs(float(alpha)), abs(float(a_lin))
    A_lim = G * min(ratio_limits(mug).values())
    if A_lim < 0.0:
        return dict(line=-np.inf, alpha=-np.inf, w=-np.inf)                  # the row refuses at zero (a negative limit; squaring would drop the sign)
    rho = float(np.max(np.linalg.norm(np.asarray(corners, float), axis=1)))
    turn = rho * float(np.hypot(alpha, w * w)) if (alpha or w) else 0.0      # JOINT (USER 2026-12-03): a_h = a_lin + rho sqrt(alpha^2 + w^4)
    line = A_lim - turn
    if rho == 0.0:
        return dict(line=_bo(line), alpha=np.inf if a_lin <= A_lim else -np.inf, w=np.inf if a_lin <= A_lim else -np.inf)
    A_t = A_lim - a_lin
    if A_t < 0.0:
        return dict(line=_bo(line) if line >= 0.0 else -np.inf, alpha=-np.inf, w=-np.inf)
    q = (A_t / rho) ** 2
    al2, w4 = q - w ** 4, q - alpha ** 2
    return dict(line=_bo(line) if line >= 0.0 else -np.inf, alpha=_bo(np.sqrt(al2)) if al2 >= 0.0 else -np.inf, w=_bo(w4 ** 0.25) if w4 >= 0.0 else -np.inf)
