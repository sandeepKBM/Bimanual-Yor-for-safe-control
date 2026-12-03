"""checks/base_tip.py -- base tip-over row (table-behind design 3e).  SIMULATION ONLY; pure math, no sim imports.

The zero-moment point (ZMP: where the resultant floor force acts) must stay inside the wheel contact polygon.  Point-mass model in the base
frame B (origin = rotation centre on the floor, x forward, z up); the arms hold, so every mass moves with the base:
    a_i = a_b + alpha z x r_i - w^2 r_i                       (r_i = horizontal position of mass i; flat floor, no vertical acceleration)
    ZMP = c_xy - (1 / (M g)) sum_i m_i z_i a_i,xy              (M = total mass, c = total COM)
        = c_xy - (S_z a_b + alpha z x S_zr - w^2 S_zr) / (M g),  S_z = sum m_i z_i,  S_zr = sum m_i z_i r_i
A shift (internal, 11-17: executor's sideways correction after a base stop) is NOT covered here: the line polygon assumes steer 0 and a shift runs with the steers at 90 deg, so tip_row returns MISSING for
a route with a shift (its lateral acceleration is a line's |a_b| <= a, but the polygon is not modelled).  The planned route (proposer: line | turn) never contains one; the base_stop continuation is checked by the swept-clearance rows only.
Segment kinds (route R1), each on its own contact polygon, each with a JOINT box (USER 2026-12-03): |a_b| <= a_lin (any direction: worst per
edge in closed form), alpha in [-alpha, alpha], w^2 in [0, w^2] (4 corners, affine), all at once.  The planned line has alpha = w = 0 and the turn
a_b = 0; the measured boxes of the card carry what the base does in each kind.
Contents: the ObjectSpec contents set (masses {m_lo, m_hi} x COM polytope vertices, object frame).  M * margin is affine in m and multilinear
in the COM coordinates over a prism, so the SIGN of the margin is exact at those vertices (the reported margin value is the minimum over them).
Guarantee: the ZMP test is exact under MODEL (rigid bodies as point masses at their COMs (the bodies' own rotational inertia is left out), flat level floor,
all wheels on the floor at the start, arms rigid at the hold pose, the acceleration box of the command).  Which acceleration box: the row records
its source ("command" = the command box caps; "measured" = the achieved peaks of the base card, MEASURED with the card's n and filter).
Row guarantee (AGENTS.md rules 6-7): "measured" -> "sampled" (the acceleration box is a max over n runs, not a bound; n in Row.n);
"command" -> "proof" only of the model with the commanded box, whose premise the base card CONTRADICTS (achieved > command at every command):
never admit on it; it is reported for comparison.
Margin unit: m (signed distance of the ZMP to the polygon edge, > 0 inside).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from world_model.v2.checks.row import Row, missing

G = 9.81
GUARANTEE = ("proof under MODEL: point masses at the body COMs (body rotational inertia left out), flat level floor, all wheels down at the "
             "start, arms rigid at the hold pose, the command's acceleration box; transients beyond the box are NOT covered")


@dataclass
class Polygon:
    """axis-aligned contact rectangle in B [m] (MODEL: the inner wheel contact points over the steer angles of the segment kind)."""
    x_lo: float
    x_hi: float
    y_lo: float
    y_hi: float

    def edges(self):
        """(outward normal, offset d): inside iff n . p <= d."""
        return ((np.array([1.0, 0.0]), self.x_hi), (np.array([-1.0, 0.0]), -self.x_lo),
                (np.array([0.0, 1.0]), self.y_hi), (np.array([0.0, -1.0]), -self.y_lo))


@dataclass
class Accel:
    """acceleration box of one segment kind; all three components act at once (joint rows, USER 2026-12-03)."""
    a_lin: float = 0.0          # m/s^2, bound on |a_b|
    alpha: float = 0.0          # rad/s^2, bound on |alpha|
    w: float = 0.0              # rad/s, bound on |w|
    source: str = "command"     # "command" | "measured"
    src: str = ""
    n: int | None = None        # measured: number of runs behind the max

    def __post_init__(self):
        for k in ("a_lin", "alpha", "w"):
            if float(getattr(self, k)) < 0.0:
                raise ValueError(f"Accel.{k} < 0: {getattr(self, k)} (a box component is a magnitude; review 12-03)")


@dataclass
class MassModel:
    """known masses in B: (m, xyz) rows (robot bodies + the empty object), and the object frame pose in B (contents are added per vertex)."""
    m: np.ndarray
    p: np.ndarray               # (k, 3)
    obj_R: np.ndarray           # (3, 3) object frame -> B
    obj_p: np.ndarray           # (3,)
    labels: dict = field(default_factory=dict)


def _sums(m, p):
    M = float(m.sum())
    c = (m[:, None] * p).sum(0) / M
    Sz = float((m * p[:, 2]).sum())
    Szr = (m[:, None] * p[:, 2:3] * p[:, :2]).sum(0)
    return M, c, Sz, Szr


def zmp_margin(m, p, poly: Polygon, kind: str, acc: Accel):
    """(margin [m], worst case dict) of the ZMP over the acceleration box `acc` on the polygon of `kind`.  JOINT (USER 2026-12-03 "Joint rows (Rec.)"):
    every component of the box acts at once, |a_b| <= a_lin (worst direction per edge: -a_lin n), alpha in +-alpha, w^2 in {0, w^2} (the margin is affine
    in alpha and w^2, so the four corners are exact).  A line box with alpha = w = 0, or a turn box with a_lin = 0, gives the separate kinds' margin."""
    if kind not in ("line", "turn"):
        raise ValueError(kind)
    M, c, Sz, Szr = _sums(m, p)
    zx = np.array([-Szr[1], Szr[0]])                               # z x S_zr
    best, arg = np.inf, None
    for n, d in poly.edges():
        base = d - float(n @ c[:2]) - abs(Sz) * acc.a_lin / (M * G)   # worst a_b = -sign(Sz) a_lin n (closed form over the disc)
        for al in ((-acc.alpha, acc.alpha) if acc.alpha else (0.0,)):
            for w2 in ((0.0, acc.w ** 2) if acc.w else (0.0,)):
                shift = -(al * zx - w2 * Szr) / (M * G)            # ZMP - c from the turn terms
                mg = base - float(n @ shift)
                if mg < best or mg != mg:
                    info = dict(alpha=al, w2=round(w2, 4))
                    if acc.a_lin:
                        info["a_b"] = (-np.sign(Sz) * acc.a_lin * n).round(3).tolist()
                    best, arg = float(mg), dict(info, edge=n.astype(int).tolist(), com_xy=c[:2].round(4).tolist(), com_z=round(float(c[2]), 4), M=round(M, 3))
    return best, arg


def tip_row(model: MassModel, contents, polys: dict, accs: dict, name="base_tip") -> Row:
    """polys / accs: {kind: Polygon / Accel} for the segment kinds of the route.  contents: objects.Contents (m_lo, m_hi, P in the object frame)."""
    if "shift" in polys or "shift" in accs:          # USER 11-17: the internal holonomic shift (steers at 90 deg) has no contact polygon model here -> MISSING, never a pass
        return missing(name, "the route contains a shift piece: its wheel contact polygon (steers at 90 deg) is not modelled (the tip row covers line / turn of the PLANNED route only)")
    worst, wv = np.inf, None
    for mm in sorted({contents.m_lo, contents.m_hi}):
        for v in contents.P:
            pc = model.obj_R @ np.asarray(v, float) + model.obj_p
            m = np.append(model.m, mm)
            p = np.vstack([model.p, pc])
            for kind, poly in polys.items():
                mg, info = zmp_margin(m, p, poly, kind, accs[kind])
                if mg < worst or mg != mg:
                    worst, wv = mg, dict(info, kind=kind, contents_m=round(float(mm), 3), contents_com_obj=np.round(v, 4).tolist())
    ok = bool(worst >= 0.0)
    srcs = {k: dict(a_lin=a.a_lin, alpha=a.alpha, w=a.w, source=a.source, src=a.src) for k, a in accs.items()}
    meas = [a for a in accs.values() if a.source == "measured"]
    g = "sampled" if meas else "proof"
    n = min(a.n for a in meas if a.n is not None) if meas and any(a.n is not None for a in meas) else None
    return Row(name, ok, margin=float(worst), unit="m", guarantee=g, worst=wv, n=n,
               assumptions=dict(model=GUARANTEE, accel=srcs, polygons={k: vars(p) for k, p in polys.items()}, **model.labels),
               why="" if ok else f"ZMP leaves the wheel polygon by {-worst * 1e3:.1f} mm ({wv['kind']}, contents {wv['contents_m']} kg)")


def a_tip(model: MassModel, contents_m: float, contents_obj_xyz, poly: Polygon) -> float:
    """largest |a_b| (line, worst direction) with the ZMP inside: (min edge distance of the COM) * M g / S_z.  For reports."""
    pc = model.obj_R @ np.asarray(contents_obj_xyz, float) + model.obj_p
    M, c, Sz, _ = _sums(np.append(model.m, contents_m), np.vstack([model.p, pc]))
    base = min(d - float(n @ c[:2]) for n, d in poly.edges())
    return float(base * M * G / Sz)


def a_tip_box(model: MassModel, contents, polys: dict, w: float = 0.0, alpha: float = 0.0, a_lin: float = 0.0) -> dict:
    """Closed-form inverse of `tip_row` (MODEL), same vertex set (contents.m_lo / m_hi x contents.P) and edges:
    {"line": a_lin_max [m/s^2], "alpha": alpha_max [rad/s^2] with w fixed [rad/s], "w": w_max [rad/s] with alpha fixed [rad/s^2]}.
    Per vertex and edge (n, d), base = d - n . c:
      line:  base - Sz a / (M g) >= 0                                       ->  a = base M g / Sz
      turn:  base + (s A n.(z x Szr) - x n.Szr) / (M g) >= 0 for s = +-1, x in {0, w^2}; worst s gives |n.(z x Szr)|, worst x gives max(0, n.Szr) x:
             alpha: A = (base M g - w^2 max(0, n.Szr)) / |n.(z x Szr)|       w: x = (base M g - A |n.(z x Szr)|) / n.Szr when n.Szr > 0 (else +inf)
    The margin is affine in (A, x) at each vertex, so the pass set is an interval [0, bound] in each component.  -inf: the row refuses at zero (base < 0);
    +inf: unbounded.  Bounds are shrunk by base_motion.BACKOFF (relative) so the row passes at the returned value.  The "alpha" and "w" entries are
    NOT jointly admissible: fix one component, read the other at that value.  Each entry is read with the given co-acting components (joint rows): line
    on the "line" polygons at (w, alpha), alpha / w on the "turn" polygons with |a_b| = a_lin.  NaN input -> NaN entries.  A `shift` kind is not modelled: ValueError (tip_row gives MISSING)."""
    from world_model.v2.checks.base_motion import BACKOFF, BACKOFF_ABS, NAN3, _nan_inputs
    if _nan_inputs(w, alpha, a_lin):
        return dict(NAN3)
    if "shift" in polys:
        raise ValueError("a_tip_box: a shift piece has no wheel contact polygon model (tip_row gives MISSING)")
    w2, A0, a0 = float(w) ** 2, abs(float(alpha)), abs(float(a_lin))       # JOINT (USER 2026-12-03): the other components act at the same time
    out = dict(line=np.inf, alpha=np.inf, w2=np.inf)
    for mm in sorted({contents.m_lo, contents.m_hi}):
        for v in contents.P:
            pc = model.obj_R @ np.asarray(v, float) + model.obj_p
            M, c, Sz, Szr = _sums(np.append(model.m, mm), np.vstack([model.p, pc]))
            zx = np.array([-Szr[1], Szr[0]])
            for kind, poly in polys.items():
                for n, d in poly.edges():
                    L = (d - float(n @ c[:2])) * M * G
                    if L < 0.0:
                        return dict(line=-np.inf, alpha=-np.inf, w=-np.inf)
                    ga, gw = abs(float(n @ zx)), float(n @ Szr)
                    if kind == "line":                     # line entry on the line polygon with alpha, w present: (L - A ga - w^2 max(0, gw)) / |Sz|
                        num = L - A0 * ga - w2 * max(0.0, gw)
                        out["line"] = min(out["line"], -np.inf if num < 0.0 else (num / abs(Sz) if Sz != 0.0 else np.inf))
                    elif kind == "turn":                   # turn entries on the turn polygon with |a_b| = a_lin present (worst direction: |Sz| a_lin)
                        Lt = L - abs(Sz) * a0
                        num = Lt - w2 * max(0.0, gw)
                        out["alpha"] = min(out["alpha"], -np.inf if num < 0.0 else (num / ga if ga > 0.0 else np.inf))
                        num2 = Lt - A0 * ga
                        out["w2"] = min(out["w2"], -np.inf if num2 < 0.0 else (num2 / gw if gw > 0.0 else np.inf))
                    else:
                        raise ValueError(kind)

    def shrink(x):
        return x if not np.isfinite(x) else max(0.0, x * (1.0 - BACKOFF) - BACKOFF_ABS)

    return dict(line=shrink(out["line"]), alpha=shrink(out["alpha"]),
                w=-np.inf if out["w2"] == -np.inf else (np.inf if out["w2"] == np.inf else float(np.sqrt(shrink(out["w2"])))))


def pick_command(model: MassModel, contents, polys: dict, accs_by_cmd: dict):
    """(highest command whose tip row passes, {cmd: Row}); commands in increasing order of accs_by_cmd.  None = no command passes -> refuse.
    A command whose accs is None has no measured box: its row is MISSING (never ok, never a substitute).
    Each command is checked against its own box, so the pick is sound also when the card's peaks are not monotone in the command (they need not be)."""
    rows, best = {}, None
    for x, accs in accs_by_cmd.items():
        rows[x] = missing("base_tip", f"no acceleration box at command {x:g}") if accs is None else tip_row(model, contents, polys, accs)
        if rows[x].ok:
            best = x
    return best, rows
