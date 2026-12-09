"""checks/support.py -- the total COM must stay over the contact shape on the destination support (static, proof under MODEL).  SIMULATION ONLY.

The object's contact shape comes from TaskDef.shape: Rect(lx, ly) (box, tray) or Disc(r) (pot, pan: bottom disc, MODEL r = pan_radius + pan_wall_t).
For every vertex pi = (m, m c) of the contents set the total COM is  c_tot = dest + R(obj_yaw) (M_empty com_empty + m c)_xy / (M_empty + m),  M = M_empty + m;
com_empty and c are in the object frame, so the offset turns with the object (R(obj_yaw); no geo = yaw 0; a geo dict must carry obj_yaw).
Rect:  c_tot inside (rect around dest) intersected with the support top.
Disc:  also || c_tot - dest || <= r (the test is convex in pi, so its worst case over the contents polytope is at a vertex: exact).
Guarantee: proof under MODEL (rigid object on a flat support, at rest iff the total COM is over the contact shape).  The placement error is NOT covered.
Margin = the smallest signed distance [m] from c_tot to the boundary (> 0 inside).

MEASURED GEOMETRY SET (M2, 11-20).  geo["bounds"] (only a set backend gives it; the truth backend never does, and then every number below is the point number, bit for bit):
    sup_centre_hw (hx, hy)  half-widths of the support centre (world axes)        sup_yaw_hw   half-width of the support yaw [rad]
    sup_half_lo   (hx, hy)  LOWER half extents of the support top                 obj_pos_hw   (hx, hy) half-widths of the object's position at the landing (world axes)
    obj_yaw_hw              half-width of the object yaw [rad]                    footprint_lo (lx, ly) LOWER footprint of the object (the contact patch is smallest there)
The margin is then the minimum over EVERY member of the box: the 4 faces of the support rectangle (centre +- hw, lower size, yaw +- hw) and the 4 faces of the object rectangle
(lower size, yaw +- hw).  For a face with unit normal n(theta) the worst case over |e| <= hw and theta in the yaw interval is  max_theta ( |n(theta).d| + |n_x| ex + |n_y| ey )  -- a
piecewise sinusoid in theta whose pieces are separated at multiples of pi/2, so its maximum over the interval is at an end, at a multiple of pi/2, or at the peak of one of the
8 sign pieces (angle of the vector (+-dx +- ex, +-dy +- ey)): all of them are evaluated (rect_margin).  So the yaw "remainder" beyond the two interval-end corners is computed
exactly for the support's yaw.  The object's yaw turns the COM offset: R(yaw) off over yaw0 +- obj_yaw_hw lies within 2|off| sin(obj_yaw_hw / 2) of R(yaw0) off (the chord of the
arc), added to the support-face centre error per axis (an enclosure: conservative).  Against the object's own faces the offset is yaw-free (both turn together).
Guarantee: proof under MODEL over every member of the box (the box itself is `sampled`: max over n of the noise study).
"""
from __future__ import annotations

import math

import numpy as np

from world_model.v2.checks.row import Row
from world_model.v2.core.task_types import Disc, Rect, TaskDef

GUARANTEE = ("proof under MODEL (rigid object on a flat support: at rest iff the total COM is over the contact shape; "
             "placement at the nominal destination, placement error NOT covered)")


def support_row(t: TaskDef, dest_xy, sup_x, sup_y, empty_mass, empty_com, contents, geo=None) -> Row:
    """dest_xy: the object reference point at the goal (world xy); sup_x / sup_y: (lo, hi) extents of the support top;
    contents: objects.Contents (pi_vertices).
    geo (optional dict, from the geometry backend): sup_yaw + sup_centre + sup_half (the support top as an ORIENTED rectangle), obj_yaw (the object's yaw in the world at the goal),
    footprint (lx, ly) of the object (the drawn crate).  Then the contact shape is the object rectangle rotated by obj_yaw intersected with the oriented support rectangle, and the margin is
    the smallest signed distance to the 8 half-planes (identical to the axis-aligned numbers when both yaws are 0 and the footprint is TaskDef.shape)."""
    dest = np.asarray(dest_xy, float)[:2]
    bnd = geo.get("bounds") if geo else None
    if bnd is not None and isinstance(t.shape, (Rect, Disc)):
        miss = [k for k in _BKEYS if k not in bnd]
        if miss:
            return _missing_row(miss)
        if _nonzero(bnd):                           # all widths 0 = the point world: the legacy arithmetic below (bit-identical to the truth backend)
            return _support_row_set(t, dest, sup_x, sup_y, empty_mass, empty_com, contents, geo, bnd)
    if isinstance(t.shape, Disc):
        hx = hy = t.shape.r                    # bounding square of the disc; the disc test below is the binding one
        disc = t.shape.r
    elif isinstance(t.shape, Rect):
        hx, hy, disc = t.shape.lx / 2, t.shape.ly / 2, None
        if geo and geo.get("footprint"):
            hx, hy = float(geo["footprint"][0]) / 2, float(geo["footprint"][1]) / 2
    else:
        raise ValueError(f"task {t.name} has no support shape")
    obj_yaw = _need_yaw(geo, "obj_yaw") if geo else 0.0                  # no geo = the axis-aligned world (yaw 0); a geo dict must carry the yaw
    if geo and (geo.get("sup_centre") is not None or geo.get("sup_half") is not None):
        _need_yaw(geo, "sup_yaw")                                         # an oriented support rectangle without its yaw is not a rectangle
    oriented = bool(geo and geo.get("sup_yaw") is not None and (abs(float(geo["sup_yaw"])) > 0.0 or abs(obj_yaw) > 0.0))
    if oriented:
        planes = _planes(dest, hx, hy, obj_yaw, geo.get("sup_centre"), geo.get("sup_half"), float(geo["sup_yaw"]), sup_x, sup_y)
        x0 = x1 = y0 = y1 = 0.0
    else:
        x0, x1 = max(dest[0] - hx, sup_x[0]), min(dest[0] + hx, sup_x[1])
        y0, y1 = max(dest[1] - hy, sup_y[0]), min(dest[1] + hy, sup_y[1])
    com_e = np.asarray(empty_com, float)
    R_obj = _rot(obj_yaw)
    worst, worst_v = np.inf, None
    for pi in contents.pi_vertices():
        M = empty_mass + pi[0]
        if not M > 0.0:
            raise ValueError(f"support_row: total mass {M} (empty {empty_mass} + contents {pi[0]}); the COM is undefined")
        c = dest + R_obj @ ((empty_mass * com_e[:2] + pi[1:3]) / M)          # the COM offset is in the object frame: it turns with the object (USER 2026-12-02)
        marg = min(_dist(planes, c)) if oriented else min(c[0] - x0, x1 - c[0], c[1] - y0, y1 - c[1])
        if disc is not None:
            marg = min(marg, disc - float(np.linalg.norm(c - dest)))
        if marg < worst or marg != marg:
            worst, worst_v = float(marg), dict(m=round(float(pi[0]), 3), c=(pi[1:4] / max(pi[0], 1e-9)).round(4).tolist())
    if oriented:                                # region = the AABB of the contact polygon's bounding half-planes is not defined: report the object rectangle's and the support's AABB intersection
        x0, x1 = max(dest[0] - hx, sup_x[0]), min(dest[0] + hx, sup_x[1])
        y0, y1 = max(dest[1] - hy, sup_y[0]), min(dest[1] + hy, sup_y[1])
    reg = dict(region=[[float(x0), float(x1)], [float(y0), float(y1)]], shape=dict(kind=type(t.shape).__name__, **vars(t.shape)))
    return Row("support_dest", bool(worst >= 0.0), margin=worst, unit="m", guarantee="proof", worst=dict(worst_v or {}, **reg),
               assumptions=dict(model=GUARANTEE, dest_xy=[float(dest[0]), float(dest[1])]),
               why="" if worst >= 0.0 else f"total COM leaves the contact shape by {-worst:.4f} m (contents m={worst_v['m']} kg)")


def _need_yaw(geo, key):
    """geo[key] as a float; a geo dict without it raises (a missing yaw is not 0: the COM offset and the contact rectangle would silently stay unrotated)."""
    v = geo.get(key)
    if v is None:
        raise ValueError(f"support_row: geo has no {key!r} (have {sorted(geo)}); a yaw is never defaulted to 0")
    return float(v)


def _planes(dest, hx, hy, obj_yaw, sup_centre, sup_half, sup_yaw, sup_x, sup_y):
    """half-planes (point, unit inward normal) of the object rectangle (centre dest, yawed obj_yaw) and of the oriented support rectangle (axis-aligned from sup_x / sup_y when no centre / half given)."""
    out = []

    def rect(c, h, yaw):
        cs, sn = np.cos(yaw), np.sin(yaw)
        for ax, hh in ((np.array([cs, sn]), h[0]), (np.array([-sn, cs]), h[1])):
            out.append((np.asarray(c, float) + ax * hh, -ax))
            out.append((np.asarray(c, float) - ax * hh, ax))
    rect(dest, (hx, hy), obj_yaw)
    if sup_centre is not None and sup_half is not None:
        rect(sup_centre, sup_half, sup_yaw)
    else:
        rect(((sup_x[0] + sup_x[1]) / 2, (sup_y[0] + sup_y[1]) / 2), ((sup_x[1] - sup_x[0]) / 2, (sup_y[1] - sup_y[0]) / 2), 0.0)
    return out


def _dist(planes, c):
    return [float(np.dot(c - p, n)) for p, n in planes]


# ------------------------------------------------------------------------------------------------------------------------ interval (measured set) path
_BKEYS = ("sup_centre_hw", "sup_yaw_hw", "sup_half_lo", "obj_pos_hw", "obj_yaw_hw", "footprint_lo")


def _nonzero(b):
    """does the bounds dict carry any width?  (all half-widths 0 = the point world.)"""
    return (any(abs(float(v)) > 0.0 for k in ("sup_centre_hw", "obj_pos_hw") for v in b[k]) or float(b["sup_yaw_hw"]) > 0.0 or float(b["obj_yaw_hw"]) > 0.0)


def _cands(lo, hi, peaks):
    """angles in [lo, hi] where a piecewise-sinusoid can peak: the ends, multiples of pi/2 (the kinks), and a + k pi for each peak angle a."""
    out = [lo, hi]
    k0, k1 = math.ceil(lo / (math.pi / 2) - 1e-12), math.floor(hi / (math.pi / 2) + 1e-12)
    out += [k * math.pi / 2 for k in range(k0, k1 + 1)]
    for a in peaks:
        k0, k1 = math.ceil((lo - a) / math.pi - 1e-12), math.floor((hi - a) / math.pi + 1e-12)
        out += [a + k * math.pi for k in range(k0, k1 + 1)]
    return [x for x in out if lo - 1e-12 <= x <= hi + 1e-12]


def face_worst(d, e, yaw_lo, yaw_hi, axis):
    """max over theta in [yaw_lo, yaw_hi] and |e_x| <= ex, |e_y| <= ey of |n_axis(theta) . (d - e)|, n_0 = (cos, sin), n_1 = (-sin, cos).  EXACT (see the module doc).  d = (dx, dy)."""
    dx, dy = float(d[0]), float(d[1])
    ex, ey = float(e[0]), float(e[1])
    sh = 0.0 if axis == 0 else math.pi / 2          # n_1(theta) = n_0(theta + pi/2)
    lo, hi = yaw_lo + sh, yaw_hi + sh
    peaks = []
    for sg in (1.0, -1.0):
        for s1 in (1.0, -1.0):
            for s2 in (1.0, -1.0):
                vx, vy = sg * dx + s1 * ex, sg * dy + s2 * ey
                if abs(vx) + abs(vy) > 0.0:
                    peaks.append(math.atan2(vy, vx))

    def g(th):
        c, s = math.cos(th), math.sin(th)
        return abs(c * dx + s * dy) + abs(c) * ex + abs(s) * ey
    return max(g(th) for th in _cands(lo, hi, peaks))


def rect_margin(d, e, half, yaw, yaw_hw):
    """worst (smallest) signed distance over every member of the box from the point at offset `d` (world axes, from the rectangle's POINT centre) to the faces of a rectangle with
    half extents `half` (use the LOWER sizes), yaw in [yaw - yaw_hw, yaw + yaw_hw], centre error half-widths `e` (add the point's own error to it).  > 0 = inside for every member."""
    return min(float(half[ax]) - face_worst(d, e, yaw - yaw_hw, yaw + yaw_hw, ax) for ax in (0, 1))


def rect_margin_corners(d, e, half, yaw, yaw_hw):
    """the two interval-end corners only (what rect_margin improves on): for the gate that reports the interior remainder."""
    best = np.inf
    for yw in (yaw - yaw_hw, yaw + yaw_hw):
        best = min(best, rect_margin(d, e, half, yw, 0.0))
    return float(best)


def _support_row_set(t, dest, sup_x, sup_y, empty_mass, empty_com, contents, geo, b):
    """support_row over every member of the measured geometry box (module doc).  Rect: the object's lower footprint; Disc (pot): the bottom disc of radius shape.r (a fixed model, the COM offset must stay
    inside it: yaw-free in the object frame), the support faces are the same."""
    disc = t.shape.r if isinstance(t.shape, Disc) else None
    fx, fy = (2 * disc, 2 * disc) if disc is not None else (float(v) for v in b["footprint_lo"])
    hx, hy = fx / 2, fy / 2
    hs = np.asarray(b["sup_half_lo"], float)
    sup_c = np.asarray(geo.get("sup_centre") if geo.get("sup_centre") is not None else ((sup_x[0] + sup_x[1]) / 2, (sup_y[0] + sup_y[1]) / 2), float)
    sup_yaw, obj_yaw = _need_yaw(geo, "sup_yaw"), _need_yaw(geo, "obj_yaw")
    e_sup = np.asarray(b["obj_pos_hw"], float) + np.asarray(b["sup_centre_hw"], float)        # the landing point and the support centre both move: one box of the summed half-widths
    com_e = np.asarray(empty_com, float)
    yhw = float(b["obj_yaw_hw"])
    worst, worst_v = np.inf, None
    for pi in contents.pi_vertices():
        M = empty_mass + pi[0]
        if not M > 0.0:
            raise ValueError(f"support_row: total mass {M} (empty {empty_mass} + contents {pi[0]}); the COM is undefined")
        off = (empty_mass * com_e[:2] + pi[1:3]) / M                                        # c_tot - dest in the OBJECT frame
        arc = 2.0 * float(np.linalg.norm(off)) * math.sin(min(yhw, math.pi) / 2.0)                        # MODEL: R(yaw) off over yaw0 +- yhw stays within this of R(yaw0) off, per axis
        m_sup = rect_margin(dest + _rot(obj_yaw) @ off - sup_c, e_sup + arc, hs, sup_yaw, float(b["sup_yaw_hw"]))
        m_obj = rect_margin(off, (0.0, 0.0), (hx, hy), 0.0, 0.0) if disc is None else disc - float(np.linalg.norm(off))      # COM and footprint turn together: yaw-free in the object frame
        marg = min(m_sup, m_obj)
        if marg < worst or marg != marg:
            worst, worst_v = float(marg), dict(m=round(float(pi[0]), 3), c=(pi[1:4] / max(pi[0], 1e-9)).round(4).tolist(), face="support" if m_sup <= m_obj else "object")
    x0, x1 = max(dest[0] - hx, sup_x[0]), min(dest[0] + hx, sup_x[1])
    y0, y1 = max(dest[1] - hy, sup_y[0]), min(dest[1] + hy, sup_y[1])
    reg = dict(region=[[float(x0), float(x1)], [float(y0), float(y1)]], shape=dict(kind=type(t.shape).__name__, **vars(t.shape)))
    asm = dict(model=GUARANTEE + "; margin = the minimum over EVERY member of the measured geometry box (support centre / yaw / lower size, object position / yaw / lower footprint)",
               dest_xy=[float(dest[0]), float(dest[1])], bounds={k: (list(map(float, b[k])) if not isinstance(b[k], (int, float)) else float(b[k])) for k in _BKEYS},
               bounds_tag="MEASURED half-widths (max over n of the noise study, no safety factor) from the geometry set; the box is `sampled`, this row is a proof under MODEL over it",
               yaw_remainder="support yaw: 0, the interior extremum is evaluated exactly (face_worst); object yaw: the COM offset arc is enclosed by its chord 2|off| sin(obj_yaw_hw/2) per axis (conservative)")
    return Row("support_dest", bool(worst >= 0.0), margin=worst, unit="m", guarantee="proof", worst=dict(worst_v or {}, **reg), assumptions=asm,
               why="" if worst >= 0.0 else f"total COM leaves the contact shape by {-worst:.4f} m for some member of the geometry set (contents m={worst_v['m']} kg, {worst_v['face']} face)")


def _rot(yaw):
    c, s_ = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s_], [s_, c]])


def _missing_row(miss):
    from world_model.v2.checks.row import missing
    return missing("support_dest", f"geometry bounds incomplete: {miss} (fail closed)")
