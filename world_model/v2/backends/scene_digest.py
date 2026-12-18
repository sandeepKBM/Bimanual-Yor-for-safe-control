"""backends/scene_digest.py -- the MEASURED scene as numbers a model can read: supports, the object box, slots, the base's free space, the cards' ranges (S2, 12-15).  SIMULATION ONLY, no network.

    scene_digest(task, gw) -> dict(task, set_key, legend, supports, object, slots, base, cards, lines)
    digest_lines(dig)      -> the `lines` (plain text, one fact per line, every number with its tag)

Source: the planning point (interval midpoints) and the intervals of the GeomWorld `gw` (the measured set), never the sim truth world.  Every number is {"value": ..., "unit": ..., "tag": ...}:
    MEASURED   an interval of the set: the readings' intersection (tag text names the reading sources and the smallest n behind them)
    MODEL      derived from the set's boxes, the scene builder or the robot model (the tag names the formula / function)
    ASSUMED    a number we chose (clearance rule, search regions, ranges); the tag says where it is set
A scene part that has no entity in the set (e.g. the boards above a shelf slot until the shelf is measured) is MODEL, not MEASURED: it comes from the scene builder.
"""
from __future__ import annotations

import math

import numpy as np
import mujoco

from world_model.v2.backends import config_pose as CP
from world_model.v2.robots.nero_arm import clearance as CL

LEGEND = "MEASURED = interval of the measured set; MODEL = derived (formula named); ASSUMED = a chosen number (source named); positions are world frame metres, yaw radians"
FREE_MAX_M = 3.0         # ASSUMED: free space is reported up to this distance; "free": null / ">3 m" beyond it
SLOT_PAD_M = 0.05        # ASSUMED: a static box counts as lateral/ceiling neighbour of the object when it overlaps its footprint / height band grown by this


def _num(value, unit, tag):
    return dict(value=value, unit=unit, tag=tag)


def _rd(v, n=4):
    if isinstance(v, np.ndarray):
        v = v.tolist()
    return [round(float(x), n) for x in v] if isinstance(v, (list, tuple)) else round(float(v), n)


def _tag_entity(gw, name):
    """tag text of an entity's fields: the sources of its readings and the smallest n behind them."""
    e = gw.gs.entities[name]
    srcs, ns = set(), []
    for f in e.fields.values():
        for r in f.readings:
            srcs.add(str(r.source))
            if r.n is not None:
                ns.append(int(r.n))
    return f"{'+'.join(sorted(srcs)) or 'no reading'} interval of the set" + (f", n >= {min(ns)} per field" if ns else "")


def _entity_block(gw, name):
    from world_model.v2.backends import geom_world as GW
    b = GW.field_bounds(gw, name)
    tag = _tag_entity(gw, name)
    blk = dict(name=name, kind=gw.gs.entities[name].kind, roles=sorted(gw.gs.entities[name].roles),
               centre_xy=_num([_rd(b["cx"]), _rd(b["cy"])], "m [lo, hi] each", tag),
               size=_num([_rd(b["sx"]), _rd(b["sy"]), _rd(b["sz"])], "m [lo, hi] each (x, y, z)", tag),
               yaw=_num(_rd(b["yaw"]), "rad [lo, hi]", tag))
    try:
        blk["top_z"] = _num(_rd(GW.top_range(gw, name)), "m [lo, hi]", "MODEL centre z + size z / 2 cut by the measured top (geom_world.top_range); " + tag)
    except Exception:                                                  # a missing reading: the block simply has no top
        pass
    return blk


def _static_boxes(m, d):
    """[(name, lo (3,), hi (3,))]: every collidable static box of the scene model (floor excluded), the AABB of its world extent."""
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or m.geom(g).name == "floor" or not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        he = np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
        out.append((m.geom(g).name, d.geom_xpos[g] - he, d.geom_xpos[g] + he))
    return out


def _slide(lo, hi, boxes, axis, sign, zband):
    """distance [m] the box (lo, hi) can move along +/- axis before it meets a static box whose z extent meets zband; None when nothing is in the way within FREE_MAX_M.  Returns (dist, name)."""
    o = 1 - axis if axis < 2 else 0
    best = (None, None)
    for name, blo, bhi in boxes:
        if bhi[2] <= zband[0] or blo[2] >= zband[1]:
            continue
        if bhi[o] <= lo[o] or blo[o] >= hi[o]:                          # the perpendicular extents must overlap
            continue
        gap = (blo[axis] - hi[axis]) if sign > 0 else (lo[axis] - bhi[axis])
        if gap < -1e-9:                                                  # already overlapping on this axis: the box is beside, not in front
            continue
        if gap <= FREE_MAX_M and (best[0] is None or gap < best[0]):
            best = (float(gap), name)
    return best


def _base_aabb(m, d):
    """AABB (lo, hi) of the base's non-arm collision geoms (chassis, torso, wheels) in the posed model; MODEL: hull vertices of each geom (clearance._hull_pts)."""
    pts = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        bn = m.body(m.geom_bodyid[g]).name
        if m.body_rootid[m.geom_bodyid[g]] != m.body_rootid[m.body("base").id] or bn.startswith(("left_arm", "right_arm")):
            continue
        P, _ = CL._hull_pts(m, g)
        pts.append(P @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    P = np.vstack(pts)
    return P.min(0), P.max(0)


def _cards(task):
    """the cards' ranges and the search regions the planner works inside (each tagged)."""
    out = {}
    try:
        from world_model.v2.backends import base_route as BR
        from world_model.v2.core import base_box as BX
        margin, mtag, msrc, mcmd = BR.query_tracking_margin(task, BX.CARD_GRID, card_path=None)
        out["base_card"] = dict(tracking_margin=_num(None if margin is None else round(float(margin), 5), "m", "MEASURED " + str(mtag)[:200]),
                                command_levels=_num([float(c) for c in BX.CARD_GRID], "m/s (card grid of base commands)", "MEASURED card grid (core/base_box.CARD_GRID)"),
                                command_used=_num(mcmd, "m/s", "MEASURED card entry the margin is the maximum of"), source=str(msrc))
    except Exception as e:                                               # no card for this task: say so, never invent one
        out["base_card"] = dict(missing=f"{type(e).__name__}: {str(e)[:160]}")
    try:
        from world_model.v2.backends import hpp_problem as HPR
        r = HPR.GRASP_BASE_REGION
        out["grasp_base_region"] = _num({k: list(v) for k, v in r.items()}, "dx m / dy m / dyaw deg around the start pose", "ASSUMED (USER 2026-11-28) backends/hpp_problem.GRASP_BASE_REGION")
    except Exception:
        pass
    try:
        from world_model.v2.backends import hpp_scene as HS
        out["claw_tilt_range"] = _num(list(HS.TILT_RANGE_DEG), "deg, + = claw tips down", "ASSUMED (USER 2026-12-14) backends/hpp_scene.TILT_RANGE_DEG")
    except Exception:
        pass
    out["clearance_min"] = _num(float(CL.CLEARANCE_MIN), "m", "ASSUMED robots/nero_arm/clearance.CLEARANCE_MIN")
    return out


def scene_digest(task, gw) -> dict:
    """see the module doc.  Raises what the set raises (GeometryMissing) when a needed field has no reading."""
    from world_model.v2.backends import geom_world as GW
    ents = {n: _entity_block(gw, n) for n in sorted(gw.gs.entities)}
    obj_name = GW.carried_entity(gw)
    supports = [b for n, b in ents.items() if n != obj_name]
    pw = CP._unmoved(gw)
    nb = CP.nominal_base(gw, pw)
    dx, dy, dyaw = (float(v) for v in gw.base_dpose)
    start = (nb[0] + dx, nb[1] + dy, nb[2] + math.radians(dyaw))
    m, d, _ = CP.posed_scene(gw, None, base=start)
    boxes = _static_boxes(m, d)
    # object and slot
    oid = m.body("obj").id
    og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == oid and (m.geom_contype[g] | m.geom_conaffinity[g])]
    olo = np.min([d.geom_xpos[g] - np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g] for g in og if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX], axis=0)
    ohi = np.max([d.geom_xpos[g] + np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g] for g in og if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX], axis=0)
    obj = ents[obj_name]
    obj["model_box"] = _num(dict(lo=_rd(olo), hi=_rd(ohi)), "m AABB of the object at the planning point", "MODEL point scene (geom_world.point_world), midpoints")
    slots = []
    for name, blo, bhi in boxes:                                         # a board above the object over its footprint = a slot
        if blo[2] >= ohi[2] - 1e-3 and not (bhi[0] < olo[0] - SLOT_PAD_M or blo[0] > ohi[0] + SLOT_PAD_M or bhi[1] < olo[1] - SLOT_PAD_M or blo[1] > ohi[1] + SLOT_PAD_M):
            tag = "MODEL scene builder (the board above is not an entity of the set)"
            side = {}
            for lab, ax, sg in (("+x", 0, 1), ("-x", 0, -1), ("+y", 1, 1), ("-y", 1, -1)):
                gap, nm = _slide(olo, ohi, [b for b in boxes if b[0] != name], ax, sg, (float(olo[2]), float(ohi[2])))
                side[lab] = _num(None if gap is None else round(gap, 4), f"m from the object to {nm or 'nothing within ' + str(FREE_MAX_M) + ' m'} in its height band", "MODEL AABB gap (backends/scene_digest._slide)")
            slots.append(dict(ceiling=name, gap_above_object=_num(round(float(blo[2] - ohi[2]), 4), "m", tag), height_clear_of_object_top=_num(round(float(blo[2]), 4), "m (z of the board's underside)", tag),
                              lateral_free=side))
    free = {}
    if not GW.is_fixed(gw):
        lo, hi = _base_aabb(m, d)
        zb = (float(lo[2]), float(hi[2]))
        for lab, ax, sg in (("+x", 0, 1), ("-x", 0, -1), ("+y", 1, 1), ("-y", 1, -1)):
            gap, nm = _slide(lo, hi, boxes, ax, sg, zb)
            free[lab] = _num(None if gap is None else round(gap, 4), f"m the base body can slide along world {lab} before {nm or 'any static box'} (null = nothing within {FREE_MAX_M} m)",
                             "MODEL AABB of the base chassis/torso/wheels vs the scene's static boxes (backends/scene_digest._slide), arms excluded")
    base = dict(start_pose=_num(_rd(start), "x m, y m, yaw rad (base rotation centre)", "MODEL robot model: scenes.base_geometry + SwerveBase yaw (+ the world's base_dpose)"),
                free_space=free, fixed_base=bool(GW.is_fixed(gw)))
    dig = dict(task=task, set_key=gw.key(), legend=LEGEND, supports=supports, object=obj, slots=slots, base=base, cards=_cards(task))
    dig["lines"] = digest_lines(dig)
    return dig


def _fmt(n):
    if not isinstance(n, dict) or "value" not in n:
        return str(n)
    v = n["value"]
    if v is None:
        return f"no obstacle within {FREE_MAX_M} m [{n['tag'].split(' ')[0]}]"
    return f"{v} {n['unit']} [{n['tag'].split(' ')[0]}]"


def digest_lines(dig) -> list:
    L = [f"SCENE DIGEST for {dig['task']} (set {dig['set_key']}); {dig['legend']}"]
    for s in dig["supports"]:
        L.append(f"support {s['name']} roles={s['roles']}: centre xy {_fmt(s['centre_xy'])}; size {_fmt(s['size'])}; yaw {_fmt(s['yaw'])}" + (f"; top z {_fmt(s['top_z'])}" if "top_z" in s else ""))
    o = dig["object"]
    L.append(f"object {o['name']}: centre xy {_fmt(o['centre_xy'])}; size {_fmt(o['size'])}; yaw {_fmt(o['yaw'])}; model box {_fmt(o['model_box'])}")
    if not dig["slots"]:
        L.append("slots: none (no static box above the object)")
    for sl in dig["slots"]:
        L.append(f"slot under {sl['ceiling']}: gap above the object top {_fmt(sl['gap_above_object'])}; board underside z {_fmt(sl['height_clear_of_object_top'])}; "
                 + "; ".join(f"free {k} {_fmt(v)}" for k, v in sl["lateral_free"].items()))
    b = dig["base"]
    L.append(f"base start pose {_fmt(b['start_pose'])}" + ("; fixed base" if b["fixed_base"] else ""))
    for k, v in b["free_space"].items():
        L.append(f"base free space {k}: {_fmt(v)}")
    for k, v in dig["cards"].items():
        if isinstance(v, dict) and "value" in v:
            L.append(f"{k}: {_fmt(v)}")
        elif isinstance(v, dict):
            L.append(f"{k}: " + "; ".join(f"{kk} {_fmt(vv)}" for kk, vv in v.items()))
    return L
