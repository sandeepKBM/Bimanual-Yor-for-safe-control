"""backends/contents_specs.py -- ObjectSpec (contents set) builders, world builders and the pot's empty properties, for the carry tasks.  SIMULATION ONLY.
Table keyed by TaskDef.kind; the spill formula is checks/open_content.spill_limit (one copy)."""
from __future__ import annotations

import importlib

import numpy as np

from world_model.v2.core.worlds import objects as OB
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.core import tasks as TK
from world_model.v2.checks.open_content import spill_limit


def resolve(ref: str):
    mod, attr = ref.split(":")
    return getattr(importlib.import_module(mod), attr)


def build_world(task: str):
    """the default world object of a carry task (the static admission's)."""
    t = TK.task(task)
    cls = resolve(t.world_ref)
    kw = dict(t.world_kw)
    return cls(n_cups=t.n_cups, **kw) if t.n_cups else cls(**kw)


def empty_props(task: str):
    """(mass, COM) of the empty object: TaskDef numbers, or for the pot the MODEL scene geometry (scenes.pot_empty_props)."""
    t = TK.task(task)
    if t.empty_mass is not None:
        return TK.empty_props(t)
    m, c = SC.pot_empty_props()
    return float(m), tuple(float(x) for x in c)


def _fill_h(f_per_mug):
    return SC.CUP_BOT + f_per_mug / (SC.WATER * np.pi * SC.CUP_RIN ** 2)      # MODEL: fill height of a rigid cylinder of water


def _tray_cell(t, lo, hi, world=None):
    sp = OB.coffee_tray(t.n_cups)
    sp.contents = OB.Contents(t.n_cups * (OB.CUP["empty"] + lo), t.n_cups * (OB.CUP["empty"] + hi), sp.contents.P, sp.contents.labels)
    sp.open_limits = [OB.OpenLimit("cup_spill", spill_limit(OB.CUP["D"], OB.CUP["H"], _fill_h(hi)), "a_max = g 2 (H - h) / D, fullest fill of the cell")]
    return sp


def _tray_total(t, c_lo, c_hi, world=None):
    sp = OB.coffee_tray(t.n_cups)
    sp.contents = OB.Contents(c_lo, c_hi, sp.contents.P, dict(sp.contents.labels, m=f"interval {c_lo:.3f}..{c_hi:.3f} kg"))
    f_hi = float(np.clip(c_hi - t.n_cups * OB.CUP["empty"], 0.0, OB.CUP["fill_max_kg"]))
    sp.open_limits = [OB.OpenLimit("cup_spill", spill_limit(OB.CUP["D"], OB.CUP["H"], _fill_h(f_hi)),
                                   "a_max = g 2 (H - h) / D, one mug holding the whole fill hi")]
    return sp


def _box(t, lo, hi, world=None):
    if is_set_world(world):
        raise ValueError("spec_from_cell / spec_from_total of a box task need ONE sim world (the crate size sets the contents prism and the empty COM): loop over "
                         "size_vertices(world) (M4: 8 size corners + midpoint) and use contents_at(contents, w_i)")
    return OB.boxed(lo, hi, outer=getattr(world, "box_outer", None))      # the contents prism / empty COM follow the world's drawn crate


def _pot(t, lo, hi, world=None):
    return SC.pot_spec(lo, hi)


_CELL = {"tray": _tray_cell, "box": _box, "pot": _pot}
_TOTAL = {"tray": _tray_total, "box": _box, "pot": _pot}


def spec_from_cell(task: str, lo: float, hi: float, world=None):
    """ObjectSpec for a belief cell in the prior's unit (tray: fill per mug [kg]; box / pot: contents kg)."""
    t = TK.task(task)
    return _CELL[t.kind](t, lo, hi, world)


def spec_from_total(task: str, c_lo: float, c_hi: float, world=None):
    """ObjectSpec for a TOTAL carried contents mass in [c_lo, c_hi] (tray: mugs + fill; one mug may hold all the fill: conservative spill limit)."""
    t = TK.task(task)
    return _TOTAL[t.kind](t, c_lo, c_hi, world)


def prior_total(task: str):
    """the contents prior as a total mass interval (tray: n mugs x (empty + fill))."""
    t = TK.task(task)
    if t.n_cups:
        return t.n_cups * OB.CUP["empty"] + t.n_cups * t.prior.lo, t.n_cups * (OB.CUP["empty"] + t.prior.hi)
    return t.prior.lo, t.prior.hi


# ------------------------------------------------------------------------------------------------------------------------------ M4: crate-size vertices of a measured set
SIZE_FIELDS = ("sx", "sy", "sz")
SIZE_VERTICES_TAG = ("SAMPLED, not a proof: the 3x3x3 grid over the crate size (sx, sy, sz at lo / mid / hi = 27 worlds); the margin is not multilinear in the size because the hold pose "
                     "moves with it, so the grid does not bound the interior by construction.  ASSUMED grid resolution (owner 11-20: corners do not bound the interior, see world 2 L3 base_tip light).  "
                     "Guarantee as today (sampled card x contents vertices), now also sampled over this grid")
GRID = (0, 1, 2)      # ASSUMED: lo / mid / hi per size axis (owner 11-20)


def is_set_world(world) -> bool:
    """True for a GeomWorld (the set backend's world, measured GeometrySet), False for a sim world / None (truth backend)."""
    if world is None:
        return False
    from world_model.v2.backends import geom_world as GW
    return isinstance(world, GW.GeomWorld)


def size_vertices(world):
    """[(label, sim world)] the worlds one row must hold for.  Truth backend (a sim world or None): [("truth", world)], exactly today's single world.
    Set backend (GeomWorld): a tray / pot task: [("mid", planning point)] only (the object is not drawn).  A crate task: the planning point (interval midpoints, label "mid") + the carried crate's size on the 3x3x3 grid lo / mid / hi of sx, sy, sz (label "sx<lo|mid|hi>_sy..._sz...":
    box_outer replaced; the all-mid point equals the planning point and is dropped) = 27 worlds.  Raises stack.geometry.GeometryMissing when a crate size has no reading (fail closed)."""
    if not is_set_world(world):
        return [("truth", world)]
    import dataclasses
    import itertools
    from world_model.v2.backends import geom_world as GW
    pw = GW.point_world(world)
    if not hasattr(pw, "box_outer"):                   # MODEL: only a crate world takes the measured outer size (box_outer); the tray and the pot are the task's fixed object model (USER 2026-12-06), so there is one member
        return [("mid", pw)]
    GW.require_positive_sizes(world)                   # the "lo" vertex builds a crate of the lower size: GeometryDegenerate (named) when a lower size is <= 0, never a spec-compile ValueError
    b = GW.object_box_bounds(world)
    out = [("mid", pw)]
    mid = tuple(float(x) for x in pw.box_outer)
    for ks in itertools.product(GRID, repeat=3):
        size = tuple(0.5 * (b[f][0] + b[f][1]) if k == 1 else float(b[f][k // 2]) for f, k in zip(SIZE_FIELDS, ks))
        if size == mid:
            continue
        label = "_".join(f"{f}{('lo', 'mid', 'hi')[k]}" for f, k in zip(SIZE_FIELDS, ks))
        out.append((label, dataclasses.replace(pw, box_outer=size)))
    return out


def contents_at(contents, world):
    """the contents set of `contents` on the crate of sim `world` (box tasks): the COM prism follows the world's crate (objects.boxed); a one-point COM (oracle) is kept;
    a world without box_outer (tray, pot) returns `contents` unchanged.  Truth: contents is returned as is by the callers (they do not call this)."""
    if not hasattr(world, "box_outer") or len(contents.P) <= 1:
        return contents
    c = OB.boxed(contents.m_lo, contents.m_hi, outer=world.box_outer, meas=getattr(contents, "meas", None)).contents      # A2: a measured COM box is clipped to THIS crate's interior; none = the whole interior, as before
    c.labels = dict(contents.labels, P=c.labels.get("P", ""))
    return c


def worst_row(rows, labels, name=None, allowance=0.0, allowance_tag="", cap="sampled"):
    """combine the rows of one check over the size vertices -> ONE Row: ok = every row ok, margin = the smallest margin, worst = that row's worst + the vertex label, guarantee = no
    stronger than `cap` ("sampled": a grid), n = the smallest n.  A row with no margin (missing) makes the result missing.  One row (truth) -> returned unchanged (bit-identical)."""
    import dataclasses
    if len(rows) == 1:
        return rows[0]
    from world_model.v2.checks.row import ORDER
    bad = [(l, r) for l, r in zip(labels, rows) if r.margin is None]
    if bad:
        l, r = bad[0]
        return dataclasses.replace(r, ok=False, assumptions=dict(r.assumptions or {}, size_vertex=l))
    allowance = float(allowance)
    i = min(range(len(rows)), key=lambda j: rows[j].margin)
    r = rows[i]
    g = r.guarantee if ORDER.index(r.guarantee) <= ORDER.index(cap) else cap      # cap="proof": a combination over an exact enumeration (the COM-box corners, G2b) keeps the rows' guarantee
    ns = [x.n for x in rows if x.n is not None]
    ass = dict(r.assumptions or {}, size_vertices=dict(tag=SIZE_VERTICES_TAG, labels=list(labels), worst_vertex=labels[i],
                                                        margins={l: x.margin for l, x in zip(labels, rows)}, n_vertices=len(rows)))
    margin = r.margin
    ok = all(x.ok for x in rows)
    if allowance:       # the set's margin = the vertex minimum minus the allowance (the truth backend never reaches here: one row returns above)
        ass["size_vertices"].update(allowance_m=allowance, allowance_tag=allowance_tag, margin_vertex_min=r.margin)
        margin = r.margin - allowance
        ok = ok and margin >= 0.0
    return dataclasses.replace(r, ok=ok, margin=margin, guarantee=g, n=min(ns) if ns else None, assumptions=ass,
                               worst=dict(r.worst, size_vertex=labels[i]) if isinstance(r.worst, dict) else r.worst,
                               why=next((x.why for x in rows if not x.ok), "") or ("" if ok else f"vertex minimum {r.margin * 1e3:.2f} mm is inside the {allowance * 1e3:.1f} mm allowance ({allowance_tag})"))


# ------------------------------------------------------------------------------------------------------------------------------ G2 / G2b: set specs, COM-offset box, the vertex envelope
COM_OFFSET_TAG = ("MODEL (G2b, USER 11-20 Q1): the crate's pose relative to the claws is uncertain by the measured half-widths (cx, cy, cz, yaw); the total COM may sit anywhere in the box "
                  "hw = (cx_hw + r yaw_hw, cy_hw + r yaw_hw, cz_hw), r = the xy half diagonal of the UPPER crate size (a rotation by d moves a point at radius r by <= r d).  At fixed q, mass and "
                  "accelerations the wrench is affine in the COM, so the worst over the 8 corners of the box is a proof under MODEL.  ASSUMED: the weld keeps the offset rigid; the box is in the "
                  "object frame (the yaw half-width is below 0.03 rad in the measured tables)")


def com_offset_hw(world):
    """(hx, hy, hz) [m]: the COM-offset box half-widths of a set world (COM_OFFSET_TAG).  A sim world / None (truth) -> (0, 0, 0)."""
    if not is_set_world(world):
        return (0.0, 0.0, 0.0)
    from world_model.v2.backends import geom_world as GW
    c = GW.geo_bounds(world)["crate"]
    r = 0.5 * float(np.hypot(c["size_hi"][0], c["size_hi"][1]))             # MODEL: xy half diagonal of the upper size
    ry = r * float(c["yaw_hw"])
    return (float(c["pos_hw"][0]) + ry, float(c["pos_hw"][1]) + ry, float(c["z_hw"]))


def vertex_specs(task, c_lo, c_hi, gw, com=None, meas=None):
    """[(label, sim world, ObjectSpec)] one per crate-size vertex of the set world `gw` (size_vertices: midpoint + the 3x3x3 grid), each spec built on ITS crate (the contents prism and the empty
    COM follow the size) for the contents mass interval [c_lo, c_hi] (box: kg of contents; tray / pot: spec_from_total).  spec.com_offset_hw = com_offset_hw(gw) (zero without crate-pose
    half-widths).  meas (A2, objects.Measured or None): the measured COM box / claw loads of the weighing, clipped to each vertex's own crate interior (box tasks only; None = the whole interior, as before).
    Raises ValueError on a non-set world (use spec_from_total there) and stack.geometry.GeometryMissing when a field has no reading."""
    import dataclasses
    if not is_set_world(gw):
        raise ValueError("vertex_specs: not a set world; use spec_from_total / spec_from_cell")
    hw = com_offset_hw(gw)
    out = []
    for lab, w in size_vertices(gw):
        sp = OB.boxed(c_lo, c_hi, com=com, outer=w.box_outer, meas=meas) if (TK.task(task).kind == "box") else spec_from_total(task, c_lo, c_hi, w)
        out.append((lab, w, dataclasses.replace(sp, com_offset_hw=hw)))
    return out


def vertex_corner_members(task, c_lo, c_hi, gw, com=None, meas=None):
    """[(label, sim world, spec, shift)]: vertex_specs x the corners of the COM-offset box (G2b).  label = "<size vertex>|<corner>" (just the vertex label when the box has no extent);
    spec = the vertex spec with the corner applied (empty COM and contents prism shifted); shift = the corner (3,), object frame."""
    out = []
    for lab, w, sp in vertex_specs(task, c_lo, c_hi, gw, com, meas):
        hw = np.asarray(sp.com_offset_hw, float)
        cs = OB.com_corner_specs(sp)
        sh = [x for _, x in OB.com_shifts(hw)]
        out += [(lab if len(cs) == 1 else f"{lab}|{cl}", w, spc, s_) for (cl, spc), s_ in zip(cs, sh)]
    return out


def vertex_corner_specs(task, c_lo, c_hi, gw, com=None, meas=None):
    """vertex_corner_members without the shifts: [(label, sim world, spec)]."""
    return [(l, w, sp) for l, w, sp, _ in vertex_corner_members(task, c_lo, c_hi, gw, com, meas)]


class VertexEnvelope:
    """an Envelope over a SET of crate worlds (rule1_contents, set mode): `worst` = the maximum utilisation over the members, `a_max` = the minimum over the members.  Members =
    crate-size vertex x COM-offset corner.  `contents` handed to worst / a_max is the caller's (the UPPER-size crate's); each member re-reads it on its own crate (contents_at: the COM
    prism follows the size; a one-point oracle COM is kept) and shifts it by its COM corner.  Guarantee: sampled over the size grid; proof over the COM box.  Any other attribute is NOT
    defined over a set (fail closed)."""

    def __init__(self, envelopes, labels, worlds, shifts=None):
        if not (len(envelopes) == len(labels) == len(worlds)) or not envelopes:
            raise ValueError("VertexEnvelope: envelopes, labels and worlds must be equal-length and non-empty")
        self.envelopes, self.labels, self.worlds = list(envelopes), list(labels), list(worlds)
        self.shifts = [np.zeros(3) for _ in envelopes] if shifts is None else [np.asarray(x, float) for x in shifts]
        self.arms = self.envelopes[0].arms          # one Arms per capture is shared by the members (rule1 reads arms.terms)

    def _cont(self, i, contents):
        c = contents_at(contents, self.worlds[i])
        sh = self.shifts[i]
        return c if not np.any(sh) else OB.Contents(c.m_lo, c.m_hi, np.asarray(c.P, float) + sh, dict(c.labels), c.meas)

    def worst(self, contents, keys, a, mode):
        best = None
        for i, e in enumerate(self.envelopes):
            u, det = e.worst(self._cont(i, contents), keys, a, mode)
            if best is None or u > best[0]:
                best = (u, dict(det, size_vertex=self.labels[i]))
        return best

    def a_max(self, contents, keys, mode, **kw):
        vals = [e.a_max(self._cont(i, contents), keys, mode, **kw) for i, e in enumerate(self.envelopes)]
        return None if any(v is None for v in vals) else min(vals)

    def __getattr__(self, n):
        raise AttributeError(f"VertexEnvelope: {n} is not defined over a set (fail closed)")


def upper_spec(task, c_lo, c_hi, gw, com=None, meas=None):
    """ONE ObjectSpec of a set world for the callers that need a contents set and the open limits (not the per-vertex torque): the crate at its UPPER size (grown_world), the contents prism of
    the largest crate contains every smaller one (support rows over it: proof under MODEL).  com_offset_hw = com_offset_hw(gw).  Raises ValueError on a non-set world."""
    import dataclasses
    from world_model.v2.backends import geom_world as GW
    if not is_set_world(gw):
        raise ValueError("upper_spec: not a set world")
    w = GW.grown_world(gw)
    sp = OB.boxed(c_lo, c_hi, com=com, outer=w.box_outer, meas=meas) if TK.task(task).kind == "box" else spec_from_total(task, c_lo, c_hi, w)
    return dataclasses.replace(sp, com_offset_hw=com_offset_hw(gw))
