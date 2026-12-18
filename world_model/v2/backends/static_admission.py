"""backends/static_admission.py -- runs checks/admit.admit and returns carry_cert.static_cell's dict (BIMANUAL_CHECKER=unified).  SIMULATION ONLY.

The caller (backends/carry/carry_cert.static_cell) builds the PathSamples (payload_envelope.PathSamples;
a PlanRefused never gets here), so this module imports no planner.  Keys, rounding, row names and the guarantee texts are the legacy dict's; the decision
(action, a_admit, rows' ok / u / margin) is admit's.  T_cap is always None here (the old claw twist rule has no unified counterpart).
"""
from __future__ import annotations


import numpy as np

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends import payload_envelope as PE
from world_model.v2.backends.carry import envelope as E
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.core import tasks as TK
from world_model.v2.checks import admit as AD

ROW_GUAR = ("sampled: exact under MODEL at each path sample, between samples NOT covered (rigid weld ASSUMED, quasi-static, NERO MJCF arms, config.tau_limit() torque, 3 kg payload, no claw rows (user 11-02), "
            f"admit u <= {E.U_ADMIT} MODEL, USER 11-09)")      # carry_cert.static_cell's row_guar for T_cap=None
SUPPORT_GUAR = ("proof under MODEL (rigid object on a flat support: at rest iff the total COM is over the contact "
                "rectangle (pot: bottom disc); placement at the nominal destination, placement error NOT covered)")   # carry_cert.support_row's text


def support_top(task: str, world) -> dict:
    """the destination support top {top, x, y} of the task's world (legacy: shelf for the box, counter for trays/pot, counter2 of the swerve scene for table-behind)."""
    t = TK.task(task)
    if t.base:
        from world_model.v2.backends import base_route as BR
        return BR.default_backend().supports(world)[t.goal_support]
    if CS.is_set_world(world):                                                    # a fixed-base task's measured set: the set backend's supports (the point world's tops, same format)
        from world_model.v2.backends import geom_world as GW
        return GW.supports(world)[t.goal_support]
    return SC.support_tops(world)[t.goal_support]


def plan_end_xy(task: str, world, wp):
    """MODEL: world xy of the carried object at the END of the compiled plan of a table-behind task: the run world's object start xy + the planned object offset (waypoint nodes, arm/base
    frame), mapped through the base route's end pose from the geometry backend's start pose (the transform after the base drive).  None when there is no
    waypoint plan or it has no base move."""
    if wp is None or not getattr(wp, "base", None):
        return None
    from world_model.v2.backends import base_route as BR
    be = BR.default_backend()
    p0 = be.start_pose(world)
    after, route, _lv = wp.base[0]
    pe = BR.route_end(p0, BR.normalize_route(route))
    dl = float(pe[2]) - float(p0[2])
    obj_xy = be.object_box(world)["xy"] if CS.is_set_world(world) else world.obj_xy          # set world (G2): the planning point's crate xy (interval midpoints), the backend's reader
    x_end = np.asarray(obj_xy, float)[:2] + np.asarray(wp.nodes()[-1], float)[:2]
    return np.asarray(pe[:2], float) + BR.rot(dl) @ (x_end - np.asarray(p0[:2], float))


def support_geo_for(world, goal):
    """the support geometry of the goal landing + `bounds` when the backend has them (a set backend: the support row is then the minimum over every member, checks/support.py); the truth backend
    adds nothing (same pattern as rule1_contents.Ctx.support_geo)."""
    from world_model.v2.backends import base_route as BR
    if CS.is_set_world(world):                                                    # a set world always reads the set backend (fixed-base tasks too: the support rectangle = the set's, never the midpoint scene's)
        from world_model.v2.backends import geom_world as GW
        be = GW
    else:
        be = BR.default_backend()
    geo = be.support_geo(world, goal)
    fb = getattr(be, "support_geo_bounds", None)
    return dict(geo, bounds=fb(world, goal)) if callable(fb) else geo


def admit_static(task: str, cell, world, spec, path: AD.PathSamples, planner: str, wp=None, be=None, end_xy=None, end_yaw=None) -> dict:
    """A set world (GeomWorld) goes to static_cell_set (the per-member rows, G2); a sim world runs the single admission (truth runs unchanged).
    be: the envelope backend (None -> payload_envelope.EnvelopeBackend of the world); end_xy: the world xy of the object at the plan's end (None -> plan_end_xy(wp));
    end_yaw: the world yaw of the object at the plan's end (None -> start yaw + base turn, base_sweep.support_geo).
    These are for a plan that is not a waypoint plan (backends/hpp_static: an HPP plan); a set world takes none."""
    if CS.is_set_world(world):
        if be is not None or end_xy is not None or end_yaw is not None:
            raise ValueError("admit_static: be / end_xy / end_yaw are not supported on a set world")
        return static_cell_set(task, cell, world, spec, path, planner, wp)
    return _admit_one(task, cell, world, spec, path, planner, wp, be=be, end_xy=end_xy, end_yaw=end_yaw)


def refused_static(task, cell, spec, why):
    """static verdict when no admission row can be formed: not admitted, no rows.  Same keys the callers read."""
    cont = spec.contents
    return dict(task=task, cell=list(cell), contents_m=[cont.m_lo, cont.m_hi], action="refuse (unreachable)", a_admit=None, a_open=min([ol.a_max for ol in spec.open_limits], default=np.inf),
                u_nom=float("inf"), worst_nom={}, u_one_nom=float("inf"), worst_one={}, T_cap=None, rows={}, planner="hpp", why=why)


def _admit_one(task: str, cell, world, spec, path: AD.PathSamples, planner: str, wp=None, pw=None, be=None, end_xy=None, end_yaw=None) -> dict:
    """one admission.  world = what the support / plan readers take (a sim world, or the GeomWorld of a set); pw = the sim world the envelope's o_ref reads (None -> world).
    be / end_xy: see admit_static."""
    t = TK.task(task)
    be = PE.EnvelopeBackend(world if pw is None else pw) if be is None else be
    sup = support_top(task, world)
    if t.base:
        d = np.asarray(path.disp, float).copy()
        end_xy = plan_end_xy(task, world, wp) if end_xy is None else np.asarray(end_xy, float)    # USER 11-17: the support row at the PLAN's end pose
        if end_xy is None:                                                  # no plan end pose = MISSING = refused (never an admission)
            return refused_static(task, cell, spec, "support_dest: the plan's end pose is not available (MISSING): " + ("no waypoint plan" if wp is None else "no base move in the plan"))
        d[:2] = end_xy - be.o_ref()[:2]
        path = AD.PathSamples(path.offs, path.per_seg, path.cap, d)
    geo = None
    if t.base or CS.is_set_world(world):                 # a set world's support row holds for EVERY member (bounds: centre / yaw / lower size, crate pose / yaw / lower footprint), never for the midpoint support only
        from world_model.v2.core.geometry import GeometryMissing
        try:
            geo = support_geo_for(world, t.goal_support)
        except GeometryMissing as e:                    # the bounds cannot be formed: refused by name, never the midpoint row
            return refused_static(task, cell, spec, f"support_dest: the support bounds are not available (MISSING): {e}")
    if geo is not None and end_yaw is not None:         # the COM offset and the footprint turn with the yaw the object really ends in
        geo = dict(geo, obj_yaw=float(end_yaw))
    adm = AD.admit(t, spec, path, be, (sup["x"], sup["y"], geo) if geo else (sup["x"], sup["y"]))
    rows = {}
    by_name = {r.name[len("torque_payload["):-1]: r for r in adm.rows if r.name.startswith("torque_payload[")}
    for seg, rr in adm.seg_rows.items():
        if seg == "release":
            continue
        rows[seg] = {}
        for name, r in rr.items():
            if name == "torque_payload":
                n = r["n_samples"]
                w = dict(r["worst"])
                if "a_vertex" in by_name[seg].worst:     # legacy worst["a"] = the binding acceleration-box vertex (payload.torque_row keeps it as "a_vertex")
                    w["a"] = by_name[seg].worst["a_vertex"]
                rows[seg][name] = dict(r, worst=w, guarantee=ROW_GUAR + f" over the cell x acceleration box at {n} path samples")
            elif name == "open_content":
                rows[seg][name] = dict(r, a_open=round(float(r["a_open"]), 4), guarantee="proof under MODEL (quasi-static liquid surface; slosh NOT covered)")
    sup_row = next(r for r in adm.rows if r.name == "support_dest")
    sd = dict(ok=sup_row.ok, margin_m=round(float(sup_row.margin), 4), worst=(dict(m=sup_row.worst["m"], c=sup_row.worst["c"]) if "m" in sup_row.worst else None),
              support=sup, region=sup_row.worst["region"], guarantee=SUPPORT_GUAR)
    if sup_row.worst["shape"]["kind"] == "Disc":
        sd["disc"] = dict(centre=[round(float(v), 4) for v in sup_row.assumptions["dest_xy"]], radius=round(float(sup_row.worst["shape"]["r"]), 4))
    rows["release"] = dict(support_dest=sd)
    last = list(path.per_seg)[-1] if wp is not None else "place"       # as static_cell
    rows.setdefault(last, {})["support_dest"] = sd
    out = dict(task=task, cell=list(cell), contents_m=list(adm.contents_m), action=adm.action, a_admit=adm.a_admit, a_open=adm.a_open,
               u_nom=round(adm.u_nom, 4), worst_nom=adm.worst_nom, u_one_nom=round(adm.u_one_nom, 4), worst_one=adm.worst_one, T_cap=None, rows=rows)
    if planner != "scripted":
        out["planner"] = planner
    if wp is not None:
        out["wp"] = wp.key_data()
    return out


# ------------------------------------------------------------------------------------------------------------------------------ G2: the set path
SET_GUAR = ("sampled over the crate-size grid x the COM-offset corners of the measured set (each member row is a proof under MODEL for ITS crate; the grid does not bound the interior); "
            "support rows carry the crate pose / size / yaw bounds (proof under MODEL)")


def _row_dicts(rows):
    for seg in rows.values():
        for r in seg.values():
            yield r


def _severity(d: dict) -> tuple:
    """larger = worse: a failing row, then refuse, then the slow action, then the lower admitted acceleration, then the smaller support margin."""
    bad = any(r.get("ok") is False for r in _row_dicts(d["rows"]))
    rank = 3 if bad else (2 if str(d["action"]).startswith("refuse") else (1 if d["action"] == "two arms, slow" else 0))
    a = d["a_admit"]
    sm = d["rows"].get("release", {}).get("support_dest", {}).get("margin_m")
    return (rank, -(0.0 if a is None else float(a)), -(np.inf if sm is None else float(sm)))


def static_cell_set(task: str, cell, gw, spec, path: AD.PathSamples, planner: str, wp=None) -> dict:
    """static_cell's dict for a SET world (GeomWorld), G2.  One admission per MEMBER = crate-size vertex (contents_specs.size_vertices: the midpoint + the 3x3x3 grid) x corner of the COM-offset
    box (G2b, USER 11-20 Q1: worst over the 8 corners of the crate-pose interval), every member on its own crate (contents prism, empty COM), the support row with the set's bounds.  The result is the
    WORST member's dict (it refuses when any member refuses; a_admit = the minimum), plus `set`: members, their verdicts, the guarantee (SET_GUAR) and the COM box (COM_OFFSET_TAG).  `spec` supplies the
    contents mass interval only (its crate is NOT used: a set has no single crate).  Runs the readers on the set backend (geom_world) whichever backend is active."""
    import contextlib

    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import base_route as BR
    cont = spec.contents
    mem = CS.vertex_corner_members(task, float(cont.m_lo), float(cont.m_hi), gw, meas=getattr(cont, "meas", None))      # A2: the measured COM box / claw loads of the weighing follow into every member (None = as before)
    ctx = contextlib.nullcontext() if BR.default_backend() is GW else BR.use_backend(GW)
    outs = []
    with ctx:
        for lab, w, sp, _sh in mem:
            outs.append((lab, _admit_one(task, cell, gw, sp, path, planner, wp, pw=w)))
    worst_lab, worst = max(outs, key=lambda x: _severity(x[1]))
    out = dict(worst)
    hw = CS.com_offset_hw(gw)
    n = len(outs)
    for r in _row_dicts(out["rows"]):
        if "guarantee" in r:
            r["guarantee"] = f"{SET_GUAR}; n = {n} members; worst member {worst_lab}: " + str(r["guarantee"])
    out["set"] = dict(guarantee="sampled", n_members=n, n_size_vertices=len(CS.size_vertices(gw)), worst_member=worst_lab, size_vertices_tag=CS.SIZE_VERTICES_TAG,
                      com_offset_hw=[round(float(v), 6) for v in hw], com_offset_tag=CS.COM_OFFSET_TAG, tag=SET_GUAR,
                      members=[dict(label=l, action=d["action"], a_admit=d["a_admit"], u_nom=d["u_nom"]) for l, d in outs])
    return out
