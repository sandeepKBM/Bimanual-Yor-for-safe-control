"""backends/grounder.py -- the grounding tools of the target-state design (docs/design/vlm_target_states_2026-12-06.md section 4).  SIMULATION ONLY, no network, no LLM.

Queries on a SET world (a `backends/geom_world.GeomWorld`: the measured set, never the truth world).  Each returns CANDIDATES with ids, margins, the guarantee type and the tags of the
numbers used, so the VLM picks an id and writes no number (USER 2026-12-06):

    supports(world)                    support ids: top interval, free-area half extents, whether the carried object's upper footprint fits, headroom under a roof
    placements(world, obj, support)    region ids on a support: the object-centre region, its clearance margin to the support edge
    grasp_modes(world, obj)            grasp-mode ids (GraspSpec.key()), their hold margin over the members of the set
    regions(world, entity)             base region ids: a route from the base's start pose to the pose the goal needs (route forms of base_route), the region around its end pose
    viewpoints(world, entity)          viewpoint ids: NOT BUILT (the set backend has no visibility model); answers `missing`
    resolve(target, roles, world, answers) -> GoalSpec     one Target -> one GoalSpec; an empty region raises PlanRefused with the reason (grounding is a check)

Answer format: dict(query, status, candidates, rejected, guarantee, n, tags, why, set_guarantee).  status "ok" | "limit" (no candidate; the reason is in why) | "missing" (the set lacks a field or the
model is unbuilt) | "invalid".  The queries never raise (as backends/model_query.answer); `resolve` raises PlanRefused.

Guarantee types (AGENTS.md rule 7): placements / supports are `proof` under MODEL over every member of the measured box (closed form, conservative: the interval ends, the yaw swept; the box itself is
`sampled` over the noise study, set_guarantee = "sampled"); grasp_modes / regions are `sampled` with n = the members checked (geom_world.members: 11 worlds).  A number with no source is `missing`.

Tags: MEASURED = the set's intervals; MODEL = closed-form geometry / the scene model; USER 2026-11-28 = the HPP base region numbers (hpp_problem); ASSUMED (not yet approved) = the constants below.
"""
from __future__ import annotations

import math

import numpy as np

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import geom_world as GW
from world_model.v2.backends import hpp_problem as HPR
from world_model.v2.core.geometry import GeometryMissing
from world_model.v2.core.types import GoalSpec, GraspSpec, PlanRefused, PoseRegion, Target

QUERIES = ("supports", "placements", "grasp_modes", "regions", "viewpoints")
PLACEMENT_SHIFT_FRAC = 0.5          # ASSUMED (not yet approved): extra placement candidates sit at +-this fraction of the free half-range along each support axis (with the centre: 5 + the task goal)
PLACEMENT_REGION_HALF_M = 0.01      # ASSUMED (not yet approved) [m]: half-width of a placement region (the object centre may land anywhere within +- this of the candidate centre)
GRASP_MODES = (("same", None, 0.0), ("same", 0, 0.0), ("same", 180, 0.0), ("swap", None, 0.0), ("swap", 0, 0.0), ("swap", 180, 0.0))   # ASSUMED (not yet approved): the grasp modes offered (side x roll, pitch 0)
BASE_REGION_NOMINAL = HPR.GOAL_BASE_REGION      # USER 2026-11-28: dx, dy [m] in the frame of the pose, dyaw [deg]: where the base may stand around the pose the goal needs
BASE_REGION_START = HPR.GRASP_BASE_REGION       # USER 2026-11-28: the same around the start pose (the grasp)
TAGS = dict(set="MEASURED the geometry set (max over n of the noise study, no safety factor)", geometry="MODEL closed-form rectangle margins over the interval ends",
            placement_shift="ASSUMED (not yet approved) PLACEMENT_SHIFT_FRAC", region_half="ASSUMED (not yet approved) PLACEMENT_REGION_HALF_M",
            grasp_modes="ASSUMED (not yet approved) GRASP_MODES", base_region="USER 2026-11-28 hpp_problem GOAL_BASE_REGION / GRASP_BASE_REGION")


def _out(query, status, why, candidates=(), rejected=(), guarantee="missing", n=None, tags=None, **extra):
    return dict(query=query, status=status, candidates=list(candidates), rejected=list(rejected), guarantee=guarantee, n=n, tags=dict(tags or {}), why=why,
                set_guarantee="sampled", **extra)


def _guarded(name):
    def deco(f):
        def g(world, *a, **kw):
            try:
                return f(world, *a, **kw)
            except GeometryMissing as e:
                return _out(name, "missing", f"GeometryMissing: {e}")
            except PlanRefused as e:
                return _out(name, "missing", f"PlanRefused: {e}")
        g.__name__, g.__doc__ = f.__name__, f.__doc__
        return g
    return deco


# ------------------------------------------------------------------------------------------------------------------------------ geometry helpers
def _rot_abs(a):
    c, s = abs(math.cos(a)), abs(math.sin(a))
    return np.array([[c, s], [s, c]])


def _crate(world):
    """the carried object's set: upper footprint half sizes, yaw half-width, position half-widths, height interval (all from the set)."""
    b = GW.object_box_bounds(world)
    return dict(half_hi=(b["sx"][1] / 2, b["sy"][1] / 2), yaw_hw=0.5 * (b["yaw"][1] - b["yaw"][0]), pos_hw=(0.5 * (b["cx"][1] - b["cx"][0]), 0.5 * (b["cy"][1] - b["cy"][0])),
                sz=b["sz"], b=b)


def _support(world, sup):
    """a support's set: inner box (lower size minus the centre half-width, support frame), its top interval, the yaw."""
    inner = GW.inner_box(world, sup)
    b = GW.field_bounds(world, sup)
    return dict(inner=inner, top=(b["cz"][0] + b["sz"][0] / 2, b["cz"][1] + b["sz"][1] / 2), b=b)


def _placement_margin(world, sup_geo, crate, centre_xy, region_half):
    """MODEL, proof over every member of the box: the smallest distance [m] from the object's footprint to the support edge when the object centre is anywhere in the region around centre_xy
    (+- region_half) and the object stands aligned with the support (placement yaw = the support's yaw, ASSUMED aligned).  Support frame; the object's upper half sizes turned by the yaw
    half-width (geom_world._ext), plus its start-position half-widths carried to the landing (|R(-yaw)| pos_hw), plus the region half-width."""
    inner = sup_geo["inner"]
    psi = inner["yaw"]
    c, s = math.cos(psi), math.sin(psi)
    d = np.array([[c, s], [-s, c]]) @ (np.asarray(centre_xy, float) - np.asarray(inner["centre"][:2], float))
    ex, ey = GW._ext(crate["half_hi"][0], crate["half_hi"][1], crate["yaw_hw"])
    pos = _rot_abs(psi) @ np.asarray(crate["pos_hw"], float)
    mx = inner["half"][0] - (abs(d[0]) + ex + pos[0] + region_half)
    my = inner["half"][1] - (abs(d[1]) + ey + pos[1] + region_half)
    return float(min(mx, my))


def _region_at(xy, z, yaw, half):
    return PoseRegion("world", (float(xy[0]) - half, float(xy[1]) - half, float(z)), (float(xy[0]) + half, float(xy[1]) + half, float(z)), (float(yaw), float(yaw)))


def _tup(r):
    return None if r is None else dict(frame=r.frame, lo=list(r.lo), hi=list(r.hi), yaw=list(r.yaw))


def _support_names(world):
    return [n for n, e in world.gs.entities.items() if e.kind == "support"]


# ------------------------------------------------------------------------------------------------------------------------------ supports
@_guarded("supports")
def supports(world):
    """support ids with their top interval, free half extents (support frame, centre half-width removed), whether the carried object's upper footprint fits centred (fit_margin_m >= 0)
    and the headroom under a roof entity above it (an obstacle entity named bookcase_mid for the bookcase compartment; None otherwise)."""
    crate = _crate(world)
    cands = []
    for sup in _support_names(world):
        g = _support(world, sup)
        inner = g["inner"]
        m = _placement_margin(world, g, crate, inner["centre"][:2], 0.0)
        e = world.gs.entities[sup]
        head = None
        if "goal_support" in e.roles and GW.BS.is_bookcase(world.base_world):
            mids = [n for n in world.gs.entities if GW.geom_of(world, n) == "bookcase_mid"]
            if mids:
                mb = GW.field_bounds(world, mids[0])
                head = float((mb["cz"][0] - mb["sz"][1] / 2) - (g["top"][1] + crate["sz"][1]))     # roof underside (lowest) - object top at its highest on the highest support top
        cands.append(dict(id=sup, roles=sorted(e.roles), top_m=[float(v) for v in g["top"]], free_half_m=[float(v) for v in inner["half"][:2]], yaw=float(inner["yaw"]),
                          fits=bool(m >= 0.0), fit_margin_m=m, headroom_m=head))
    fits = [c for c in cands if c["fits"]]
    return _out("supports", "ok" if cands else "limit", "" if cands else "the set holds no support entity", fits, [dict(c, reason="the object's upper footprint does not fit") for c in cands if not c["fits"]],
                "proof", len(cands), dict(set=TAGS["set"], geometry=TAGS["geometry"]))


# ------------------------------------------------------------------------------------------------------------------------------ placements
def _goal_support_name(world):
    return GW.goal_entity(world)


@_guarded("placements")
def placements(world, obj, support):
    """region ids on `support` (an entity id of the set): the centre of the free box, four shifts of PLACEMENT_SHIFT_FRAC of the free half-range along the support axes and, on the
    goal support, 'task_goal' = the goal pose the task states (backend place_pose_xy).  A candidate is kept when its margin >= 0 (the footprint stays on the support for every member of the
    box); margin_m is that margin, rank 0 = largest.  obj is the carried entity id (only the carried object is placed today)."""
    if support not in world.gs.entities or world.gs.entities[support].kind != "support":
        return _out("placements", "invalid", f"{support!r} is not a support entity of the set; have {_support_names(world)}")
    if obj != GW.carried_entity(world):
        return _out("placements", "invalid", f"{obj!r} is not the carried entity {GW.carried_entity(world)!r}")
    crate = _crate(world)
    g = _support(world, support)
    inner = g["inner"]
    psi = inner["yaw"]
    c, s = math.cos(psi), math.sin(psi)
    R = np.array([[c, -s], [s, c]])
    z = 0.5 * (g["top"][0] + g["top"][1]) + 0.5 * 0.5 * (crate["sz"][0] + crate["sz"][1])
    c0 = np.asarray(inner["centre"][:2], float)
    spots = [("centre", c0)]
    f = PLACEMENT_SHIFT_FRAC
    for nm, (ux, uy) in (("+u", (1, 0)), ("-u", (-1, 0)), ("+v", (0, 1)), ("-v", (0, -1))):
        spots.append((nm, c0 + R @ np.array([ux * f * inner["half"][0], uy * f * inner["half"][1]])))
    if "goal_support" in world.gs.entities[support].roles:
        try:
            spots.append(("task_goal", np.asarray(GW.place_pose_xy(world), float)))
        except Exception as e:            # the scene model could not give the goal: the candidate is absent (reported)
            spots.append(("task_goal", e))
    ok, bad = [], []
    for nm, xy in spots:
        if isinstance(xy, Exception):
            bad.append(dict(id=f"{support}#{nm}", reason=f"no goal pose: {type(xy).__name__}: {str(xy)[:120]}"))
            continue
        m = _placement_margin(world, g, crate, xy, PLACEMENT_REGION_HALF_M)
        cand = dict(id=f"{support}#{nm}", support=support, centre_xy=[float(xy[0]), float(xy[1])], z=float(z), yaw=float(psi), margin_m=m, region=_tup(_region_at(xy, z, psi, PLACEMENT_REGION_HALF_M)),
                    support_top_m=[float(v) for v in g["top"]], region_half_m=PLACEMENT_REGION_HALF_M)
        (ok if m >= 0.0 else bad).append(cand if m >= 0.0 else dict(cand, reason=f"margin {m:.4f} m < 0: the footprint leaves the support for some member of the box"))
    ok.sort(key=lambda d: -d["margin_m"])
    for i, cd in enumerate(ok):
        cd["rank"] = i
    why = "" if ok else f"no placement on {support!r} keeps the object's footprint on it for every member of the measured box"
    return _out("placements", "ok" if ok else "limit", why, ok, bad, "proof", len(spots),
                dict(set=TAGS["set"], geometry=TAGS["geometry"], region_half=TAGS["region_half"], placement_shift=TAGS["placement_shift"]), obj=obj, support=support)


# ------------------------------------------------------------------------------------------------------------------------------ grasp modes
@_guarded("grasp_modes")
def grasp_modes(world, obj, modes=None):
    """grasp-mode ids (GraspSpec.key()) with the hold margin over the members of the set (geom_world.hold_report: ok = every member has a hold; min joint margin and clearance of the planning
    point / the worst member).  Only modes with a hold are candidates."""
    if obj != GW.carried_entity(world):
        return _out("grasp_modes", "invalid", f"{obj!r} is not the carried entity {GW.carried_entity(world)!r}")
    ok, bad = [], []
    for side, roll, pitch in (GRASP_MODES if modes is None else modes):
        gs = GraspSpec(side, roll, pitch)
        try:
            r = GW.hold_report(world, grasp=gs)
        except Exception as e:                                       # GraspUnreachable (a PlanRefused) or a solver error: this mode is rejected with the reason
            bad.append(dict(id=gs.key(), side=side, roll_deg=roll, pitch_deg=pitch, reason=f"{type(e).__name__}: {str(e)[:160]}"))
            continue
        cand = dict(id=gs.key(), side=side, roll_deg=roll, pitch_deg=pitch, n_members=int(r["n"]), n_ok=int(sum(1 for o, _ in r["per_member"] if o)), clear_min_m=r.get("clear_min_m"))
        if r["ok"]:
            mb = r.get("margin_by_joint") or {}
            cand["min_joint_margin_rad"] = float(min(min(v) for v in mb.values())) if mb else None
            ok.append(cand)
        else:
            bad.append(dict(cand, reason="no hold for some member of the set"))
    ok.sort(key=lambda d: -(d["min_joint_margin_rad"] if d["min_joint_margin_rad"] is not None else -1e9))
    for i, cd in enumerate(ok):
        cd["rank"] = i
    why = "" if ok else "no offered grasp mode has a hold for every member of the set"
    return _out("grasp_modes", "ok" if ok else "limit", why, ok, bad, "sampled", len(GW.members(world)), dict(set=TAGS["set"], grasp_modes=TAGS["grasp_modes"]), obj=obj)


# ------------------------------------------------------------------------------------------------------------------------------ base regions
def _base_region(pose, region):
    """PoseRegion (world) of the offsets `region` (dx, dy [m], dyaw [deg], in the frame of `pose`): xy = the world AABB of the rotated offset rectangle, yaw = pose yaw + dyaw."""
    x, y, yaw = (float(v) for v in pose)
    c, s = math.cos(yaw), math.sin(yaw)
    cx = x + c * 0.5 * sum(region["dx_m"]) - s * 0.5 * sum(region["dy_m"])
    cy = y + s * 0.5 * sum(region["dx_m"]) + c * 0.5 * sum(region["dy_m"])
    ex = abs(c) * 0.5 * (region["dx_m"][1] - region["dx_m"][0]) + abs(s) * 0.5 * (region["dy_m"][1] - region["dy_m"][0])
    ey = abs(s) * 0.5 * (region["dx_m"][1] - region["dx_m"][0]) + abs(c) * 0.5 * (region["dy_m"][1] - region["dy_m"][0])
    return PoseRegion("world", (cx - ex, cy - ey, 0.0), (cx + ex, cy + ey, 0.0), (yaw + math.radians(region["dyaw_deg"][0]), yaw + math.radians(region["dyaw_deg"][1])))


def _offs(region):
    return {k: [float(v) for v in region[k]] for k in ("dx_m", "dy_m", "dyaw_deg")}


@_guarded("regions")
def regions(world, entity):
    """base region ids near `entity`.  The goal support: one candidate per route form of base_route (route_forms from the start pose to the pose the goal needs, backend required_end_pose),
    each with its route (normalized [kind, value]), the end pose and the region around it (BASE_REGION_NOMINAL); a form outside the ranges (check_ranges) is rejected with the reason.  The
    start support or the carried object: the region around the start pose (BASE_REGION_START).  The set backend must answer start_pose / required_end_pose (robot and scene MODEL)."""
    if entity not in world.gs.entities:
        return _out("regions", "invalid", f"{entity!r} is not an entity of the set")
    roles = world.gs.entities[entity].roles
    p0 = tuple(float(v) for v in GW.start_pose(world))
    tags = dict(set=TAGS["set"], base_region=TAGS["base_region"])
    if "goal_support" not in roles:
        reg = _base_region(p0, BASE_REGION_START)
        cand = dict(id=f"{entity}:start", pose=list(p0), region=_tup(reg), region_offsets=_offs(BASE_REGION_START), route=[], rank=0)
        return _out("regions", "ok", "", [cand], [], "sampled", 1, tags, entity=entity)
    pe = tuple(float(v) for v in GW.required_end_pose(world))
    ok, bad = [], []
    for form, route in BR.route_forms(p0, pe, GW.goal(world)["retreat_m"]):
        errs = BR.check_ranges(route)
        if errs:
            bad.append(dict(id=f"{entity}:{form}", reason=f"route outside the ranges: {errs}"))
            continue
        end = tuple(float(v) for v in BR.route_end(p0, route))
        miss = float(math.hypot(end[0] - pe[0], end[1] - pe[1]))
        ok.append(dict(id=f"{entity}:{form}", form=form, route=[[k, float(v)] for k, v in route], pose=list(pe), route_end=list(end), end_miss_m=miss, region=_tup(_base_region(pe, BASE_REGION_NOMINAL)), region_offsets=_offs(BASE_REGION_NOMINAL)))
    for i, cd in enumerate(ok):
        cd["rank"] = i
    why = "" if ok else f"no base route form reaches the pose the goal needs ({pe}) inside the route ranges"
    return _out("regions", "ok" if ok else "limit", why, ok, bad, "sampled", len(ok) + len(bad), tags, entity=entity)


# ------------------------------------------------------------------------------------------------------------------------------ viewpoints
def viewpoints(world, entity):
    """NOT BUILT: the set backend has no visibility / occlusion model, so no viewpoint can be grounded.  Answers `missing` (design build step 7 adds the model); never invents a viewpoint."""
    return _out("viewpoints", "missing", "no visibility model on the set backend: a viewpoint (base pose, lift, camera with the entity in view) cannot be grounded yet", guarantee="missing",
                tags=dict(viewpoints="missing: unbuilt"), entity=entity)


# ------------------------------------------------------------------------------------------------------------------------------ resolve
def answer(query, world, **args):
    """dispatch by name: answer("placements", world, obj=..., support=...) -> the answer dict (never raises)."""
    if query not in QUERIES:
        return _out(str(query), "invalid", f"unknown query {query!r}; have {list(QUERIES)}")
    return {"supports": supports, "placements": placements, "grasp_modes": grasp_modes, "regions": regions, "viewpoints": viewpoints}[query](world, **args)


def _role(roles, name):
    return roles.get(name, name)


def _pick(ans, cid, what):
    if ans["status"] != "ok":
        raise PlanRefused(f"{what}: {ans['why']}", reason="empty_region" if ans["status"] == "limit" else "grounding_missing", query=ans["query"], status=ans["status"])
    if cid is None:
        return ans["candidates"][0]
    for c in ans["candidates"]:
        if c["id"] == cid:
            return c
    raise PlanRefused(f"{what}: id {cid!r} is not a candidate the {ans['query']} query returned ({[c['id'] for c in ans['candidates']]})", reason="unknown_candidate", query=ans["query"])


def _prov(ans, cand, **extra):
    return dict(query=ans["query"], status=ans["status"], guarantee=ans["guarantee"], n=ans.get("n"), set_guarantee=ans.get("set_guarantee"), tags=dict(ans["tags"]), candidate=cand, **extra)


def _region(d):
    return None if d is None else PoseRegion(d["frame"], tuple(d["lo"]), tuple(d["hi"]), tuple(d["yaw"]))


def resolve(target: Target, roles: dict, world_set, answers: dict | None = None) -> GoalSpec:
    """Target -> GoalSpec on the measured set.  roles maps a role name ('carried', 'goal_support') to an entity id; a target field that is not a role is read as an entity id.  answers holds
    earlier query answers by query name (a batch's results); a query not in it is run here.  A candidate id the VLM names must be in the answer (else PlanRefused, reason unknown_candidate);
    no region id = the best-ranked candidate.  An empty region, a missing query or an unbuilt model raises PlanRefused with the reason."""
    ans = dict(answers or {})
    k = target.kind
    keep = tuple(target.keep)
    if k in ("released", "hold_still", "back_to"):
        return GoalSpec(target, keep=keep, guarantee="proof", provenance=dict(grounded_by=None, note="no geometry is used: nothing to ground"))
    if k == "holding":
        obj = _role(roles, target.obj)
        a = ans.get("grasp_modes") or grasp_modes(world_set, obj)
        c = _pick(a, target.grasp, f"holding({obj})")
        return GoalSpec(target, grasp_mode=c["id"], keep=keep, guarantee=a["guarantee"], provenance=_prov(a, c))
    if k in ("on", "in"):
        obj, sup = _role(roles, target.obj), _role(roles, target.support)
        a = ans.get("placements")
        if a is None or a.get("support") != sup:
            a = placements(world_set, obj, sup)
        c = _pick(a, target.region, f"{k}({obj}, {sup})")
        ban = None
        if "goal_support" in world_set.gs.entities[sup].roles:                  # the base region of the goal: the first route form (resolve of base_at overrides it)
            ba = ans.get("regions") or regions(world_set, sup)
            if ba["status"] == "ok":
                ban = (ba, ba["candidates"][0])
        base = None if ban is None else _region(ban[1]["region"])
        prov = _prov(a, c, base=None if ban is None else _prov(ban[0], ban[1]))
        return GoalSpec(target, obj_region=_region(c["region"]), support_id=sup, support_top=0.5 * (c["support_top_m"][0] + c["support_top_m"][1]), base_region=base, keep=keep,
                        guarantee=a["guarantee"], provenance=prov)
    if k in ("base_at", "base_facing"):
        ent = _role(roles, target.entity or target.support or "goal_support")
        a = ans.get("regions") or regions(world_set, ent)
        c = _pick(a, target.region, f"{k}({ent})")
        return GoalSpec(target, base_region=_region(c["region"]), keep=keep, guarantee=a["guarantee"], provenance=_prov(a, c))
    if k == "observed":
        ent = _role(roles, target.entity)
        a = ans.get("viewpoints") or viewpoints(world_set, ent)
        c = _pick(a, target.view, f"observed({ent})")      # viewpoints is unbuilt: always raises PlanRefused (reason grounding_missing) until a visibility model exists
        return GoalSpec(target, viewpoint=c, keep=keep, guarantee=a["guarantee"], provenance=_prov(a, c))
    raise PlanRefused(f"target kind {k!r} has no grounding", reason="grounding_missing")
