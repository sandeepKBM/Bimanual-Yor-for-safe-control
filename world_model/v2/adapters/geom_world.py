"""adapters/geom_world.py -- the SET backend of the base-route planner: base_sweep's calls, answered from a measured GeometrySet.  SIMULATION ONLY.  (M1, 11-20)

Same call signatures as adapters/base_sweep.py (supports, goal, object_box, required_end_pose, support_geo, start_pose, levels, hold_q, compose, sweep, obstacles,
place_pose_xy), but the scene geometry comes from a `stack.geometry.GeometrySet` (one Interval per field per entity), never from the sim world.

`world` = a `GeomWorld`:
    gs          GeometrySet   the measured set (entities: the carried crate, the start support "counter", the goal support, the other boards)
    task        str           task name (stack/tasks.py); only used to build the default base_world
    base_world  BoxWorld      NON-geometry facts only (contents, masses, friction, bookcase flag, robot side).  Default = contents_specs.build_world(task) (the nominal,
                              not any drawn world).  Every GEOMETRY field of it (obj_xy, obj_yaw, box_outer, counter_centre, counter_half, bc_dxy, bc_yaw, bc_l1_h,
                              c2_dxy) is OVERWRITTEN from the set, so the set backend never reads a true value.
    entity_geom dict          set entity name -> scene geom name; default = the entity's own name, except the role defaults below (and "pan_table" -> "pan_table_top").
Roles: carried = the crate; goal_support = scene geom nero/base/scene.GOAL_GEOMS[...] ("bookcase_l1_floor" or "counter2"); START SUPPORT (GeometrySet has no such role
yet, REPORTED gap): the kind=="support" entity without the goal_support role that maps to the scene geom "counter" (by name, or entity_geom), else the only such
kind=="support" entity; ValueError when that is ambiguous.

Values:
  POINT (planning)  the interval MIDPOINT of every field (ASSUMED planning point, USER default 11-20).  supports / goal / object_box / required_end_pose / support_geo /
                    hold_q / place_pose_xy answer at the point world.
  BOUNDS (rows)     the interval ends: *_bounds accessors; grown_boxes (outer, for collision rows), inner_boxes (shrunk, for support-landing rows).
  GROWN SCENE       compose(world) = the scene builders of nero/base/scene.py run on the point world with the crate at its UPPER size, then every board / counter geom is
                    replaced by ONE box that contains every member of its set: centre +- half-width, upper size, the yaw interval swept (the hull of the rotated boxes, in the
                    frame of the midpoint yaw).  If the robot clears the grown box by d it clears every member by at least d (MODEL; the set itself is `sampled` over the noise
                    study, max over n).  sweep() = base_sweep.sweep on that scene (its episode is registered in base_sweep._EP under the grown world).
Fail closed: a field without a reading (or with contradicting readings) raises stack.geometry.GeometryMissing; a prior is never used.  Strict compose (default) also
raises GeometryMissing when a collidable static box of the scene (bookcase boards, counters, tables) has no entity in the set.  The robot's own start pose = the robot
model (MODEL: nero/base/scene.base_geometry + SwerveBase._yaw0), not the set.  No safety factor on the set half-width (USER default 11-20).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import mujoco

from world_model.v2.stack.geometry import GeometryMissing, FIELDS   # noqa: F401  (GeometryMissing re-exported)
from world_model.v2.adapters import base_sweep as BSW
from world_model.v2.nero.base import scene as BS
from world_model.v2.nero.base import smoke as SM
from world_model.v2.nero.base import swerve as SW
from world_model.v2.nero.clearance import CLEARANCE_MIN
from world_model.v2.nero.pan import scene as PS

_DEFAULT_GEOM = {"pan_table": "pan_table_top"}      # entity name -> scene geom name where they differ (the noise study's GEOM_OF)


@dataclass
class GeomWorld:
    gs: object
    task: str = "box_bookcase"
    base_world: object = None
    entity_geom: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        if self.base_world is None:
            from world_model.v2.adapters import contents_specs as CS
            self.base_world = CS.build_world(self.task)
        if not hasattr(self.base_world, "box_outer"):
            raise NotImplementedError("geom_world supports crate (BoxWorld) tasks only")


# ------------------------------------------------------------------------------------------------------------------------------ roles
def _role(gw, role):
    es = gw.gs.entities_with_role(role)
    if len(es) != 1:
        raise GeometryMissing(f"role {role!r}: need exactly one entity in the set, have {[e.name for e in es]}")
    return es[0].name


def carried_entity(gw):
    return _role(gw, "carried")


def goal_entity(gw):
    return _role(gw, "goal_support")


def goal_geom_name(gw):
    return BS.GOAL_GEOMS["bookcase_l1" if BS.is_bookcase(gw.base_world) else "counter2"]


def start_support_entity(gw):
    """START SUPPORT rule (no role in GeometrySet yet): the kind=='support' entity that is not the goal support and maps to the scene geom 'counter'; else the only such entity."""
    goal = goal_entity(gw)
    cands = [e.name for e in gw.gs.entities.values() if e.kind == "support" and e.name != goal]
    named = [n for n in cands if geom_of(gw, n) == "counter"]
    if len(named) == 1:
        return named[0]
    if len(cands) == 1:
        return cands[0]
    raise ValueError(f"start support is ambiguous: candidates {cands} (name one 'counter' or pass entity_geom)")


def geom_of(gw, name):
    if name in gw.entity_geom:
        return gw.entity_geom[name]
    e = gw.gs.entities[name]
    if "carried" in e.roles:
        return None
    if "goal_support" in e.roles:
        return goal_geom_name(gw)
    return _DEFAULT_GEOM.get(name, name)


# ------------------------------------------------------------------------------------------------------------------------------ intervals
def field_bounds(gw, entity):
    """{field: (lo, hi)} of every field of `entity` (GeometryMissing if any has no reading)."""
    h = gw.gs.box_hull(entity)
    return {f: (float(iv.lo), float(iv.hi)) for f, iv in h.items()}


def _mid(gw, entity):
    return {f: 0.5 * (lo + hi) for f, (lo, hi) in field_bounds(gw, entity).items()}


def _ext(a, b, dy):
    """max over |d| <= dy of (|cos d| a + |sin d| b) and of (|sin d| a + |cos d| b): the half extents of a rectangle (half sizes a, b) turned by up to dy."""
    def one(p, q):
        ds = math.atan2(q, p)
        return math.hypot(p, q) if dy >= ds else p * math.cos(dy) + q * math.sin(dy)
    return one(a, b), one(b, a)


def hull_box(gw, entity, upper_size=True):
    """ONE oriented box containing every member of the entity's set.  -> dict(centre (x, y, z), half (hx, hy, hz), yaw): frame = the midpoint yaw; xy half extents =
    |R(-yaw)| (centre half-widths) + the swept rectangle of the UPPER sizes over the yaw interval; z = [cz_lo - sz_hi/2, cz_hi + sz_hi/2].  upper_size=False uses the
    midpoint size (for planning-point reporting)."""
    b = field_bounds(gw, entity)
    cx, cy, cz = (0.5 * sum(b[k]) for k in ("cx", "cy", "cz"))
    hcx, hcy, hcz = (0.5 * (b[k][1] - b[k][0]) for k in ("cx", "cy", "cz"))
    psi = 0.5 * (b["yaw"][0] + b["yaw"][1])
    dy = 0.5 * (b["yaw"][1] - b["yaw"][0])
    s = math.sin(psi), math.cos(psi)
    sz = (b["sx"][1], b["sy"][1], b["sz"][1]) if upper_size else tuple(0.5 * sum(b[k]) for k in ("sx", "sy", "sz"))
    ux = abs(s[1]) * hcx + abs(s[0]) * hcy                 # |R(-psi)| (hcx, hcy)
    uy = abs(s[0]) * hcx + abs(s[1]) * hcy
    ex, ey = _ext(sz[0] / 2, sz[1] / 2, dy if upper_size else 0.0)
    zlo, zhi = b["cz"][0] - sz[2] / 2, b["cz"][1] + sz[2] / 2
    return dict(centre=(cx, cy, 0.5 * (zlo + zhi)), half=(ux + ex, uy + ey, 0.5 * (zhi - zlo)), yaw=psi)


def inner_box(gw, entity):
    """the box that lies inside EVERY member (for support-landing rows): lower size minus the centre half-width, clipped at 0.  Axes = the midpoint yaw frame; the yaw
    interval is NOT shrunk for (the row adds its bounded remainder).  -> dict(centre, half, yaw, yaw_halfwidth)."""
    b = field_bounds(gw, entity)
    cx, cy, cz = (0.5 * sum(b[k]) for k in ("cx", "cy", "cz"))
    hcx, hcy = 0.5 * (b["cx"][1] - b["cx"][0]), 0.5 * (b["cy"][1] - b["cy"][0])
    psi = 0.5 * (b["yaw"][0] + b["yaw"][1])
    s, c = math.sin(psi), math.cos(psi)
    ux, uy = abs(c) * hcx + abs(s) * hcy, abs(s) * hcx + abs(c) * hcy
    hz = max(0.0, 0.5 * b["sz"][0] - 0.5 * (b["cz"][1] - b["cz"][0]))
    return dict(centre=(cx, cy, cz), half=(max(0.0, b["sx"][0] / 2 - ux), max(0.0, b["sy"][0] / 2 - uy), hz), yaw=psi, yaw_halfwidth=0.5 * (b["yaw"][1] - b["yaw"][0]))


def grown_boxes(world):
    """{entity: hull_box} of every non-carried entity of the set (the boxes compose() writes into the scene)."""
    gw = world
    car = carried_entity(gw)
    return {n: hull_box(gw, n) for n in gw.gs.entities if n != car}


def inner_boxes(world):
    car = carried_entity(world)
    return {n: inner_box(world, n) for n in world.gs.entities if n != car}


def crate_upper(world):
    """the carried crate at its upper size: dict(centre xy, half (hx, hy, hz), yaw swept hull) = hull_box of the carried entity."""
    return hull_box(world, carried_entity(world))


def object_box_bounds(world):
    """bounds of the carried crate: {field: (lo, hi)} (xy, yaw, sizes)."""
    return field_bounds(world, carried_entity(world))


# ------------------------------------------------------------------------------------------------------------------------------ the point / grown sim worlds
def _sim_world(gw, grown=False):
    key = ("world", grown)
    if key in gw._cache:
        return gw._cache[key]
    base = gw.base_world
    car = carried_entity(gw)
    m = _mid(gw, car)
    ob = (field_bounds(gw, car)["sx"][1], field_bounds(gw, car)["sy"][1], field_bounds(gw, car)["sz"][1]) if grown else (m["sx"], m["sy"], m["sz"])
    kw = dict(obj_xy=(m["cx"], m["cy"]), obj_yaw=float(m["yaw"]), box_outer=tuple(float(v) for v in ob))
    c = _mid(gw, start_support_entity(gw))
    kw["counter_centre"] = (c["cx"], c["cy"], c["cz"])
    kw["counter_half"] = (c["sx"] / 2, c["sy"] / 2, c["sz"] / 2)
    g = _mid(gw, goal_entity(gw))
    if BS.is_bookcase(base):
        mc = BS.mirror_centre(BS.BC_RETREAT_M, BS.BC_ADVANCE_M)
        xr, yr = BS.mirror(np.asarray(kw["obj_xy"]), mc)
        x_nom = xr - kw["box_outer"][0] / 2 - BS.BC_GAP_M - BS.BC_DEPTH / 2          # bookcase centre x at bc_dxy = 0 (scene.bookcase_geometry)
        kw["bc_dxy"] = (float(g["cx"] - x_nom), float(g["cy"] - yr))
        kw["bc_yaw"] = float(g["yaw"])
        mids = [n for n in gw.gs.entities if geom_of(gw, n) == "bookcase_mid"]
        if mids:
            mb = _mid(gw, mids[0])
            kw["bc_l1_h"] = float(mb["cz"] - mb["sz"] / 2 - (kw["counter_centre"][2] + kw["counter_half"][2]))      # z_mid_bot - z_floor (z_floor = counter top, MODEL)
    else:
        cc = BS.mirror(np.asarray(kw["counter_centre"][:2]), BS.mirror_centre())
        kw["c2_dxy"] = (float(g["cx"] - cc[0]), float(g["cy"] - cc[1]))
    w = replace(base, **kw)
    gw._cache[key] = w
    return w


def point_world(world):
    """the sim-world dataclass at the planning point (midpoints, crate at its midpoint size)."""
    return _sim_world(world, False)


def grown_world(world):
    """the sim-world dataclass the grown scene is built from (midpoints, crate at its UPPER size)."""
    return _sim_world(world, True)


# ------------------------------------------------------------------------------------------------------------------------------ the grown scene
def _apply_grown(spec, gw, strict=True):
    boxes = grown_boxes(gw)
    geoms = {g.name: g for g in spec.worldbody.geoms}
    covered = set()
    for name, hb in boxes.items():
        gname = geom_of(gw, name)
        if gname is None or gname not in geoms:
            continue
        g = geoms[gname]
        yaw = hb["yaw"]
        g.pos = [float(v) for v in hb["centre"]]
        g.size = [float(v) for v in hb["half"]]
        g.quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        covered.add(gname)
    if strict:
        need = [n for n, g in geoms.items() if g.type == mujoco.mjtGeom.mjGEOM_BOX and (g.contype or g.conaffinity) and n and n != "floor"]
        miss = sorted(set(need) - covered)
        if miss:
            raise GeometryMissing(f"scene geoms with no entity in the set (strict compose): {miss}")
    return spec


def _grown_spec(gw, strict=True, **kw):
    return _apply_grown(BS.build_spec(grown_world(gw), **kw), gw, strict)


def compose(world, strict=True, **kw):
    """the GROWN compiled scene (see module doc).  strict: refuse when a collidable static box has no entity in the set."""
    return PS.apply_sim_defaults(_grown_spec(world, strict, **kw).compile())


def uncovered_geoms(world):
    """scene geoms (collidable static boxes) that no entity of the set covers; compose(strict=True) raises when this is not empty."""
    spec = BS.build_spec(grown_world(world))
    cov = {geom_of(world, n) for n in world.gs.entities}
    return sorted(g.name for g in spec.worldbody.geoms
                  if g.type == mujoco.mjtGeom.mjGEOM_BOX and (g.contype or g.conaffinity) and g.name and g.name != "floor" and g.name not in cov)


def _episode(gw):
    """CarryEpisode of the grown scene (built once per GeomWorld, ~6 s); registered in base_sweep._EP under the point and the grown sim worlds (start_pose / obstacles /
    sweep read it there)."""
    if "ep" not in gw._cache:
        gwd = grown_world(gw)
        hq_point = point_world(gw)
        orig = BS.build_spec

        def patched(world, **kw):
            spec = orig(world, **kw)
            return _apply_grown(spec, gw, True) if world == gwd else spec          # other worlds (e.g. nyu_hold's solver fingerprint) stay untouched
        BS.build_spec = patched
        try:
            ep = _make_ep(gwd, hq_point)
        finally:
            BS.build_spec = orig
        gw._cache["ep"] = ep
    ep = gw._cache["ep"]
    BSW._EP[repr(grown_world(gw))] = ep
    BSW._EP[repr(point_world(gw))] = ep           # only the robot (start yaw) is read from it for the point world
    return ep


def _make_ep(world, point):
    """as base_sweep._episode, on the (patched) grown scene.  The arms start at the hold pose of the POINT world, solved on the nominal scene (NOT the grown scene: the hold
    pose needs >= 5 mm clearance there, and the grown boards can take it away; sweep() sets the arm joints itself)."""
    import json
    from world_model.v2.nero import config as C
    from world_model.v2.nero.contents import nyu_hold as NH, envelope as E
    try:
        hq = {s: np.asarray(q, float) for s, q in NH.hold_pose(point).items()}
    except NH.GraspUnreachable:
        cap = json.loads(E.CAP_FILE.read_text())["pot"]["q"]["W0_liftoff"]
        hq = {s: cap[s] for s in C.SIDES}
    ep = SM.make_ep(world, hold_q=hq)
    mujoco.mj_forward(ep.m, ep.d)
    return ep


# ------------------------------------------------------------------------------------------------------------------------------ the base_sweep calls
def world_default(task):
    raise NotImplementedError("the set backend has no default world: build a GeomWorld from a GeometrySet")


def supports(world):
    """POINT (midpoints): {"counter": dict(top, x, y), <goal>: dict(top, x, y, yaw, centre, half, ...)}, base_sweep.supports' format (scene.support_tops_behind of the point world)."""
    return BS.support_tops_behind(point_world(world))


def supports_bounds(world):
    """BOUNDS: {"counter": dict(top=(lo, hi), outer=hull_box, inner=inner_box, yaw=(lo, hi)), goal key: same}.  top = [cz_lo + sz_lo/2, cz_hi + sz_hi/2]."""
    out = {}
    for key, ent in (("counter", start_support_entity(world)), ("bookcase_l1" if BS.is_bookcase(world.base_world) else "counter2", goal_entity(world))):
        b = field_bounds(world, ent)
        out[key] = dict(entity=ent, top=(b["cz"][0] + b["sz"][0] / 2, b["cz"][1] + b["sz"][1] / 2), outer=hull_box(world, ent), inner=inner_box(world, ent), yaw=b["yaw"])
    return out


def start_pose(world):
    """MODEL (the robot, not the set): (x, y, yaw) of the base rotation centre at the start."""
    c, _ = BS.base_geometry()
    ep = _episode(world)
    return (float(c[0]), float(c[1]), float(SW.SwerveBase(ep.m, ep.d)._yaw0))


def levels():
    return BSW.levels()


def hold_q(world):
    """claw hold pose of the carry at the POINT world (crate at its midpoint size)."""
    return BSW.hold_q(point_world(world))


def goal(world):
    _episode(world)
    return BSW.goal(point_world(world))


def object_box(world):
    """POINT: the carried crate at the start: dict(xy, yaw, half) (midpoint size)."""
    return BSW.object_box(point_world(world))


def required_end_pose(world, off_xy=(0.0, 0.0)):
    _episode(world)
    return BSW.required_end_pose(point_world(world), off_xy)


def place_pose_xy(world):
    return BSW.place_pose_xy(point_world(world))


def support_geo(world, goal_support):
    _episode(world)
    return BSW.support_geo(point_world(world), goal_support)


def obstacles(world, prefix="bookcase"):
    """the GROWN boards: world-frame AABB of the grown boxes (+ yaw_deg), base_sweep.obstacles' format."""
    _episode(world)
    return BSW.obstacles(grown_world(world), prefix)


def sweep(world, poses, q_hold=None, obj_off=(0.0, 0.0, 0.0), clearance_min=CLEARANCE_MIN, **kw):
    """base_sweep.sweep on the GROWN scene (crate at its upper size; arms at hold_q(world) of the point world unless q_hold is given).  M3: the load group's distances are reduced by
    load_margin(world) (the crate's position half-widths and its yaw swept at the half diagonal), so a pass means every member of the set clears by the same margin (MODEL).
    **kw: load_rides, q_per_pose, claw_frac (as base_sweep.sweep); a caller-given load_margin is ADDED to the set's."""
    _episode(world)
    qh = q_hold if q_hold is not None else hold_q(world)
    kw["load_margin"] = float(kw.get("load_margin", 0.0)) + load_margin(world)
    return BSW.sweep(grown_world(world), poses, q_hold=qh, obj_off=obj_off, clearance_min=clearance_min, **kw)


# ------------------------------------------------------------------------------------------------------------------------------ the bounds calls (M2 / M3, 11-20)
def start_support(world):
    """POINT: the start support (counter 1): dict(top, x, y), as base_sweep.start_support (read here so Rule 1's start landing has no second reader of the counter)."""
    return supports(world)["counter"]


def start_dest(world):
    """POINT: the carried crate's xy (MODEL: the crate's reference point is its centre)."""
    return np.asarray(object_box(world)["xy"], float)


def _turn(world):
    """the base heading change start -> route end (MODEL: scene.goal heading - the scene's start yaw)."""
    return float(goal(world)["heading"] - start_pose(world)[2])          # goal() registers the grown episode first (the robot yaw is read from it)


def _abs_rot_hw(hw, a):
    """world-axis half-widths of a box (hx, hy) turned rigidly by angle a: |R(a)| (hx, hy)."""
    c, s = abs(math.cos(a)), abs(math.sin(a))
    return (c * hw[0] + s * hw[1], s * hw[0] + c * hw[1])


def _sup_bounds(world, ent):
    b = field_bounds(world, ent)
    hw = lambda f: 0.5 * (b[f][1] - b[f][0])
    mid = lambda f: 0.5 * (b[f][0] + b[f][1])
    return dict(entity=ent, top=(b["cz"][0] + b["sz"][0] / 2, b["cz"][1] + b["sz"][1] / 2), centre=(mid("cx"), mid("cy")), centre_hw=(hw("cx"), hw("cy")),
                half_lo=(b["sx"][0] / 2, b["sy"][0] / 2), yaw=mid("yaw"), yaw_hw=hw("yaw"), z_roof=None)


def geo_bounds(world):
    """BOUNDS (the measured intervals) of what the closed-form rows read; same keys as base_sweep.geo_bounds.  Fails closed (GeometryMissing) on any missing field, and on a bookcase
    goal with no `bookcase_mid` board (the roof height has no other source)."""
    gw = world
    goal_key = "bookcase_l1" if BS.is_bookcase(gw.base_world) else "counter2"
    sup = {"counter": _sup_bounds(gw, start_support_entity(gw)), goal_key: _sup_bounds(gw, goal_entity(gw))}
    if goal_key == "bookcase_l1":
        mids = [n for n in gw.gs.entities if geom_of(gw, n) == "bookcase_mid"]
        if not mids:
            raise GeometryMissing("bookcase roof: no entity 'bookcase_mid' in the set (the compartment roof height has no other source)")
        b = field_bounds(gw, mids[0])
        sup[goal_key]["z_roof"] = (b["cz"][0] - b["sz"][1] / 2, b["cz"][1] - b["sz"][0] / 2)           # underside of the mid board: [cz_lo - sz_hi/2, cz_hi - sz_lo/2]
    cb = field_bounds(gw, carried_entity(gw))
    crate = dict(size_lo=(cb["sx"][0], cb["sy"][0], cb["sz"][0]), size_hi=(cb["sx"][1], cb["sy"][1], cb["sz"][1]),
                 pos_hw=(0.5 * (cb["cx"][1] - cb["cx"][0]), 0.5 * (cb["cy"][1] - cb["cy"][0])), z_hw=0.5 * (cb["cz"][1] - cb["cz"][0]), yaw=0.5 * (cb["yaw"][0] + cb["yaw"][1]), yaw_hw=0.5 * (cb["yaw"][1] - cb["yaw"][0]))
    return dict(supports=sup, crate=crate, tag="MEASURED set (max over n of the noise study, no safety factor); box is sampled, rows over it are proofs under MODEL")


def load_margin(world):
    """MODEL [m]: every member of the crate set lies within this distance of the GROWN crate (the upper-size crate at the midpoint pose): |(cx, cy, cz) half-widths| (translation) + the half
    diagonal of the upper size x the yaw half-width (a rotation by d about the centre moves a point by <= 2 sin(d/2) r <= d r).  The load group's distances shrink by at most this."""
    c = geo_bounds(world)["crate"]
    diag = 0.5 * math.hypot(c["size_hi"][0], c["size_hi"][1])                  # rotation is about z: the xy half diagonal
    return float(math.hypot(c["pos_hw"][0], c["pos_hw"][1], c["z_hw"]) + diag * c["yaw_hw"])


def _bounds_dict(b_sup, crate, e_pos, footprint_lo=None):
    return dict(sup_centre_hw=tuple(b_sup["centre_hw"]), sup_yaw_hw=float(b_sup["yaw_hw"]), sup_half_lo=tuple(b_sup["half_lo"]), obj_pos_hw=tuple(float(v) for v in e_pos),
                obj_yaw_hw=float(crate["yaw_hw"]), footprint_lo=tuple(footprint_lo if footprint_lo is not None else crate["size_lo"][:2]))


def support_geo_bounds(world, goal_support):
    """the `bounds` of stack/checks/support.support_row for the GOAL landing: the support's centre / yaw / lower size, the crate's lower footprint and yaw half-width, and the crate's
    position half-widths carried through the base turn (|R(turn)| hw: the route is exact, only where the crate starts is uncertain)."""
    gb = geo_bounds(world)
    return _bounds_dict(gb["supports"][goal_support], gb["crate"], _abs_rot_hw(gb["crate"]["pos_hw"], _turn(world)))


def start_geo(world):
    """the oriented START landing geo (counter 1 under the crate at its start pose) + bounds, for support_row (Rule 1's set_down:start).  Point values = the midpoints."""
    gb = geo_bounds(world)
    ob = object_box(world)
    c = gb["supports"]["counter"]
    fb = field_bounds(world, c["entity"])
    return dict(sup_yaw=float(c["yaw"]), sup_centre=tuple(c["centre"]), sup_half=(0.25 * (fb["sx"][0] + fb["sx"][1]), 0.25 * (fb["sy"][0] + fb["sy"][1])),
                obj_yaw=float(ob["yaw"]), footprint=(2 * ob["half"][0], 2 * ob["half"][1]), bounds=_bounds_dict(c, gb["crate"], gb["crate"]["pos_hw"]))
