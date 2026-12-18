"""backends/geom_world.py -- the SET backend of the base-route planner: base_sweep's calls, answered from a measured GeometrySet.  SIMULATION ONLY.  (M1, 11-20)

Same call signatures as backends/base_sweep.py (supports, goal, object_box, required_end_pose, support_geo, start_pose, levels, hold_q, compose, sweep, obstacles,
place_pose_xy), but the scene geometry comes from a `stack.geometry.GeometrySet` (one Interval per field per entity), never from the sim world.

`world` = a `GeomWorld`:
    gs          GeometrySet   the measured set (entities: the carried object, the start support, the goal support (the scene support flagged `goal: true`; none needed when it IS the start support), the other boards)
    task        str           task name (core/tasks.TASKS; required): its scene (envs/<task>/task.yaml `scene:`) names the start support, the goal support and the scene geoms; also builds the default base_world
    base_world  BoxWorld      NON-geometry facts only (contents, masses, friction, robot side).  Default = contents_specs.build_world(task) (the nominal,
                              not any drawn world).  Every GEOMETRY field of it (obj_xy, obj_yaw, box_outer, counter_centre, counter_half, c2_yaw,
                              c2_dxy) is OVERWRITTEN from the set, so the set backend never reads a true value.
    entity_geom dict          set entity name -> scene geom name; default = the entity's own name, except the role defaults below (and "pan_table" -> "pan_table_top").
Roles: carried = the carried object (crate, tray or pot: the pot as its bounding square, USER 2026-12-06; the mugs are task data, never entities); goal_support = the geom of the scene support
flagged `goal: true` (the mirror counter, or the start counter itself for the fixed tray / pot tasks); START SUPPORT = the geom of the scene support named
TaskDef.start_support: the kind=="support" entity without the goal_support role that maps to it (by name, or entity_geom), else the only such kind=="support" entity; ValueError when that is
ambiguous.  Fixed-base tasks (TaskDef.base == ""): the base-route calls (start_pose, hold_q of a moved base, sweep) are not defined and raise NotImplementedError; the support, bounds and goal queries are.

Values:
  POINT (planning)  the interval MIDPOINT of every field (ASSUMED planning point, USER default 11-20).  supports / goal / object_box / required_end_pose / support_geo /
                    hold_q / place_pose_xy answer at the point world.
  BOUNDS (rows)     the interval ends: *_bounds accessors; grown_boxes (outer, for collision rows), inner_boxes (shrunk, for support-landing rows).
  GROWN SCENE       compose(world) = the scene builders of backends/scenes/base_scene.py run on the point world with the crate at its UPPER size, then every board / counter geom is
                    replaced by ONE box that contains every member of its set: centre +- half-width, upper size, the yaw interval swept (the hull of the rotated boxes, in the
                    frame of the midpoint yaw).  If the robot clears the grown box by d it clears every member by at least d (MODEL; the set itself is `sampled` over the noise
                    study, max over n).  sweep() = base_sweep.sweep on that scene (its episode is registered in base_sweep._EP under the grown world).
Fail closed: a field without a reading (or with contradicting readings) raises stack.geometry.GeometryMissing; a prior is never used.  Strict compose (default) also
raises GeometryMissing when a collidable static box of the scene (counters, tables) has no entity in the set.  The robot's own start pose = the robot
model (MODEL: backends/scenes/base_scene.base_geometry + SwerveBase._yaw0), not the set.  No safety factor on the set half-width (USER default 11-20).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import mujoco

from world_model.v2.core.geometry import GeometryMissing, GeometryDegenerate, FIELDS, TOP   # noqa: F401  (GeometryMissing / GeometryDegenerate re-exported)
from world_model.v2.backends import base_sweep as BSW
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends import swerve_episode as SM
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.robots.nero_arm.clearance import CLEARANCE_MIN
from world_model.v2.robots.nero_arm.arm_track_card import travel_pair_margin as _arm_track_travel_pair_margin
ARM_TRACK_PAIR_MARGIN = _arm_track_travel_pair_margin()   # as base_sweep
from world_model.v2.robots.nero_arm.arm_track_card import final_pair_margin as _arm_track_final_pair_margin
ARM_TRACK_FINAL_PAIR_MARGIN = _arm_track_final_pair_margin()   # as base_sweep: the final-leg twin (read by the approach planner)
from world_model.v2.backends.scenes import pan as PS

_DEFAULT_GEOM = {"pan_table": "pan_table_top"}      # entity name -> scene geom name where they differ (the noise study's GEOM_OF)

# base-world fields that are GEOMETRY the set replaces, or hidden contents: never in a key (R4).  Everything else of the base world (task-structure flags, model constants) is.
GEOMETRY_FIELDS = ("obj_xy", "obj_yaw", "box_outer", "counter_centre", "counter_half", "c2_dxy", "c2_yaw",
                   "contents_xy", "contents_half", "contents_kg", "base_dpose")


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON-able: {type(o)}")


def _field_key(f):
    """the SET of one field (never the prior): [lo, hi] rounded 1e-9, or its status when it has no usable interval."""
    if f.status == "ok" and f.set is not None:
        return [round(float(f.set.lo), 9), round(float(f.set.hi), 9)]
    return {"status": str(f.status)}


def _geom_key(gw, name):
    """the scene geom the entity maps to (explicit entity_geom, role default or its own name), as a string; None for the carried crate."""
    try:
        g = geom_of(gw, name)
    except GeometryMissing:
        g = None
    return None if g is None else str(g)


def _base_non_geometry(bw):
    """the base world's fields that are neither geometry (GEOMETRY_FIELDS) nor a hidden contents value: task-structure flags and model constants (gravcomp, drop_eps ...)."""
    try:
        d = asdict(bw)
    except TypeError:
        d = dict(vars(bw))
    return {k: d[k] for k in sorted(d) if k not in GEOMETRY_FIELDS and not k.startswith("contents")}


@dataclass
class GeomWorld:
    gs: object
    task: str
    base_world: object = None
    entity_geom: dict = field(default_factory=dict)
    base_dpose: tuple = (0.0, 0.0, 0.0)             # MODEL: same meaning as scenes.Common.base_dpose (dx m, dy m, dyaw DEG of the base from the scene's start pose); part of the key
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)     # init=False: dataclasses.replace gives the new world its OWN cache

    def __post_init__(self):
        if self.base_world is None:
            from world_model.v2.backends import contents_specs as CS
            self.base_world = CS.build_world(self.task)
        self.base_dpose = tuple(float(v) for v in self.base_dpose)

    # ------------------------------------------------------------------------------------------------ key (M6, 11-20): the SET, never a true value
    def set_key_data(self) -> dict:
        """JSON-able, order-independent description of the SET (readings' intersection per field, roles, kind, entity_geom, base_dpose, the task-structure part of the base world).
        Never a prior, never a true value (the base world's geometry / contents fields are dropped, see _base_non_geometry)."""
        ents = []
        for name in sorted(self.gs.entities):
            e = self.gs.entities[name]
            ents.append(dict(name=name, kind=e.kind, roles=sorted(e.roles), geom=_geom_key(self, name), fields={f: _field_key(e.fields[f]) for f in (*FIELDS, TOP) if f in e.fields}))
        return dict(task=self.task, entities=ents, base_dpose=[round(float(v), 9) for v in self.base_dpose], base=_base_non_geometry(self.base_world))

    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.set_key_data(), sort_keys=True, default=_jsonable).encode()).hexdigest()[:20]

    def __repr__(self) -> str:
        """content-based (every repr()-keyed cache: rule1 get_ctx, base_sweep._EP): two sets -> two reprs, the same set -> the same repr, no address aliasing."""
        return f"GeomWorld(key={self.key()})"

    def point(self):
        """the point (midpoint) sim world, base_dpose applied (cached)."""
        return point_world(self)


# ------------------------------------------------------------------------------------------------------------------------------ roles
def _role(gw, role):
    es = gw.gs.entities_with_role(role)
    if len(es) != 1:
        raise GeometryMissing(f"role {role!r}: need exactly one entity in the set, have {[e.name for e in es]}")
    return es[0].name


def _guard(f):
    """fail loud (11-21): every public backend call takes the GeomWorld (check path); a point world / BoxWorld here is a records/physics call that must use the truth backend (backends/base_sweep)."""
    import functools

    @functools.wraps(f)
    def g(world, *a, **kw):
        if not isinstance(world, GeomWorld):
            raise TypeError(f"set backend called with a point world {type(world).__name__}: pass the GeomWorld (check path) or the truth backend (records/physics)")
        return f(world, *a, **kw)
    return g


def carried_entity(gw):
    return _role(gw, "carried")


def _td(gw):
    from world_model.v2.core import tasks as TK
    return TK.task(gw.task)


def scene(gw):
    """the task's scene (core/worlds/base_scene.scene_of dict)."""
    return BS.scene_of(gw.task)


def goal_support_def(gw):
    """the scene support flagged `goal: true` (support dict: name, type, geom, ...); ValueError unless exactly one."""
    g = [s for s in scene(gw)["supports"] if s.get("goal")]
    if len(g) != 1:
        raise ValueError(f"task {gw.task!r}: the scene needs exactly one support flagged goal: true, has {[s['name'] for s in g]}")
    return g[0]


def goal_key(gw):
    """the name of the goal support (the key of supports() / geo_bounds())."""
    return goal_support_def(gw)["name"]


def start_key(gw):
    """the name of the start support (TaskDef.start_support)."""
    return _td(gw).start_support


def start_geom_name(gw):
    """the scene geom of the start support."""
    g = [s["geom"] for s in scene(gw)["supports"] if s["name"] == start_key(gw)]
    if len(g) != 1:
        raise ValueError(f"task {gw.task!r}: start support {start_key(gw)!r} is not a support of its scene")
    return g[0]


def goal_is_start(gw):
    """True when the goal support IS the start support (the fixed tray / pot tasks move the object on the same counter): the set needs no goal_support entity."""
    return goal_key(gw) == start_key(gw)


def is_fixed(gw):
    """a fixed-base task (TaskDef.base == '')."""
    return not _td(gw).base


def goal_entity(gw):
    if goal_is_start(gw) and len(gw.gs.entities_with_role("goal_support")) != 1:
        return start_support_entity(gw)
    return _role(gw, "goal_support")


def goal_geom_name(gw):
    return goal_support_def(gw)["geom"]


def start_support_entity(gw):
    """START SUPPORT: the entity with the role "start_support" (exactly one); with no such entity the legacy rule: the kind=='support' entity that is not the goal support and maps to the
    start geom of the scene (start_geom_name); else the only such entity."""
    roled = gw.gs.entities_with_role("start_support")
    if len(roled) == 1:
        return roled[0].name
    if len(roled) > 1:
        raise GeometryMissing(f"role 'start_support': need exactly one entity in the set, have {[e.name for e in roled]}")
    goal = None if goal_is_start(gw) else goal_entity(gw)
    cands = [e.name for e in gw.gs.entities.values() if e.kind == "support" and e.name != goal]
    named = [n for n in cands if geom_of(gw, n) == start_geom_name(gw)]
    if len(named) == 1:
        return named[0]
    if len(cands) == 1:
        return cands[0]
    raise ValueError(f"start support is ambiguous: candidates {cands} (name one {start_geom_name(gw)!r} or pass entity_geom)")


class BindingMismatch(GeometryMissing):
    """BINDING error (USER 11-22 'Both'): the sim start-support fields must come from the entity bound to the start support's sim geom (start_geom_name).  Raised when no non-carried entity (or more
    than one) is bound to it, or when the start_support role sits on a different entity.  Structured: role, entity (the role's entity or None), bound_geom (its geom), expected_geom, counter_entities."""

    def __init__(self, why, role="start_support", entity=None, bound_geom=None, expected_geom=None, counter_entities=()):
        super().__init__(why)
        self.role, self.entity, self.bound_geom, self.expected_geom = role, entity, bound_geom, expected_geom
        self.counter_entities = list(counter_entities)

    def refusal_item(self):
        """one binder-style refusal item (kind 'support_mismatch') for the proposer's 'binding' rejection."""
        return dict(refusal="support_mismatch", role=self.role, entity=self.entity, bound_geom=self.bound_geom, expected_geom=self.expected_geom, counter_entities=list(self.counter_entities))


def counter_entity(gw):
    """the entity whose readings fill the sim start-support (counter) fields: the non-carried entity bound (geom_of) to the start support's sim geom.  BindingMismatch unless exactly one is, and
    unless the start_support role (or, with no such role, start_support_entity's fallback choice) is that entity."""
    sg = start_geom_name(gw)
    bound = [n for n, e in gw.gs.entities.items() if "carried" not in e.roles and geom_of(gw, n) == sg]
    try:
        role_ent = start_support_entity(gw)
    except ValueError:
        role_ent = None
    roled = gw.gs.entities_with_role("start_support")
    if len(bound) != 1:
        raise BindingMismatch(f"binding: {len(bound)} non-carried entities are bound to the sim geom {sg!r}: {bound} (need exactly one; start_support entity {role_ent!r} bound to {geom_of(gw, role_ent) if role_ent else None!r})",
                              entity=role_ent, bound_geom=geom_of(gw, role_ent) if role_ent else None, expected_geom=sg, counter_entities=bound)
    if role_ent is not None and role_ent != bound[0] and (roled or role_ent):
        raise BindingMismatch(f"binding: role 'start_support' is on entity {role_ent!r} (bound to {geom_of(gw, role_ent)!r}) but the entity bound to the sim geom {sg!r} is {bound[0]!r}",
                              entity=role_ent, bound_geom=geom_of(gw, role_ent), expected_geom=sg, counter_entities=bound)
    return bound[0]


def geom_of(gw, name):
    if name in gw.entity_geom:
        return gw.entity_geom[name]
    e = gw.gs.entities[name]
    if "carried" in e.roles:
        return None
    if "goal_support" in e.roles:
        return goal_geom_name(gw)
    if "start_support" in e.roles:
        return start_geom_name(gw)
    return _DEFAULT_GEOM.get(name, name)


# ------------------------------------------------------------------------------------------------------------------------------ intervals
def field_bounds(gw, entity):
    """{field: (lo, hi)} of every field of `entity` (GeometryMissing if any has no reading)."""
    h = gw.gs.box_hull(entity)
    return {f: (float(iv.lo), float(iv.hi)) for f, iv in h.items()}


def _mid(gw, entity):
    return {f: 0.5 * (lo + hi) for f, (lo, hi) in field_bounds(gw, entity).items()}


def top_range(gw, entity):
    """(lo, hi) [m, world z] of the entity's top plane: cz + sz/2 over the box of the fields, cut to the measured top (geometry.TOP) when there is one.  Both ranges hold the true top, so their
    intersection does; cz and sz come from the same top reading, so the first range alone counts its error twice.  GeometryMissing when the two do not meet."""
    b = field_bounds(gw, entity)
    lo, hi = b["cz"][0] + b["sz"][0] / 2, b["cz"][1] + b["sz"][1] / 2
    t = gw.gs.top(entity)
    if t is not None:
        lo, hi = max(lo, float(t.lo)), min(hi, float(t.hi))
        if lo > hi:
            raise GeometryMissing(f"{entity}: the measured top [{t.lo:.4f}, {t.hi:.4f}] m does not meet centre + half height; the readings contradict (fail closed)")
    return lo, hi


def _ext(a, b, dy):
    """max over |d| <= dy of (|cos d| a + |sin d| b) and of (|sin d| a + |cos d| b): the half extents of a rectangle (half sizes a, b) turned by up to dy."""
    def one(p, q):
        ds = math.atan2(q, p)
        return math.hypot(p, q) if dy >= ds else p * math.cos(dy) + q * math.sin(dy)
    return one(a, b), one(b, a)


def hull_box(gw, entity, upper_size=True):
    """ONE oriented box containing every member of the entity's set.  -> dict(centre (x, y, z), half (hx, hy, hz), yaw): frame = the midpoint yaw; xy half extents =
    |R(-yaw)| (centre half-widths) + the swept rectangle of the UPPER sizes over the yaw interval; z = [cz_lo - sz_hi/2, the highest top (top_range)].  upper_size=False uses the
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
    zlo, zhi = b["cz"][0] - sz[2] / 2, (top_range(gw, entity)[1] if upper_size else b["cz"][1] + sz[2] / 2)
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


@_guard
def grown_boxes(world):
    """{entity: hull_box} of every non-carried entity of the set (the boxes compose() writes into the scene)."""
    gw = world
    car = carried_entity(gw)
    out = {n: hull_box(gw, n) for n in gw.gs.entities if n != car}
    ce = counter_entity(gw)
    if ce in out:
        out[ce] = _cap_top(out[ce], start_top_cap(gw), ce)
    return out


class GrownSceneInconsistent(RuntimeError):
    """the grown scene is not physically consistent: a capped start support has no height left, or the grown-scene settle moves the robot (SETTLE_MOVE_MAX_M)."""


def start_top_cap(gw):
    """MODEL (USER 11-23 "Fix scene + guard"): the carried object rests on its start support, so no member's start-support top lies above the object's underside.  The highest
    underside over the set = cz_hi - sz_lo/2 of the carried entity [m, world z].  The grown start support's top is capped at it: sound under this contact model; it narrows the
    support's top range only (its xy hull and its bottom are unchanged)."""
    b = field_bounds(gw, carried_entity(gw))
    return float(b["cz"][1] - b["sz"][0] / 2)


def _cap_top(hb, cap, name):
    zc, hz = float(hb["centre"][2]), float(hb["half"][2])
    zlo, zhi = zc - hz, min(zc + hz, cap)
    if zhi <= zlo:
        raise GrownSceneInconsistent(f"start support {name!r}: its lowest possible bottom ({zlo:.4f} m) is at or above the carried object's highest underside ({cap:.4f} m); the set is "
                                     "inconsistent with the object resting on it")
    return dict(hb, centre=(hb["centre"][0], hb["centre"][1], 0.5 * (zlo + zhi)), half=(hb["half"][0], hb["half"][1], 0.5 * (zhi - zlo)), top_cap=cap)


@_guard
def inner_boxes(world):
    car = carried_entity(world)
    return {n: inner_box(world, n) for n in world.gs.entities if n != car}


@_guard
def crate_upper(world):
    """the carried crate at its upper size: dict(centre xy, half (hx, hy, hz), yaw swept hull) = hull_box of the carried entity."""
    return hull_box(world, carried_entity(world))


@_guard
def object_box_bounds(world):
    """bounds of the carried crate: {field: (lo, hi)} (xy, yaw, sizes)."""
    return field_bounds(world, carried_entity(world))


# ------------------------------------------------------------------------------------------------------------------------------ the point / grown sim worlds
def _goal_kw(gw, obj_xy, box_outer, counter_centre, counter_half):
    """the sim-world fields that place the GOAL support, by the type of the scene's goal support (counter 2 = mirror_counter: c2_dxy; the start counter itself: none) for a crate at obj_xy with outer size box_outer: the scene builders place them RELATIVE to the crate / counter, so a member world with the crate
    elsewhere needs these recomputed to keep the goal support where the set puts it."""
    kw = {}
    typ = goal_support_def(gw)["type"]
    if goal_is_start(gw):                                          # the goal is the start support: its fields are the counter fields
        return kw
    g = _mid(gw, goal_entity(gw))
    if typ == "mirror_counter":
        cc = BS.mirror(np.asarray(counter_centre[:2]), BS.mirror_centre())
        kw["c2_dxy"] = (float(g["cx"] - cc[0]), float(g["cy"] - cc[1]))
        if gw.base_world.support_asset:
            kw["c2_yaw"] = float(g["yaw"])
    else:
        raise NotImplementedError(f"goal support type {typ!r}: no set-world field mapping")
    return kw


def _sim_world(gw, grown=False):
    key = ("world", grown)
    if key in gw._cache:
        return gw._cache[key]
    base = gw.base_world
    car = carried_entity(gw)
    m = _mid(gw, car)
    ob = (field_bounds(gw, car)["sx"][1], field_bounds(gw, car)["sy"][1], field_bounds(gw, car)["sz"][1]) if grown else (m["sx"], m["sy"], m["sz"])
    ob = tuple(float(v) for v in ob)
    kw = dict(obj_xy=(m["cx"], m["cy"]), obj_yaw=float(m["yaw"]), base_dpose=tuple(gw.base_dpose))
    if hasattr(base, "box_outer"):                                 # MODEL: a crate world takes the measured outer size; the tray and the pot are the task's fixed object model (not drawn, USER 2026-12-06): the measured size only enters the hulls and margins
        kw["box_outer"] = ob
    c = _mid(gw, counter_entity(gw))
    kw["counter_centre"] = (c["cx"], c["cy"], c["cz"])
    kw["counter_half"] = (c["sx"] / 2, c["sy"] / 2, c["sz"] / 2)
    if base.support_asset and not base.support_top:                # MODEL: a furniture stand is what the cameras measure, one solid block floor to top (the space under it counts as blocked)
        kw["support_block"] = True                                 # (a shelf, support_top > 0: the entity is board 2 and the asset's other boxes are placed from it, _grow_parts; never one block)
    kw.update(_goal_kw(gw, kw["obj_xy"], ob, kw["counter_centre"], kw["counter_half"]))
    if grown:                                                      # USER 11-23: the grown crate rests on the grown (capped) counter top, so the grown scene starts without overlap
        hb = grown_boxes(gw)[counter_entity(gw)]
        top = float(hb["centre"][2] + hb["half"][2])
        kw["counter_centre"] = (c["cx"], c["cy"], top - c["sz"] / 2)
    w = replace(base, **kw)
    gw._cache[key] = w
    return w


@_guard
def point_world(world):
    """the sim-world dataclass at the planning point (midpoints, crate at its midpoint size)."""
    return _sim_world(world, False)


@_guard
def grown_world(world):
    """the sim-world dataclass the grown scene is built from (midpoints, crate at its UPPER size)."""
    return _sim_world(world, True)


# ------------------------------------------------------------------------------------------------------------------------------ the grown scene
def _pi_cover(rows):
    """MODEL (asset file): the asset is nearly but not exactly symmetric under a turn of pi about board 2's centre (posts off by up to ~2 mm), and the cameras fix the shelf's yaw only mod pi/2, so the
    front direction is taken from the scene (ref) and not measured.  A part box placed for the front direction `ref` must also contain the parts of the shelf turned by pi: each part k turned by pi
    (centre -o_k, same half sizes) goes to the box of the part j with the same height whose centre is nearest, and that box grows to contain it.
    -> {part name: (extra half x, extra half y, extra half z, |o| x, |o| y)}: the extra half sizes that contain the turned partner (0 for a self-partner) and the larger |offset| of the pair (for the yaw lever)."""
    parts = rows[1:]
    out = {n: [0.0, 0.0, 0.0, abs(o[0]), abs(o[1])] for n, _, o in parts}
    for n, half, off in parts:
        cands = [(abs(-off[0] - o2[0]) + abs(-off[1] - o2[1]), n2, h2, o2) for n2, h2, o2 in parts if abs(o2[2] - off[2]) < 1e-3]
        if not cands:                                           # no part at this height (a non-finite height, or a part list without it): the turned partner is unknown, the box cannot be grown to contain it
            raise GeometryMissing(f"geom_world._pi_cover: part {n!r} (height offset {off[2]!r}) has no same-height partner among the shelf parts {[q[0] for q in parts]}: the pi cover cannot be built")
        _, n2, h2, o2 = min(cands)
        e = out[n2]
        e[0] = max(e[0], abs(-off[0] - o2[0]) + half[0] - h2[0])
        e[1] = max(e[1], abs(-off[1] - o2[1]) + half[1] - h2[1])
        e[2] = max(e[2], abs(o2[2] - off[2]) + half[2] - h2[2])
        e[3], e[4] = max(e[3], abs(off[0])), max(e[4], abs(off[1]))
    return {n: (max(0.0, e[0]), max(0.0, e[1]), max(0.0, e[2]), e[3], e[4]) for n, e in out.items()}


def _grow_parts(gw, name, hb, gname, g_yaw_point):
    """MODEL (shelf, support_top > 0): the asset's other boxes (the boards above and below, the slabs, the posts: molmo_asset.furniture) of the piece whose board 2 is the entity `name`, placed from
    the MEASURED board 2 and grown so that every member world's part lies inside its box.  -> {part geom name: dict(centre, half, yaw)}.
    The shelf turns about board 2's centre (its xy centre is the shelf's, geom_probe_run.board_model).  Frame F = (point-world front direction: 0 or pi) + the midpoint measured yaw.  Member worlds: board
    centre c = mid +- (hcx, hcy), top T in top_range, yaw psi in the measured interval (half-width dy).  A part with offset o (frame F, from board 2's centre) and half sizes h lies at c + R(psi) o, so in F
    its centre moves by at most |R(-psi)|(hcx, hcy) + (|ox| (1 - cos dy) + |oy| sin dy, |oy| (1 - cos dy) + |ox| sin dy), and its own turn by dy widens its half sizes (_ext).  z: the part's range
    follows T (hb's top, capped at the crate's underside like board 2's own box).  Each box also contains the part of the shelf turned by pi that lands on it (_pi_cover), so a wrong front direction
    (which the cameras cannot tell, the yaw is known mod pi/2) is still contained.  Containing, not tight; only the (hcx, hcy, T, yaw) readings enter, the offsets and sizes are the asset's."""
    from world_model.v2.backends.scenes import molmo_asset as MA
    base = gw.base_world
    rows = MA.furniture(base.support_asset, base.support_top)
    b = field_bounds(gw, name)
    hcx, hcy = 0.5 * (b["cx"][1] - b["cx"][0]), 0.5 * (b["cy"][1] - b["cy"][0])
    psi, dy = 0.5 * (b["yaw"][0] + b["yaw"][1]), 0.5 * (b["yaw"][1] - b["yaw"][0])
    ref = math.pi * round(g_yaw_point / math.pi)                    # the point world's front direction: 0 (start shelf) or pi (goal shelf, mirrored)
    yaw = ref + psi
    c, s_ = math.cos(yaw), math.sin(yaw)
    cm, sm = math.cos(psi), math.sin(psi)
    ux, uy = abs(cm) * hcx + abs(sm) * hcy, abs(sm) * hcx + abs(cm) * hcy
    t_lo, t_hi = top_range(gw, name)
    if "top_cap" in hb:
        t_hi = min(t_hi, hb["top_cap"])
    hz_board = rows[0][1][2]
    cx0, cy0 = hb["centre"][0], hb["centre"][1]
    out = {}
    cover = _pi_cover(rows)
    for pname, half, off in rows[1:]:
        xa, ya, za, ox, oy = cover[pname]
        half = (half[0] + xa, half[1] + ya, half[2] + za)
        ex, ey = _ext(half[0], half[1], dy)
        dx = ox * (1 - math.cos(dy)) + oy * math.sin(dy)
        dyy = oy * (1 - math.cos(dy)) + ox * math.sin(dy)
        z_lo = t_lo - hz_board + off[2] - half[2]
        z_hi = t_hi - hz_board + off[2] + half[2]
        out[f"{gname}_{pname}"] = dict(centre=(cx0 + c * off[0] - s_ * off[1], cy0 + s_ * off[0] + c * off[1], 0.5 * (z_lo + z_hi)), half=(ex + ux + dx, ey + uy + dyy, 0.5 * (z_hi - z_lo)), yaw=yaw)
    return out


def _is_board(gw):
    return bool(gw.base_world.support_asset) and float(gw.base_world.support_top or 0.0) > 0.0


def _board_geoms(gw):
    """the sim geoms that are board 2 of a shelf (geom_probe_run.shelf_boards of the task): only their entities get the asset's other boxes; every other entity is a plain box."""
    if not _is_board(gw):
        return frozenset()
    from world_model.v2.backends import geom_probe_run as GPR
    return frozenset(GPR.shelf_boards(gw.task))


def _apply_grown(spec, gw, strict=True):
    boxes = grown_boxes(gw)
    geoms = {g.name: g for g in spec.worldbody.geoms}
    covered = set()
    for name, hb in boxes.items():
        gname = geom_of(gw, name)
        if gname is None or gname not in geoms:
            continue
        g = geoms[gname]
        parts = {}
        if gname in _board_geoms(gw):                              # read the point world's front direction BEFORE the box is overwritten
            q = g.quat
            parts = _grow_parts(gw, name, hb, gname, 2 * math.atan2(q[3], q[0]))
        yaw = hb["yaw"]
        g.pos = [float(v) for v in hb["centre"]]
        g.size = [float(v) for v in hb["half"]]
        g.quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        covered.add(gname)
        for pn, pb in parts.items():
            if pn not in geoms:
                raise GeometryMissing(f"shelf part {pn!r} is not in the scene (the asset's boxes and the scene differ)")
            pg = geoms[pn]
            pg.pos = [float(v) for v in pb["centre"]]
            pg.size = [float(v) for v in pb["half"]]
            pg.quat = [math.cos(pb["yaw"] / 2), 0.0, 0.0, math.sin(pb["yaw"] / 2)]
            covered.add(pn)
    if strict:
        need = [n for n, g in geoms.items() if g.type == mujoco.mjtGeom.mjGEOM_BOX and (g.contype or g.conaffinity) and n and n != "floor"]
        miss = sorted(set(need) - covered)
        if miss:
            raise GeometryMissing(f"scene geoms with no entity in the set (strict compose): {miss}")
    return spec


def _grown_spec(gw, strict=True, **kw):
    return _apply_grown(BS.build_spec(grown_world(gw), **dict(BS.build_kw(gw.task), **kw)), gw, strict)


@_guard
def compose(world, strict=True, **kw):
    """the GROWN compiled scene (see module doc).  strict: refuse when a collidable static box has no entity in the set."""
    return PS.apply_sim_defaults(_grown_spec(world, strict, **kw).compile())


@_guard
def uncovered_geoms(world):
    """scene geoms (collidable static boxes) that no entity of the set covers; compose(strict=True) raises when this is not empty."""
    spec = BS.build_spec(grown_world(world), **BS.build_kw(world.task))
    cov = {geom_of(world, n) for n in world.gs.entities}
    bg = _board_geoms(world) & cov
    if bg:                                                         # the asset's other boxes of a covered shelf are placed from its board 2 (_grow_parts)
        cov |= {g.name for g in spec.worldbody.geoms if g.name and any(g.name.startswith(f"{c}_part") for c in bg)}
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
            spec = orig(world, **dict(BS.build_kw(gw.task), **kw) if world == gwd else kw)
            return _apply_grown(spec, gw, True) if world == gwd else spec          # other worlds (e.g. nyu_hold's solver fingerprint) stay untouched
        BS.build_spec = patched
        try:
            ep = _make_ep(gwd, hq_point, gw.task)
        finally:
            BS.build_spec = orig
        _settle_guard(gw, ep)
        gw._cache["ep"] = ep
    ep = gw._cache["ep"]
    BSW._EP[repr(grown_world(gw))] = ep
    BSW._EP[repr(point_world(gw))] = ep           # only the robot (start yaw) is read from it for the point world
    return ep


def grown_scene_world(gw):
    """the GROWN sim world (grown_world(gw)) with its episode built and registered in base_sweep._EP: the world a planner passes to base_sweep.sweep / hpp_problem (scene_world) to measure against the set-covering
    scene (every member of the measured set lies inside the grown boxes; the crate pose / size spread beyond the grown crate is load_margin)."""
    _episode(gw)
    return grown_world(gw)


SETTLE_MOVE_MAX_M = 1e-3     # ASSUMED (USER 11-23 "Fix scene + guard"): the grown-scene settle may move the robot's steer pivots by at most this much relative to the nominal scene's settle


def _pivots(ep):
    return np.array([ep.d.xanchor[ep.m.joint(f"{n}_steer").id] for n in SW.MODULES], float)


def _settle_guard(gw, ep):
    """(swerve-base tasks) refuse (GrownSceneInconsistent) when the grown-scene settle moved the robot: its steer pivots differ from those of the nominal scene's settle (same base_dpose) by more than
    SETTLE_MOVE_MAX_M.  A moved robot makes start_pose (yaw read from the pivots) and sweep (starts from the settled qpos) wrong; the message names the deepest robot-vs-scene
    penetrations at the settle start."""
    ref = BSW._episode(replace(gw.base_world, base_dpose=tuple(float(v) for v in gw.base_dpose)))
    if is_fixed(gw):                                               # no swerve base: no steer pivots to compare
        return
    mv = float(np.max(np.linalg.norm(_pivots(ep) - _pivots(ref), axis=1)))
    if mv <= SETTLE_MOVE_MAX_M:
        return
    m = ep.m
    d0 = mujoco.MjData(m)
    mujoco.mj_forward(m, d0)
    pen = []
    for c in d0.contact[:d0.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if c.dist < -1e-4 and (b1 == 0) != (b2 == 0):
            g_w, g_o = (c.geom1, c.geom2) if b1 == 0 else (c.geom2, c.geom1)
            pen.append((float(c.dist), m.geom(g_w).name, m.geom(g_o).name or m.body(m.geom_bodyid[g_o]).name))
    pen = sorted(set(pen))[:3]
    raise GrownSceneInconsistent(f"the grown-scene settle moves the robot by {mv * 1000:.1f} mm (> {SETTLE_MOVE_MAX_M * 1000:.0f} mm): the grown boxes overlap it at the settle start "
                                 f"(deepest: {', '.join(f'{a} vs {b} {d * 1000:.0f} mm' for d, a, b in pen) or 'none found'})")


_QW = {0: 7, 1: 4, 2: 1, 3: 1}     # qpos width per joint type (free, ball, slide, hinge)
_VW = {0: 6, 1: 3, 2: 1, 3: 1}


def _pinned_settle(m, d, seconds=1.0):
    """USER 11-23 "Pin robot in settle": as backends.scenes.contents.settle (same steps, same return: the displacement of `obj` [m]), with every joint of the robot (all bodies
    under the base's root) held at its start value, so only the objects come to rest.  Used only while the grown episode is built (the grown boxes may overlap the robot)."""
    from world_model.v2.backends.scenes import contents as SC0
    mujoco.mj_forward(m, d)
    root = m.body_rootid[m.body("base").id]
    rj = [j for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] == root]
    qa = np.concatenate([np.arange(m.jnt_qposadr[j], m.jnt_qposadr[j] + _QW[int(m.jnt_type[j])]) for j in rj]).astype(int)
    va = np.concatenate([np.arange(m.jnt_dofadr[j], m.jnt_dofadr[j] + _VW[int(m.jnt_type[j])]) for j in rj]).astype(int)
    q0 = d.qpos[qa].copy()
    b = m.body("obj").id
    p0 = d.xpos[b].copy()
    for _ in range(int(seconds / m.opt.timestep)):
        SC0.PS.step(m, d)
        d.qpos[qa] = q0
        d.qvel[va] = 0.0
    mujoco.mj_forward(m, d)
    return float(np.linalg.norm(d.xpos[b] - p0))


def _make_ep(world, point, task):
    """as base_sweep._episode, on the (patched) grown scene.  The arms start at the hold pose of the POINT world, solved on the nominal scene (NOT the grown scene: the hold
    pose needs >= 5 mm clearance there, and the grown boards can take it away; sweep() sets the arm joints itself)."""
    import json
    from world_model.v2.robots.nero_arm import config as C
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.backends.carry import envelope as E
    try:
        if tuple(getattr(point, "base_dpose", (0.0, 0.0, 0.0))) != (0.0, 0.0, 0.0):
            raise NH.GraspUnreachable("planning world with a moved base: the episode is only a geometry carrier")      # as base_sweep._episode: the hold of a moved base is solved by hold_q
        hq = {s: np.asarray(q, float) for s, q in NH.hold_pose(point).items()}
    except NH.GraspUnreachable:
        cap = json.loads(E.CAP_FILE.read_text())["pot"]["q"]["W0_liftoff"]
        hq = {s: cap[s] for s in C.SIDES}
    from world_model.v2.backends.scenes import contents as SC0
    orig_settle = SC0.settle
    SC0.settle = _pinned_settle                                    # the CarryEpisode built below settles through SC.settle (backends/carry/carry.py)
    try:
        ep = SM.make_ep(world, hold_q=hq, **BS.episode_kw(task))
    finally:
        SC0.settle = orig_settle
    mujoco.mj_forward(ep.m, ep.d)
    return ep


# ------------------------------------------------------------------------------------------------------------------------------ the base_sweep calls
def world_default(task):
    raise NotImplementedError("the set backend has no default world: build a GeomWorld from a GeometrySet")


@_guard
def supports(world):
    """POINT (midpoints): {"counter": dict(top, x, y), <goal>: dict(top, x, y, yaw, centre, half, ...)}, base_sweep.supports' format (scene.support_tops_behind of the point world)."""
    return BS.support_tops_behind(point_world(world), scene(world))


@_guard
def supports_bounds(world):
    """BOUNDS: {"counter": dict(top=(lo, hi), outer=hull_box, inner=inner_box, yaw=(lo, hi)), goal key: same}.  top = top_range."""
    out = {}
    for key, ent in ((start_key(world), counter_entity(world)), (goal_key(world), goal_entity(world))):
        b = field_bounds(world, ent)
        out[key] = dict(entity=ent, top=top_range(world, ent), outer=hull_box(world, ent), inner=inner_box(world, ent), yaw=b["yaw"])
    return out


@_guard
def start_pose(world):
    """MODEL (the robot, not the set): (x, y, yaw) of the base rotation centre at the start of `world` (its base_dpose added, as base_sweep.start_pose)."""
    _no_base(world)
    c, _ = BS.base_geometry()
    dx, dy, dyaw = (float(v) for v in world.base_dpose)
    w0 = replace(world, base_dpose=(0.0, 0.0, 0.0)) if (dx, dy, dyaw) != (0.0, 0.0, 0.0) else world       # as base_sweep.start_pose: the scene's own yaw, then the base_dpose
    ep = _episode(w0)
    return (float(c[0]) + dx, float(c[1]) + dy, float(SW.SwerveBase(ep.m, ep.d)._yaw0) + float(np.radians(dyaw)))


@_guard
def hold_q(world, grasp=None):
    """claw hold pose of the carry at the POINT world (crate at its midpoint size), grasp = None | GraspSpec | dict as base_sweep.hold_q; a world with a base_dpose is solved from that base pose
    (base_sweep.hold_q).  Planning at the midpoint = row kind E; the hold is re-checked on members() by hold_report."""
    return BSW.hold_q(point_world(world), grasp)


def require_positive_sizes(world):
    """a crate world (the point world has a drawn crate, box_outer): every size interval of the carried crate must have a lower bound > 0, else GeometryDegenerate (named, never a ValueError from the spec
    compile).  A lower bound <= 0 says the measurement does not bound the crate from below; clipping it to some positive minimum would invent a number and change the set, so the world is refused.
    Uses of a non-positive lower size that stay safe and are NOT refused here: a tray / pot world (no drawn crate: members() and size_vertices() use only the pose), inner_box (clips the half extent at 0),
    the support row's lower half / footprint (a half <= 0 gives a negative margin: the row fails closed), the grown scene (hull_box uses the UPPER size).  GeometryMissing when a size has no reading."""
    if not hasattr(point_world(world), "box_outer"):
        return
    b = field_bounds(world, carried_entity(world))
    bad = [(carried_entity(world), f, b[f][0], b[f][1]) for f in ("sx", "sy", "sz") if b[f][0] <= 0.0]
    if bad:
        raise GeometryDegenerate("; ".join(f"{e}.{f} in [{lo:.4f}, {hi:.4f}] m: lower bound <= 0 (the measurement does not bound the crate from below)" for e, f, lo, hi in bad), bad)


@_guard
def members(world):
    """the sim worlds an answer / a hold check must hold for (11 when no interval is degenerate): the planning point (midpoint size), the crate at its all-lower and all-upper size (at the
    midpoint pose), and the 8 POSE corners (cx, cy, yaw at +-half-width) at the upper size.  Counter and goal support stay where the set puts them (c2_dxy recomputed for the moved
    crate, _goal_kw).  ASSUMED member set (raised): cz has no sim-world field (the crate rests on the counter), its half-width is covered by load_margin / the grown scene, not here.
    The check over them is `sampled` (n = len), not a proof over the set."""
    pw = point_world(world)
    require_positive_sizes(world)                    # a lower size <= 0 would reach the spec compile (ValueError size 0 must be positive): a named refusal instead
    b = object_box_bounds(world)
    lo = tuple(float(b[f][0]) for f in ("sx", "sy", "sz"))
    hi = tuple(float(b[f][1]) for f in ("sx", "sy", "sz"))
    out, seen = [], set()

    def add(w):
        k = (tuple(float(v) for v in w.obj_xy), float(w.obj_yaw), tuple(float(v) for v in getattr(w, "box_outer", ())))
        if k not in seen:
            seen.add(k)
            out.append(w)

    def member(xy, yaw, size):
        return replace(pw, obj_xy=xy, obj_yaw=float(yaw), **(dict(box_outer=size) if hasattr(pw, "box_outer") else {}),         # tray / pot: the object model is fixed, only the pose varies
                       **_goal_kw(world, xy, size, pw.counter_centre, pw.counter_half))

    add(pw)
    for size in (lo, hi):
        add(member(pw.obj_xy, pw.obj_yaw, size))
    for sx, sy, sa in itertools.product((0, 1), repeat=3):
        add(member((float(b["cx"][sx]), float(b["cy"][sy])), b["yaw"][sa], hi))
    return out


@_guard
def hold_report(world, q=None, grasp=None, base_pose=None):
    """nyu_hold.hold_report over members(world): ok = every member has a hold; clear_min_m = the smallest hold / lift clearance over the members; pair / evidence = the binding member's.
    `q` is accepted for the call shape of the design and NOT used: each member re-solves its own hold (nyu_hold.hold_report has no q argument).  base_pose (dx m, dy m, dyaw deg from the nominal
    base) overrides world.base_dpose when given; without it the world's base_dpose is the base pose.  -> nyu_hold.hold_report's dict + guarantee = "sampled", n = len(members),
    worst_member (index), per_member [(ok, clear_min_m)]; q / margin_by_joint are the PLANNING POINT member's (index 0)."""
    from world_model.v2.backends.carry import nyu_hold as NH
    bp = tuple(float(v) for v in (base_pose if base_pose is not None else world.base_dpose))
    reps = []
    for mw in members(world):
        w0 = replace(mw, base_dpose=(0.0, 0.0, 0.0))
        reps.append(NH.hold_report(w0, grasp=grasp, base_pose=bp if bp != (0.0, 0.0, 0.0) else None))
    key = lambda r: (r["ok"], math.inf if r["clear_min_m"] is None else r["clear_min_m"])        # worst = a refusal first, then the smallest clearance
    wi = min(range(len(reps)), key=lambda i: key(reps[i]))
    out = dict(reps[wi])
    out["ok"] = bool(all(r["ok"] for r in reps))
    if out["ok"]:
        out["q"], out["margin_by_joint"] = reps[0]["q"], reps[0]["margin_by_joint"]
    out.update(guarantee="sampled", n=len(reps), worst_member=int(wi), per_member=[(bool(r["ok"]), r["clear_min_m"]) for r in reps])
    return out


def _no_base(world):
    if is_fixed(world):
        raise NotImplementedError(f"task {world.task!r} has a fixed base: the base-route calls (start_pose, required_end_pose, sweep, hold_q of a moved base) are not defined")


@_guard
def goal(world):
    """base task: base_sweep.goal at the point world (the route end, heading, place pose).  Fixed-base task: dict(goal_xy, support, base=False): the object start + the kind's goal offset
    (core/tasks.GOAL_DXY, as proposer/prompt._spec_fixed), on the scene's goal support."""
    if is_fixed(world):
        from world_model.v2.core import tasks as TK
        ox, oy = (float(v) for v in object_box(world)["xy"][:2])
        dx, dy = TK.GOAL_DXY[_td(world).kind]
        return dict(goal_xy=(ox + float(dx), oy + float(dy)), support=goal_key(world), base=False)
    _episode(world)
    return BSW.goal(point_world(world))


@_guard
def object_box(world):
    """POINT: the carried crate at the start: dict(xy, yaw, half) (midpoint size)."""
    return BSW.object_box(point_world(world))


@_guard
def required_end_pose(world, off_xy=(0.0, 0.0)):
    _no_base(world)
    _episode(world)
    return BSW.required_end_pose(point_world(world), off_xy)


@_guard
def place_pose_xy(world):
    return BSW.place_pose_xy(point_world(world))


def _support_geo_fixed(world, goal_support):
    """MODEL: the support row's geo of a FIXED-base task (no base turn): the goal support = the SET's oriented rectangle (midpoint centre / size / yaw of its entity, not the sim scene's axis-aligned
    point support) and the carried object's midpoint yaw; the row's `bounds` (support_geo_bounds) carry the half-widths."""
    sups = geo_bounds(world)["supports"]
    if goal_support not in sups:
        raise GeometryMissing(f"support_geo: goal support {goal_support!r} is not a support of the set (have {sorted(sups)})")
    sb = sups[goal_support]
    fb = field_bounds(world, sb["entity"])
    ob = object_box(world)
    return dict(sup_yaw=float(sb["yaw"]), sup_centre=tuple(float(v) for v in sb["centre"]), sup_half=(0.25 * (fb["sx"][0] + fb["sx"][1]), 0.25 * (fb["sy"][0] + fb["sy"][1])),
                obj_yaw=float((ob["yaw"] + np.pi) % (2 * np.pi) - np.pi),
                footprint=(2 * ob["half"][0], 2 * ob["half"][1]) if hasattr(point_world(world), "box_outer") else None)


@_guard
def support_geo(world, goal_support):
    if is_fixed(world):
        return _support_geo_fixed(world, goal_support)
    _episode(world)
    return BSW.support_geo(point_world(world), goal_support)


@_guard
def sweep(world, poses, q_hold=None, obj_off=(0.0, 0.0, 0.0), clearance_min=CLEARANCE_MIN, **kw):
    """base_sweep.sweep on the GROWN scene (crate at its upper size; arms at hold_q(world) of the point world unless q_hold is given).  M3: the load group's distances are reduced by
    load_margin(world) (the crate's position half-widths and its yaw swept at the half diagonal), so a pass means every member of the set clears by the same margin (MODEL).
    **kw: load_rides, q_per_pose, claw_frac (as base_sweep.sweep); a caller-given load_margin is ADDED to the set's."""
    _no_base(world)
    qh = q_hold if q_hold is not None else hold_q(world)         # raises nyu_hold.GraspUnreachable when the hold pose cannot be solved (the episode's capture arm pose is a geometry carrier only)
    _episode(world)
    kw["load_margin"] = float(kw.get("load_margin", 0.0)) + load_margin(world)
    return BSW.sweep(grown_world(world), poses, q_hold=qh, obj_off=obj_off, clearance_min=clearance_min, **kw)


# ------------------------------------------------------------------------------------------------------------------------------ the bounds calls (M2 / M3, 11-20)
@_guard
def start_support(world):
    """POINT: the start support (counter 1): dict(top, x, y), as base_sweep.start_support (read here so Rule 1's start landing has no second reader of the counter)."""
    return supports(world)[start_key(world)]


@_guard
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
    return dict(entity=ent, top=top_range(world, ent), centre=(mid("cx"), mid("cy")), centre_hw=(hw("cx"), hw("cy")),
                half_lo=(b["sx"][0] / 2, b["sy"][0] / 2), yaw=mid("yaw"), yaw_hw=hw("yaw"))


@_guard
def geo_bounds(world):
    """BOUNDS (the measured intervals) of what the closed-form rows read; same keys as base_sweep.geo_bounds.  Fails closed (GeometryMissing) on any missing field."""
    gw = world
    gk = goal_key(gw)
    sup = {start_key(gw): _sup_bounds(gw, counter_entity(gw)), gk: _sup_bounds(gw, goal_entity(gw))}
    cb = field_bounds(gw, carried_entity(gw))
    crate = dict(size_lo=(cb["sx"][0], cb["sy"][0], cb["sz"][0]), size_hi=(cb["sx"][1], cb["sy"][1], cb["sz"][1]),
                 pos_hw=(0.5 * (cb["cx"][1] - cb["cx"][0]), 0.5 * (cb["cy"][1] - cb["cy"][0])), z_hw=0.5 * (cb["cz"][1] - cb["cz"][0]), yaw=0.5 * (cb["yaw"][0] + cb["yaw"][1]), yaw_hw=0.5 * (cb["yaw"][1] - cb["yaw"][0]))
    return dict(supports=sup, crate=crate, tag="MEASURED set (max over n of the noise study, no safety factor); box is sampled, rows over it are proofs under MODEL")


def _geometry_hold(world):
    """the arms' pose of a GEOMETRY-ONLY episode: the world's fixed-tilt hold when it has one, else the captured lift-off pose (as geom_world._make_ep and base_sweep._episode): never raises GraspUnreachable."""
    import json
    from world_model.v2.robots.nero_arm import config as C
    from world_model.v2.backends.carry import nyu_hold as NH
    from world_model.v2.backends.carry import envelope as E
    try:
        return hold_q(world)
    except NH.GraspUnreachable:
        cap = json.loads(E.CAP_FILE.read_text())["pot"]["q"]["W0_liftoff"]
        return {s: cap[s] for s in C.SIDES}


@_guard
def map_error_m(world):
    """MODEL [m] (coordinator 12-15; "set half-width (map error), not drift"): how far the set's members can lie from the planning POINT scene the HPP problem is built on (compile.build_hpp: the set widths do
    NOT enter the HPP clearances): the largest Hausdorff growth of a static scene geom from the point scene to the GROWN scene (every grown vertex's distance to the point geom's hull; the grown geom contains the
    point one), and load_margin (the crate at its upper size / pose spread).  A scalar over all obstacles (the HPP export grows every obstacle by one number: conservative).  Geoms are matched by name."""
    from world_model.v2.robots.nero_arm import clearance as CL
    from world_model.v2.backends import swerve_episode as SM
    ep_g = _episode(world)
    ep_p = SM.make_ep(point_world(world), hold_q=_geometry_hold(world))          # static geoms only: the arms' hold pose is not read (a world with no fixed-tilt hold must not raise GraspUnreachable here)
    mg, dg, mp, dp = ep_g.m, ep_g.d, ep_p.m, ep_p.d
    by_name = {mp.geom(g).name: g for g in range(mp.ngeom) if mp.geom_bodyid[g] == 0 and mp.geom(g).name and (mp.geom_contype[g] | mp.geom_conaffinity[g])}
    worst = 0.0
    for g in range(mg.ngeom):
        nm = mg.geom(g).name
        if mg.geom_bodyid[g] != 0 or not nm or nm not in by_name or mg.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or not (mg.geom_contype[g] | mg.geom_conaffinity[g]):
            continue
        h = by_name[nm]
        Wg = CL._hull_pts(mg, g)[0] @ dg.geom_xmat[g].reshape(3, 3).T + dg.geom_xpos[g]
        Wp = CL._hull_pts(mp, h)[0] @ dp.geom_xmat[h].reshape(3, 3).T + dp.geom_xpos[h]
        worst = max(worst, max(float(CL._gjk(v[None, :], Wp)) for v in Wg))
    return float(max(worst, load_margin(world)))


@_guard
def load_margin(world):
    """MODEL [m]: every vertex of every member crate of the set lies within this distance of the GROWN crate (the upper-size crate at the midpoint pose and yaw, resting on the grown, capped start
    support).  Derivation (z): the grown crate's bottom is at most start_top_cap = cz_hi - sz_lo/2 (it rests on the capped counter top and grows upward only: _cap_top), a member's bottom is at
    least cz_lo - sz_hi/2, so a member vertex hangs at most (cz_hi - cz_lo) + (sz_hi - sz_lo)/2 = 2 cz_hw + sz_hw below it; its top is below the grown top (bottom + sz_hi) by construction.
    (xy): the centre moves by the (cx, cy) half-widths, every vertex of a smaller crate lies inside the upper rectangle, and a yaw offset d moves a point at radius r by 2 r sin(d/2) <= r d, r =
    the half diagonal of the upper size.  Total = |(cx_hw, cy_hw, 2 cz_hw + sz_hw)| + r yaw_hw (the translation parts are orthogonal and the rotation is in xy, so hypot(a + t, z) <= hypot(a, z) + t).
    The load group's distances shrink by at most this."""
    c = geo_bounds(world)["crate"]
    diag = 0.5 * math.hypot(c["size_hi"][0], c["size_hi"][1])                  # rotation is about z: the xy half diagonal
    z = 2.0 * c["z_hw"] + 0.5 * (c["size_hi"][2] - c["size_lo"][2])           # the grown crate's bottom is the highest member bottom: 2 cz_hw + sz_hw
    return float(math.hypot(c["pos_hw"][0], c["pos_hw"][1], z) + diag * c["yaw_hw"])


def _bounds_dict(b_sup, crate, e_pos, footprint_lo=None):
    return dict(sup_centre_hw=tuple(b_sup["centre_hw"]), sup_yaw_hw=float(b_sup["yaw_hw"]), sup_half_lo=tuple(b_sup["half_lo"]), obj_pos_hw=tuple(float(v) for v in e_pos),
                obj_yaw_hw=float(crate["yaw_hw"]), footprint_lo=tuple(footprint_lo if footprint_lo is not None else crate["size_lo"][:2]))


@_guard
def support_geo_bounds(world, goal_support):
    """the `bounds` of checks/support.support_row for the GOAL landing: the support's centre / yaw / lower size, the crate's lower footprint and yaw half-width, and the crate's
    position half-widths carried through the base turn (|R(turn)| hw: the route is exact, only where the crate starts is uncertain)."""
    gb = geo_bounds(world)
    turn = 0.0 if is_fixed(world) else _turn(world)               # a fixed-base task has no base turn: the crate lands where it started + the plan's displacement
    fp = None
    if is_fixed(world) and not hasattr(point_world(world), "box_outer"):       # MODEL, USER 2026-12-09 ("tray footprint approved"); USER 2026-12-06: a tray is the task's fixed object model, not drawn: its contact footprint is the model's (TaskDef.shape), not the measured size
        from world_model.v2.core.task_types import Rect
        sh = _td(world).shape
        if isinstance(sh, Rect):
            fp = (float(sh.lx), float(sh.ly))
    return _bounds_dict(gb["supports"][goal_support], gb["crate"], _abs_rot_hw(gb["crate"]["pos_hw"], turn), footprint_lo=fp)


@_guard
def start_geo(world):
    """the oriented START landing geo (counter 1 under the crate at its start pose) + bounds, for support_row (Rule 1's set_down:start).  Point values = the midpoints."""
    gb = geo_bounds(world)
    ob = object_box(world)
    c = gb["supports"][start_key(world)]
    fb = field_bounds(world, c["entity"])
    return dict(sup_yaw=float(c["yaw"]), sup_centre=tuple(c["centre"]), sup_half=(0.25 * (fb["sx"][0] + fb["sx"][1]), 0.25 * (fb["sy"][0] + fb["sy"][1])),
                obj_yaw=float(ob["yaw"]), footprint=(2 * ob["half"][0], 2 * ob["half"][1]), bounds=_bounds_dict(c, gb["crate"], gb["crate"]["pos_hw"]))
