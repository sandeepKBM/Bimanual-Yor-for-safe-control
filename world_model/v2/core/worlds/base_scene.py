"""core/worlds/base_scene.py -- physics-free constants and helpers of the two-table / bookcase contents scene on the swerve base (SIMULATION ONLY).

The scene is the contents scene (core/worlds/contents.py) with a SECOND table + counter BEHIND the robot: the 180-deg point mirror of the first one
about the rotation centre of the base, here about the mid-point of the base route (retreat RETREAT_M, turn 180 deg in place, advance ADVANCE_M), so
that at the end of the route the place pose of the tray relative to the robot equals the pick pose.  The bookcase variant (task box_bookcase)
replaces table 2 / counter 2.  The MjSpec builder, and the helpers that read the compiled swerve model (base_geometry, mirror_centre,
bookcase_geometry, place_pose_xy, support_tops_behind), are backends/scenes/base_scene.py.
"""
from __future__ import annotations

import functools

import numpy as np

from world_model.v2.core import tasks as _TK


# ---- the scene as data: TaskDef.scene (envs/<task>/task.yaml `scene:`; schema in core/task_load.py _scene).  Every number below is read from there (its tag and src are in the YAML).
def scene_of(task):
    """the `scene:` of a task (name or TaskDef) as dict(supports=[support dict], draws=[(name, Bound)], groups={group: names}); a support dict = its plain keys (name, type, geom,
    goal, of, levels) and its parameters, each a tuple of pairs ((v, ..), (tag, ..), (src, ..))."""
    td = _TK.task(task) if isinstance(task, str) else task
    d = dict(td.scene)
    return dict(supports=[dict(s) for s in d.get("supports", ())], draws=list(d.get("draws", ())), groups=dict(d.get("groups", ())))


def param(sup, name):
    """the value of parameter `name` of support dict `sup`."""
    if name not in sup:
        raise KeyError(f"support {sup.get('name')!r} ({sup.get('type')}): no parameter {name!r}; have {sorted(k for k, v in sup.items() if isinstance(v, tuple))}")
    return dict(sup[name])["v"]


def param_tag(sup, name):
    """(tag, src) of parameter `name` of support dict `sup`."""
    d = dict(sup[name])
    return d["tag"], d["src"]


def supports_of_type(scene, typ):
    return [s for s in scene["supports"] if s["type"] == typ]


def _all_scenes():
    return {n: scene_of(t) for n, t in sorted(_TK.TASKS.items()) if t.scene}


def _one(typ, what):
    """the single support of type `typ` shared by every task scene that has one (the module constants below are one value each): ValueError when two tasks disagree."""
    found = {n: s for n, sc in _all_scenes().items() for s in supports_of_type(sc, typ)}
    if not found:
        raise ValueError(f"no task scene has a {typ} support ({what})")
    first = next(iter(found.values()))
    bad = sorted(n for n, s in found.items() if s != first)
    if bad:
        raise ValueError(f"{what}: the {typ} supports of {bad} differ from {next(iter(found))}'s; a module constant needs one value (pass the scene explicitly)")
    return first


_M2 = _one("mirror_counter", "RETREAT_M / ADVANCE_M")
_BC = _one("shelf_unit", "BC_*")

# Base route pick -> place: the mid-point of the route is the mirror centre of counter 2 (support `counter2`: retreat_m, advance_m, tagged in the YAML).
RETREAT_M = param(_M2, "retreat_m")
ADVANCE_M = param(_M2, "advance_m")


def mirror(p_xy, centre):
    """180-deg point mirror about the rotation centre: robot-local position after the in-place turn."""
    return 2 * np.asarray(centre, float) - np.asarray(p_xy, float)


# ---- bookcase variant (a `shelf_unit` support: tasks box_bookcase, box_bookcase_v2).  Sizes: shelf_unit parameters of the YAML (tag + src there).
BC_INNER_W = param(_BC, "inner_w")      # m: inner width of the compartments (y)
BC_INNER_H = param(_BC, "inner_h")      # m: inner height of each level
BC_FLOOR_W = param(_BC, "floor_w")      # m: width (y) of the l1 floor board, centred; None = full inner width
BC_PLINTH_H = param(_BC, "plinth_h")    # m: the compartment floor board top is this far BELOW the counter top; the goal support is a BC_FLOOR_W wide plinth on it
BC_DEPTH = param(_BC, "depth")          # m: inner depth (x)
BC_T = param(_BC, "board_t")            # m: board / side / back thickness
BC_GAP_M = param(_BC, "gap_m")          # m: after the base route the box FRONT face stands this far in front of the opening plane (negative = INSIDE)
BC_INSERT_M = _TK.BOOKCASE_INSERT_M     # the arm's straight insert move: TaskDef.insert_m of box_bookcase (the one source)
BC_RETREAT_M = _TK.BOOKCASE_RETREAT_M    # derived from the TaskDef route (core/tasks.py: the one source)
BC_ADVANCE_M = sum(_TK.BOOKCASE_ADVANCE_SEGS_M)    # derived: the sum of the route segments after the 180 turn
BC_SUPPORT = _BC["name"]                # TaskDef.goal_support
BC_LEVELS = _BC.get("levels", 2)
BC_DIM_NAMES = dict(inner_w="BC_INNER_W", inner_h="BC_INNER_H", floor_w="BC_FLOOR_W", plinth_h="BC_PLINTH_H", depth="BC_DEPTH", gap_m="BC_GAP_M", insert_m="BC_INSERT_M")


def _goal_geoms():
    out = {}
    for n, sc in _all_scenes().items():
        for s in sc["supports"]:
            if s.get("goal"):
                if out.setdefault(s["name"], s["geom"]) != s["geom"]:
                    raise ValueError(f"task {n}: goal support {s['name']!r} has geom {s['geom']!r}, another task has {out[s['name']]!r}")
    return out


GOAL_GEOMS = _goal_geoms()      # goal_support name -> its MuJoCo geom (every support flagged `goal: true`)


def goal_geom(goal_support):
    return GOAL_GEOMS[goal_support]


# ---- the SIM entities of a task scene (what the binder and the probes name): the carried object, the contents scene's table plate, and the geoms the supports of the scene build.
CARRIED = "crate"                  # MODEL: the sim entity of the carried object = every geom of body `obj` (box, tray, pot; the pot's lid body too); perception/carry/geom_probe.entity_geoms
PAN_TABLE = "pan_table"            # MODEL: the contents scene's table plate (sim geom `pan_table_top`), present in every carry scene
_SHELF_UNIT_PARTS = ("l1_base", "plinth", "mid", "top", "side_left", "side_right", "back")      # MODEL: the other boards backends/scenes/base_scene._add_bookcase builds, named `<family>_<part>`


def _family(sup):
    """MODEL: the family prefix of a multi-geom support = the first '_' token of its own geom name (shelf_unit geom `bookcase_l1_floor` -> `bookcase`; _add_bookcase names its boards so)."""
    return sup["geom"].partition("_")[0]


def support_geom_names(sup):
    """the collidable named static geoms the scene builder makes for support `sup` (its own geom first): counter / wall_shelf = the one geom; mirror_counter = its geom + the table top
    under it (backends/scenes/base_scene._add_mirror_counter: `counter2` -> `table2_top`); shelf_unit = its boards (mid boards of a taller unit: `<family>_mid<j>`)."""
    t = sup["type"]
    if t == "mirror_counter":
        return (sup["geom"], sup["geom"].replace(sup["of"], "table") + "_top")       # the support it mirrors (`of`) names the counter part: `counter2` -> `table2`
    if t == "shelf_unit":
        f = _family(sup)
        mids = tuple(f"{f}_mid{j + 1}" for j in range(1, int(sup.get("levels", 2)) - 1))
        return (sup["geom"],) + tuple(f"{f}_{x}" for x in _SHELF_UNIT_PARTS[:3]) + mids + tuple(f"{f}_{x}" for x in _SHELF_UNIT_PARTS[3:])
    return (sup["geom"],)


def scene_entity_names(scene):
    """the sim entity names of `scene` (a scene_of dict): the carried object, the table plate and every support's geoms, in that order, no repeats."""
    out = [CARRIED, PAN_TABLE]
    for sup in scene["supports"]:
        out += [n for n in support_geom_names(sup) if n not in out]
    return tuple(out)


def all_entity_names():
    """the union of scene_entity_names over every registered task scene (first appearance order)."""
    out = []
    for sc in _all_scenes().values():
        out += [n for n in scene_entity_names(sc) if n not in out]
    return tuple(out)


def static_families():
    """{sim geom name: family key} of the multi-geom supports of every task scene (the boards of one shelf_unit are one rigid piece of furniture: one assembly); a geom not in it is its own family."""
    out = {}
    for sc in _all_scenes().values():
        for sup in sc["supports"]:
            if sup["type"] == "shelf_unit":
                out.update({n: _family(sup) for n in support_geom_names(sup)})
    return out


def _one_geom(role):
    """the geom of the support named by every task's `<role>_support` (the module constant needs one value): ValueError when two tasks disagree."""
    found = {}
    for n, t in sorted(_TK.TASKS.items()):
        name = getattr(t, role + "_support", "")
        for sup in scene_of(t)["supports"]:
            if name and sup["name"] == name:
                found.setdefault(sup["geom"], []).append(n)
    if len(found) != 1:
        raise ValueError(f"the {role} support geom differs between task scenes: {found}")
    return next(iter(found))


START_GEOM = _one_geom("start")        # the geom of the support every carry task starts on


def bc_dim(world, name, sup=None):
    """the bookcase dimension `name` (a key of BC_DIM_NAMES) of `world`: its own value in world.bc_dims when it has one, else the parameter `name` of the shelf_unit support `sup`
    (when given and it has it), else the module constant (read at call time)."""
    d = dict(getattr(world, "bc_dims", ()) or ())
    bad = [k for k in d if k not in BC_DIM_NAMES]
    if bad:
        raise KeyError(f"bc_dims: unknown name {bad}; have {sorted(BC_DIM_NAMES)}")
    if name in d:
        return d[name]
    if sup is not None and name in sup:
        return param(sup, name)
    return globals()[BC_DIM_NAMES[name]]


@functools.lru_cache(maxsize=None)
def _scene_for_flag(bookcase):
    cands = {n: sc for n, sc in _all_scenes().items() if _TK.TASKS[n].base and bool(dict(_TK.TASKS[n].world_kw).get("bookcase", False)) == bookcase}
    if not cands:
        raise ValueError(f"no table-behind task scene with bookcase={bookcase}")
    first_n = sorted(cands)[0]
    bad = sorted(n for n, sc in cands.items() if sc["supports"] != cands[first_n]["supports"])
    if bad:
        raise ValueError(f"scenes with bookcase={bookcase} differ ({bad} vs {first_n}); pass the scene explicitly")
    return cands[first_n]


def scene_of_world(world):
    """the scene (scene_of dict) of the arrangement a swerve-base world builds: the table-behind tasks' scene whose world_kw `bookcase` equals the world's flag."""
    return _scene_for_flag(bool(getattr(world, "bookcase", False)))


def is_bookcase(world):
    return bool(supports_of_type(scene_of_world(world), "shelf_unit"))
