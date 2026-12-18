"""core/worlds/base_scene.py -- physics-free constants and helpers of the two-table contents scene on the swerve base (SIMULATION ONLY).

The scene is the contents scene (core/worlds/contents.py) with a SECOND table + counter BEHIND the robot: the 180-deg point mirror of the first one
about the rotation centre of the base, here about the mid-point of the base route (retreat RETREAT_M, turn 180 deg in place, advance ADVANCE_M), so
that at the end of the route the place pose of the object relative to the robot equals the pick pose.  In a furniture scene (task box_stand) both
counters are MolmoSpaces pieces (support key `asset`).  The MjSpec builder, and the helpers that read the compiled swerve model (base_geometry, mirror_centre,
place_pose_xy, support_tops_behind), are backends/scenes/base_scene.py.
"""
from __future__ import annotations

import functools
import types

import numpy as np

from world_model.v2.core import task_load as _TL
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
    params = lambda s: {k: v for k, v in s.items() if k != "asset"}                                      # noqa: E731  (the numbers must agree; what the support is built from may differ)
    bad = sorted(n for n, s in found.items() if params(s) != params(first))
    if bad:
        raise ValueError(f"{what}: the {typ} supports of {bad} differ from {next(iter(found))}'s; a module constant needs one value (pass the scene explicitly)")
    return first


_M2 = _one("mirror_counter", "RETREAT_M / ADVANCE_M")

# Base route pick -> place: the mid-point of the route is the mirror centre of counter 2 (support `counter2`: retreat_m, advance_m, tagged in the YAML).
RETREAT_M = param(_M2, "retreat_m")
ADVANCE_M = param(_M2, "advance_m")


def mirror(p_xy, centre):
    """180-deg point mirror about the rotation centre: robot-local position after the in-place turn."""
    return 2 * np.asarray(centre, float) - np.asarray(p_xy, float)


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


def support_geom_names(sup):
    """the collidable named static geoms the scene builder makes for support `sup` (its own geom first): counter = the one geom; mirror_counter = its geom + the table top
    under it (backends/scenes/base_scene._add_mirror_counter: `counter2` -> `table2_top`)."""
    t = sup["type"]
    if sup.get("asset"):                                       # a MolmoSpaces piece: named by its top box (its other parts belong to the same piece)
        return (sup["geom"],)
    if t == "mirror_counter":
        return (sup["geom"], sup["geom"].replace(sup["of"], "table") + "_top")       # the support it mirrors (`of`) names the counter part: `counter2` -> `table2`
    return (sup["geom"],)


def scene_entity_names(scene):
    """the sim entity names of `scene` (a scene_of dict): the carried object, the table plate and every support's geoms, in that order, no repeats."""
    out = [CARRIED] if any(s.get("asset") for s in scene["supports"]) else [CARRIED, PAN_TABLE]          # a furniture scene has no pan table
    for sup in scene["supports"]:
        out += [n for n in support_geom_names(sup) if n not in out]
    return tuple(out)


def all_entity_names():
    """the union of scene_entity_names over every registered task scene (first appearance order)."""
    out = []
    for sc in _all_scenes().values():
        out += [n for n in scene_entity_names(sc) if n not in out]
    return tuple(out)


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


@functools.lru_cache(maxsize=None)
def _base_scene(support_asset):
    cands = {n: sc for n, sc in _all_scenes().items() if _TK.TASKS[n].base and str(dict(_TK.TASKS[n].world_kw).get("support_asset", "")) == support_asset}
    if not cands and support_asset == "":
        return scene_of(types.SimpleNamespace(scene=_TL.load_plain_scene()))          # a world with no furniture: envs/table_behind/plain_scene.yaml (used by the fixed-base tasks; no task has this scene)
    if not cands:
        raise ValueError(f"no table-behind task scene with support_asset={support_asset!r}")
    first_n = sorted(cands)[0]
    bad = sorted(n for n, sc in cands.items() if sc["supports"] != cands[first_n]["supports"])
    if bad:
        raise ValueError(f"scenes with support_asset={support_asset!r} differ ({bad} vs {first_n}); pass the scene explicitly")
    return cands[first_n]


def scene_of_world(world):
    """the scene (scene_of dict) of the arrangement a swerve-base world builds: the table-behind tasks' scene whose world_kw `support_asset` equals the world's."""
    return _base_scene(str(getattr(world, "support_asset", "")))
