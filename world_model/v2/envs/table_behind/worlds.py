"""envs/table_behind/worlds.py -- the world list of the table-behind tasks (tray6_behind, box_behind, box_stand): the ONE list
both methods run (same_worlds ours + theirs); two named single-world variants, `light` and `taskdef_default`.  SIMULATION ONLY.
"""
from __future__ import annotations

from world_model.v2.backends.scenes import contents as SC
from world_model.v2.backends.carry import probe as PR
from world_model.v2.envs.table_behind.base_episode import _contents_kg  # noqa: F401  (heaviest_seed; old smoke API)


def light_world(task, seed=None):
    """variant `light`: smoke world of a table-behind task: tray6 -> TrayWorld (6 mugs), box -> BoxWorld(shelf=False) (task box_behind: no wall shelf).
    seed None = light (tray: default fills; box: the prior low end); else probe._world(task, seed) (the e2e world list)."""
    from dataclasses import replace
    if task == "tray6":
        return SC.TrayWorld(n_cups=6) if seed is None else PR._world("tray6", seed)
    if task == "box":
        from world_model.v2.core import tasks as TK
        w = SC.BoxWorld(shelf=False, contents_kg=TK.prior_box("box")[0]) if seed is None else PR._world("box", seed)
        return replace(w, **dict(TK.task("box_behind").world_kw))
    raise ValueError(task)


task_world = light_world        # the old name of variant `light`


def taskdef_default_world(task):
    """variant `taskdef_default`: the TaskDef's default world of a carry task (the static admission's); implemented once in backends/contents_specs."""
    from world_model.v2.backends import contents_specs as CS
    return CS.build_world(task)


VARIANTS = {"light": light_world, "taskdef_default": taskdef_default_world}      # the two named worlds of a task; they differ for the box tasks


def named_world(variant, task, *a, **kw):
    """the world of `task` in the named variant (`light` takes an optional seed)."""
    return VARIANTS[variant](task, *a, **kw)


def behind_world(task, i, nominal=False):
    """THE world list of the carry tasks, for BOTH methods (same_worlds ours + theirs): (seed, world) of world i of `task` (a table-behind task or a fixed-base one) =
    probe._seed("e2e", base task, i) and probe._world(base task, seed) (full prior box) with the task's world_kw (box_behind / box_stand: shelf=False), with the scene GEOMETRY drawn from
    geom_prior.GEOM_PRIOR (own rng: the contents draw is the same as nominal).  nominal=True = the fixed scene (test fixture): the geometry fields at their defaults."""
    from dataclasses import replace
    from world_model.v2.core import tasks as TK
    from world_model.v2.nero.base import geom_prior as GP
    bt = TK.fixed_task(task)
    seed = PR._seed("e2e", bt, i)
    w = PR._world(bt, seed)
    kw = dict(TK.task(task).world_kw) if task in TK.TASKS else {}
    if "box_outer" in kw:                                           # the task fixes the box size: the drawn contents position is scaled into that box
        kw["contents_xy"] = GP.fit_contents(w, kw["box_outer"])
    w = replace(w, **kw)
    return seed, (w if nominal else GP.apply(w, GP.draw(task, i)))


def heaviest_seed(n=40, task="tray6"):
    best = (-1.0, None)
    for sd in range(n):
        w = PR._world(task, sd)
        f = _contents_kg(w)
        if f > best[0]:
            best = (f, sd)
    return best
