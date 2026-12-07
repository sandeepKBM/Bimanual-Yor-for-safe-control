"""nero/base/geom_prior.py -- scene-geometry prior of the table-behind tasks (SIMULATION ONLY), so worlds differ in geometry, not only in hidden contents.

The ranges are data (`scene.draws` of the task YAML; each carries its tag and src: ASSUMED USER 11-19 approved, or USER 2026-12-06 for the fixed-base tasks).  draw(task, i) uses its OWN rng, seeded from the world seed (probe._seed("e2e", base task, i)) and a fixed
tag, so the contents draw of world i (seed -> task_world) is unchanged.  apply(world, d) writes the drawn values into the world's geometry fields.
nominal = today's scene = the field defaults (apply(world, {}) is the identity).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

TAG = 0x6E0A                                      # fixed tag of the geometry rng stream


# The ranges are DATA: `scene.draws` of each task's envs/<task>/task.yaml (a list of `name: {lo, hi, tag, src, unit}` in DRAW ORDER: the key order fixes the random numbers, one rng
# stream per world; tests/fast/test_geom_prior_draw_golden.py), the parameter groups are `scene.groups` (carry_defaults.yaml).  Tags and sources are in the YAML.
def _tables():
    from world_model.v2.core import tasks as TK
    bounds, prior = {}, {}
    for n, t in TK.TASKS.items():
        d = dict(t.scene).get("draws")
        if d:
            bounds[n] = {k: b for k, b in d}                       # a dict keeps the file order
            prior[n] = {k: (b.lo, b.hi) for k, b in d}
    groups = {}
    for t in TK.TASKS.values():
        for g, names in dict(t.scene).get("groups", ()):
            if groups.setdefault(g, tuple(names)) != tuple(names):
                raise ValueError(f"scene.groups: group {g!r} differs between tasks ({groups[g]} vs {tuple(names)})")
    return bounds, prior, groups


BOUNDS, GEOM_PRIOR, GROUPS = _tables()            # {task: {name: Bound}}, {task: {name: (lo, hi)}} uniform ranges, {group: names} (runs/hpp_smoke --geom-reset / --geom-only)


def draw(task, i):
    """-> {name: value} of world i of `task`: uniform draws over the task's `scene.draws` in file order.  ValueError for a task without draws (no silent {})."""
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.core import tasks as TK
    if task not in GEOM_PRIOR:
        raise ValueError(f"geom_prior.draw: task {task!r} has no scene.draws in its envs/{task}/task.yaml (tasks with draws: {sorted(GEOM_PRIOR)})")
    seed = PR._seed("e2e", TK.fixed_task(task), i)
    rng = np.random.default_rng(np.random.SeedSequence([TAG, seed]))
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in GEOM_PRIOR[task].items()}      # dict order is fixed -> deterministic


def nominal_values(d):
    """{name: the value that leaves the nominal world unchanged} for the entries of draw d: 0 for an offset, the nominal crate (BoxWorld) size for box_x/y/z."""
    from world_model.v2.backends.scenes import contents as SC
    bx = dict(zip(("box_x", "box_y", "box_z"), SC.BoxWorld().box_outer))
    return {k: float(bx.get(k, 0.0)) for k in d}


def with_groups(d, reset=(), only=None):
    """draw d with the entries of the `reset` groups at their nominal values; with `only` (a list of groups), every entry OUTSIDE those groups at nominal."""
    nv = nominal_values(d)
    if only is not None:
        keep = {k for g in only for k in GROUPS[g]}
        return {k: (v if k in keep else nv[k]) for k, v in d.items()}
    drop = {k for g in reset for k in GROUPS[g]}
    return {k: (nv[k] if k in drop else v) for k, v in d.items()}


def apply(world, d):
    """world with the drawn geometry (absent entries = nominal)."""
    if not d:
        return world
    kw = {}
    if "obj_dx" in d:
        kw["obj_xy"] = (world.obj_xy[0] + d["obj_dx"], world.obj_xy[1] + d["obj_dy"])
        kw["obj_yaw"] = float(np.deg2rad(d["obj_yaw_deg"]))
    if "counter_dz" in d:
        cx, cy, cz = world.counter_centre
        kw["counter_centre"] = (cx, cy, cz + d["counter_dz"])       # counter xy stays: the start offset moves the object on the counter
    if "box_x" in d and hasattr(world, "box_outer"):
        kw["box_outer"] = (d["box_x"], d["box_y"], d["box_z"])
        from world_model.v2.backends.scenes import contents as SC
        b0 = SC.BoxWorld()                                          # USER 11-19: the contents xy draw (uniform over the NOMINAL crate's interior reach) is SCALED to the drawn crate's interior reach (same random number)
        cx, cy = world.contents_xy
        r0x, r0y = b0.box_outer[0] / 2 - b0.wall_t - b0.contents_half[0], b0.box_outer[1] / 2 - b0.wall_t - b0.contents_half[1]
        r1x, r1y = d["box_x"] / 2 - world.wall_t - world.contents_half[0], d["box_y"] / 2 - world.wall_t - world.contents_half[1]
        kw["contents_xy"] = (float(cx * r1x / r0x), float(cy * r1y / r0y))
    if "c2_dx" in d:
        kw["c2_dxy"] = (d["c2_dx"], d["c2_dy"])
    if "bc_dx" in d and getattr(world, "bookcase", False):
        from world_model.v2.backends.scenes import base_scene as BS
        kw["bc_dxy"] = (d["bc_dx"], d["bc_dy"])
        kw["bc_yaw"] = float(np.deg2rad(d["bc_yaw_deg"]))
        kw["bc_l1_h"] = BS.bc_dim(world, "inner_h") + d["bc_l1_dh"]
    return replace(world, **kw)
