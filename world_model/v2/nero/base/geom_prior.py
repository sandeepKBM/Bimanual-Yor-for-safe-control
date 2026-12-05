"""nero/base/geom_prior.py -- scene-geometry prior of the table-behind tasks (SIMULATION ONLY), so worlds differ in geometry, not only in hidden contents.

Every range is ASSUMED (USER 11-19, approved).  draw(task, i) uses its OWN rng, seeded from the world seed (probe._seed("e2e", base task, i)) and a fixed
tag, so the contents draw of world i (seed -> task_world) is unchanged.  apply(world, d) writes the drawn values into the world's geometry fields.
nominal = today's scene = the field defaults (apply(world, {}) is the identity).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

TAG = 0x6E0A                                      # fixed tag of the geometry rng stream

# (lo, hi) uniform ranges.  Every value ASSUMED (11-19).
_COMMON = dict(
    obj_dx=(-0.05, 0.05),                         # ASSUMED m: object (crate / tray) start x offset
    obj_dy=(-0.05, 0.05),                         # ASSUMED m: start y offset
    obj_yaw_deg=(-10.0, 10.0),                    # ASSUMED deg: start yaw
    counter_dz=(-0.03, 0.03),                     # ASSUMED m: counter top height
)
GEOM_PRIOR = {
    "box_bookcase": dict(
        _COMMON,
        box_x=(0.18, 0.26),                       # ASSUMED m: crate outer size x
        box_y=(0.26, 0.34),                       # ASSUMED m: y
        box_z=(0.12, 0.18),                       # ASSUMED m: z
        bc_dx=(-0.10, 0.10),                      # ASSUMED m: bookcase position offset, added to the mirrored crate pose
        bc_dy=(-0.10, 0.10),                      # ASSUMED m
        bc_yaw_deg=(-5.0, 5.0),                   # ASSUMED deg: bookcase yaw
        bc_l1_dh=(-0.03, 0.03),                   # ASSUMED m: l1 inner height offset from scene.BC_INNER_H
    ),
    # box_bookcase_v2: the same geometry draw as box_bookcase (seeded from the fixed task, so world i is the same world with the other layout): see below
    # tray6_behind / box_behind: entries that apply: counter height, object xy/yaw; the second counter position (instead of a bookcase).  Object size: box_behind only.
    "tray6_behind": dict(_COMMON, c2_dx=(-0.10, 0.10), c2_dy=(-0.10, 0.10)),               # ASSUMED m: counter2 position offset (same range as the bookcase)
    "box_behind": dict(_COMMON, box_x=(0.18, 0.26), box_y=(0.26, 0.34), box_z=(0.12, 0.18), c2_dx=(-0.10, 0.10), c2_dy=(-0.10, 0.10)),
}

# box_bookcase_v2: its OWN dict (an independent copy, not the same object).  The box_bookcase values, except the start y offset: ASSUMED m, +-0.05 scaled by the counter
# y-half 0.12 / 0.15 (USER 11-26 "Scale by counter width"; v2 world 28 fell off the narrower counter with +-0.05).  Same key order = the same random numbers as box_bookcase.
GEOM_PRIOR["box_bookcase_v2"] = dict(GEOM_PRIOR["box_bookcase"], obj_dy=(-0.04, 0.04))


def draw(task, i):
    """-> {name: value} of world i of `task` (a table-behind task name); {} for a task without an entry."""
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.core import tasks as TK
    if task not in GEOM_PRIOR:
        return {}
    seed = PR._seed("e2e", TK.fixed_task(task), i)
    rng = np.random.default_rng(np.random.SeedSequence([TAG, seed]))
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in GEOM_PRIOR[task].items()}      # dict order is fixed -> deterministic


# parameter groups of a draw, for one-group-at-a-time runs (runs/hpp_smoke --geom-reset / --geom-only)
GROUPS = dict(pos=("obj_dx", "obj_dy"), dx=("obj_dx",), dy=("obj_dy",), yaw=("obj_yaw_deg",), counter=("counter_dz",),
              size=("box_x", "box_y", "box_z"), bookcase=("bc_dx", "bc_dy", "bc_yaw_deg", "bc_l1_dh"))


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
