"""backends/scenes/base_scene.py -- MuJoCo builder of the two-table contents scene on the swerve base (SIMULATION ONLY).

The existing contents scene (backends/scenes/contents.build_spec: table + counter at robot-local (+x), tray on the counter) with
  * the swerve variant (build_variant.variant_xml(base="swerve")) instead of the fixed one,
  * the floor plane raised to the lowest wheel vertex (MODEL: see base_geometry) so the robot stands exactly where the fixed-base scene has it
    (all table / counter / object coordinates are unchanged, the table legs are visual only),
  * a SECOND table + counter BEHIND the robot (constants and mirror: core/worlds/base_scene.py).
The swerve variant is injected with a temporary patch of BV.variant_xml.
"""
from __future__ import annotations

import contextlib

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import config as C
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.backends.scenes import pan as PS
from world_model.v2.backends.scenes.base_geometry import base_geometry  # noqa: F401  (callers read BS.base_geometry)
from world_model.v2.core.worlds.base_scene import *                # noqa: F401,F403  (the spec: RETREAT_M, mirror, ...)
from world_model.v2.core.worlds.base_scene import ADVANCE_M, GOAL_GEOMS, RETREAT_M, goal_geom, mirror  # noqa: F401
from world_model.v2.core.worlds.base_scene import param, scene_of_world, supports_of_type          # noqa: F401  (the scene is data: TaskDef.scene)




@contextlib.contextmanager
def _swerve_variant():
    orig = SC.BV.variant_xml
    SC.BV.variant_xml = lambda *a, **k: orig(*a, **dict(k, base="swerve"))
    try:
        yield
    finally:
        SC.BV.variant_xml = orig


def mirror_centre(retreat=RETREAT_M, advance=ADVANCE_M):
    """point about which counter 2 is the 180-deg mirror of counter 1: the mid-point of the robot's start and end positions (start = rotation centre c, end = c - (retreat+advance) x)."""
    c, _ = base_geometry()
    return c + np.array([-(retreat + advance) / 2, 0.0])


_ORIG_BUILD = SC.build_spec          # contents.scenes.build_spec as shipped (captured at import)



WHEEL = "cylinder"        # USER 2026-12-03 "Change wheel contact": the tyres collide as round cylinders (base_geometry.wheel_cylinders); "mesh" = the YOR model as shipped


def round_wheels(spec):
    """each hub's collision mesh stops colliding (kept for its mass and for the geometry the swerve code reads) and a round cylinder with the
    mesh's contact parameters collides instead (base_geometry.wheel_cylinders, MODEL; massless: the hub's mass and inertia are unchanged)."""
    from world_model.v2.backends.scenes.base_geometry import wheel_cylinders
    for hub, w in wheel_cylinders().items():
        g = spec.geom(w["geom"])
        g.contype, g.conaffinity = 0, 0
        spec.body(hub).add_geom(name=w["geom"] + "_round", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[w["radius"], w["half_length"], 0.0],
                                pos=w["pos"], quat=w["quat"], mass=0.0, contype=w["contype"], conaffinity=w["conaffinity"], condim=w["condim"],
                                priority=w["priority"], friction=w["friction"], solref=w["solref"], solimp=w["solimp"], solmix=w["solmix"],
                                margin=w["margin"], gap=w["gap"], group=w["group"], rgba=[0.2, 0.2, 0.2, 0.0])


def _add_mirror_counter(spec, c, sup, retreat, advance):
    """a `mirror_counter` support: table + counter at the 180-deg point mirror of support `of` (the counter) about mirror_centre(retreat, advance), + the world's c2_dxy."""
    W = spec.worldbody
    ctr = mirror_centre(retreat, advance)
    if c.support_asset:
        cc = mirror(c.counter_centre[:2], ctr) + np.asarray(c.c2_dxy, float)
        SC.add_furniture(spec, sup["geom"], c.support_asset, (float(cc[0]), float(cc[1]), c.counter_centre[2]), c.counter_half, float(np.pi + c.c2_yaw), c.counter_mu, c.support_block)
        return
    if c.c2_yaw != 0.0:
        raise ValueError("c2_yaw: only a furniture support (support_asset) can be turned")
    tab = np.array(c.table_half, float)
    pre = sup["geom"].replace("counter", "table")                  # counter2 -> table2_top, table2_leg<i>
    t2 = mirror(c.table_centre_xy, ctr) + np.asarray(c.c2_dxy, float)
    W.add_geom(name=f"{pre}_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(tab), pos=[t2[0], t2[1], c.table_top_z - tab[2]],
               contype=1, conaffinity=1, friction=[c.table_mu, *SC.FRIC], rgba=[0.55, 0.45, 0.35, 1])
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        W.add_geom(name=f"{pre}_leg{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, (c.table_top_z - 2 * tab[2]) / 2],
                   pos=[t2[0] + sx * (tab[0] - 0.03), t2[1] + sy * (tab[1] - 0.03), (c.table_top_z - 2 * tab[2]) / 2],
                   contype=0, conaffinity=0, rgba=[0.4, 0.35, 0.3, 1])
    cc = mirror(c.counter_centre[:2], ctr) + np.asarray(c.c2_dxy, float)
    W.add_geom(name=sup["geom"], type=mujoco.mjtGeom.mjGEOM_BOX, size=list(c.counter_half), pos=[cc[0], cc[1], c.counter_centre[2]],
               contype=1, conaffinity=1, friction=[c.counter_mu, *SC.FRIC], rgba=[0.5, 0.5, 0.5, 1])


def build_spec(world, second_table=True, base="swerve", retreat=None, advance=None, wheel=None, scene=None):
    """-> MjSpec: contents scene `world` on the swerve base + the scene's supports behind the robot (`scene`: a core/worlds/base_scene.scene_of dict, None = the world's scene:
    a `mirror_counter` support = the mirrored second table / counter 2; `counter` and `wall_shelf` come from the contents builder / world fields).
    base="fixed" = same scene on the fixed-base variant.  retreat / advance: the route (None = the support's retreat_m / advance_m).
    wheel: the tyre collision shape of the swerve base, "cylinder" | "mesh" (None = WHEEL).  second_table=False leaves out the mirror_counter supports."""
    c = world
    wheel = WHEEL if wheel is None else wheel
    sc = scene_of_world(world) if scene is None else scene
    if base == "swerve":
        with _swerve_variant():
            spec = _ORIG_BUILD(world)
        ctr, fz = base_geometry()
        spec.geom("floor").pos = [0, 0, fz]                 # MODEL: lowest wheel vertex at the XML pose
        if wheel == "cylinder":
            round_wheels(spec)
        elif wheel != "mesh":
            raise ValueError(f"wheel {wheel!r}: 'cylinder' | 'mesh'")
    else:
        spec = _ORIG_BUILD(world)
        ctr, _ = base_geometry()
    for sup in sc["supports"]:
        if sup["type"] == "mirror_counter" and second_table:
            _add_mirror_counter(spec, c, sup, param(sup, "retreat_m") if retreat is None else retreat, param(sup, "advance_m") if advance is None else advance)
    return spec


def build_kw(task):
    """build_spec keywords of a TASK's scene: its own scene (TaskDef.scene) and its base (swerve for a base task, "fixed" otherwise)."""
    from world_model.v2.core import tasks as TK
    td = TK.task(task)
    return dict(scene=scene_of(td), base=td.base or "fixed")


def episode_kw(task):
    """make_ep keywords of a TASK: the base and whether the scene has its second table (a mirror_counter support; no second table on the fixed base)."""
    from world_model.v2.core import tasks as TK
    td = TK.task(task)
    return dict(base=td.base or "fixed", second_table=bool(td.base))


def place_pose_xy(world, scene=None):
    """world xy of the obj frame origin on the goal support of the scene (the ONE implementation; base_sweep / geom_world delegate): `mirror_counter` = the pick pose mirrored about
    mirror_centre() + c2_dxy."""
    sc = scene_of_world(world) if scene is None else scene
    goals = [s for s in sc["supports"] if s.get("goal") and s["type"] == "mirror_counter"]
    if not goals:
        raise ValueError("the scene has no mirror_counter support flagged goal: true")
    g = goals[0]
    return mirror(world.obj_xy, mirror_centre(param(g, "retreat_m"), param(g, "advance_m"))) + np.asarray(world.c2_dxy, float)


def support_tops_behind(world, scene=None):
    """support tops and xy extents of the table-behind scene: {'counter': dict(top, x, y), <mirror_counter name>: dict(top, x, y)}.
    MODEL: a mirror_counter = the point mirror of the counter about mirror_centre(), same size and height (build_spec)."""
    sc = scene_of_world(world) if scene is None else scene
    out = dict(SC.support_tops(world))
    for sup in sc["supports"]:
        if sup["type"] == "mirror_counter":
            cx, cy = mirror(world.counter_centre[:2], mirror_centre(param(sup, "retreat_m"), param(sup, "advance_m"))) + np.asarray(world.c2_dxy, float)
            hx, hy, _ = world.counter_half
            yaw = float(world.c2_yaw)
            ex, ey = abs(np.cos(yaw)) * hx + abs(np.sin(yaw)) * hy, abs(np.sin(yaw)) * hx + abs(np.cos(yaw)) * hy
            out[sup["name"]] = dict(top=float(world.counter_top), x=(float(cx - ex), float(cx + ex)), y=(float(cy - ey), float(cy + ey)),
                                    yaw=yaw, centre=(float(cx), float(cy)), half=(float(hx), float(hy)))   # x / y = AABB; the 180-deg mirror keeps the half sizes
    return out


def compose(world, **kw):
    return PS.apply_sim_defaults(build_spec(world, **kw).compile())


_SWERVE_BUILDERS = {}        # (second_table, base) -> ONE patched callable, so re-entering with the same args gives the same object (same solver fingerprint / hold key)


def _swerve_builder(second_table, base):
    k = (second_table, base)
    if k not in _SWERVE_BUILDERS:
        _SWERVE_BUILDERS[k] = lambda world: build_spec(world, second_table=second_table, base=base)
    return _SWERVE_BUILDERS[k]


@contextlib.contextmanager
def use_swerve_scene(second_table=True, base="swerve"):
    """inside the block contents.scenes.build_spec (hence carry.CarryEpisode(world), which calls it) builds THIS scene.  Restored on exit to the builder active before the
    block (nested blocks and outside wrappers survive)."""
    prev = SC.build_spec
    SC.build_spec = _swerve_builder(second_table, base)
    try:
        yield
    finally:
        SC.build_spec = prev
