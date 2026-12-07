"""backends/scenes/base_scene.py -- MuJoCo builder of the two-table contents scene on the swerve base (SIMULATION ONLY).

The existing contents scene (backends/scenes/contents.build_spec: table + counter at robot-local (+x), tray on the counter) with
  * the swerve variant (build_variant.variant_xml(base="swerve")) instead of the fixed one,
  * the floor plane raised to the lowest wheel vertex (MODEL: see base_geometry) so the robot stands exactly where the fixed-base scene has it
    (all table / counter / object coordinates are unchanged, the table legs are visual only),
  * a SECOND table + counter BEHIND the robot, or the bookcase (constants and mirror: core/worlds/base_scene.py).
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
from world_model.v2.core.worlds.base_scene import *                # noqa: F401,F403  (the spec: RETREAT_M, BC_*, mirror, is_bookcase, ...)
from world_model.v2.core.worlds.base_scene import (ADVANCE_M, BC_ADVANCE_M, BC_DEPTH, BC_FLOOR_W, BC_GAP_M, BC_INNER_H, BC_INNER_W,  # noqa: F401
                                                   BC_INSERT_M, BC_PLINTH_H, BC_RETREAT_M, BC_SUPPORT, BC_T, GOAL_GEOMS, RETREAT_M,
                                                   bc_dim, goal_geom, is_bookcase, mirror)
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



def _shelf_unit(world, scene=None):
    """the shelf_unit support of `scene` (None = the world's scene, core/worlds/base_scene.scene_of_world); ValueError when the scene has none."""
    sc = scene_of_world(world) if scene is None else scene
    su = supports_of_type(sc, "shelf_unit")
    if not su:
        raise ValueError("the scene has no shelf_unit support")
    return su[0]


def bookcase_boards(zf, h1, inner_h, T, levels):
    """[(bottom z, top z)] of the `levels` boards above the l1 floor (levels - 1 mid boards, then the top board); board j is the roof of level j + 1.  The sum order is fixed (float-exact
    with the former two-board formulas: z_mid_top = zf + h1 + T, z_top_bot = zf + h1 + inner_h + T, z_top_top = zf + h1 + inner_h + 2 T)."""
    return [(zf + h1 + inner_h * j + T * j, zf + h1 + inner_h * j + T * (j + 1)) for j in range(levels)]


def _boards_of(world, su, zf):
    inner_h = bc_dim(world, "inner_h", su)
    h1 = inner_h if world.bc_l1_h is None else float(world.bc_l1_h)         # inner height of l1
    return bookcase_boards(zf, h1, inner_h, param(su, "board_t"), su.get("levels", 2))


def bookcase_geometry(world, scene=None):
    """MODEL, all from the world + the scene's shelf_unit parameters: world frame, the bookcase opens toward +x (the robot, after the turn it faces -x and stands at larger x).
    -> dict(x_open, x_back_in, y0, y1 (inner), z_floor (top of the l1 floor = counter top), z_mid_bot, z_mid_top, z_top_bot (underside of the top board), z_top_top (mid = the first board above level 1, top = the last one; bookcase_boards has all of them), box_end_xy (obj frame origin at the end of the route), goal_xy (after the insert))."""
    c = world
    su = _shelf_unit(world, scene)
    T = param(su, "board_t")
    mc = mirror_centre(BC_RETREAT_M, BC_ADVANCE_M)
    xr, yr = mirror(c.obj_xy, mc)                                   # obj origin (box centre) after the route
    xr, yr = xr + c.bc_dxy[0], yr + c.bc_dxy[1]                     # bookcase offset (geom_prior; 0 = nominal)
    inner_w, inner_h, depth, gap = (bc_dim(c, k, su) for k in ("inner_w", "inner_h", "depth", "gap_m"))
    hx = c.box_outer[0] / 2
    x_open = float(xr - hx - gap)                                    # opening plane; the box front face (-x) is gap_m in front of it
    zf = float(c.counter_top)                                        # MODEL: the l1 floor top = the counter top (same arm pose as at the pick)
    boards = _boards_of(c, su, zf)
    return dict(x_open=x_open, x_back_in=x_open - depth, y0=float(yr - inner_w / 2), y1=float(yr + inner_w / 2), z_floor=zf,
                yaw=float(c.bc_yaw), centre=(float(x_open - depth / 2), float(yr)),                  # bookcase yaw about its centre (see _add_bookcase)
                z_mid_bot=boards[0][0], z_mid_top=boards[0][1], z_top_bot=boards[-1][0], z_top_top=boards[-1][1],
                box_end_xy=(float(xr), float(yr)), goal_xy=(float(xr - bc_dim(c, "insert_m", su)), float(yr)))


def _add_bookcase(spec, world, floor_z, scene=None):
    su = _shelf_unit(world, scene)
    g = bookcase_geometry(world, scene)
    W = spec.worldbody
    t = param(su, "board_t")
    xo, xb = g["x_open"], g["x_back_in"]
    xc, hxs = (xo + xb) / 2, (xo - xb) / 2
    yc, hyi = (g["y0"] + g["y1"]) / 2, bc_dim(world, "inner_w", su) / 2
    floor_w, plinth_h = bc_dim(world, "floor_w", su), bc_dim(world, "plinth_h", su)

    yaw = float(world.bc_yaw)

    def box(name, hs, pos, vis=False):
        kw = {}
        if yaw != 0.0:                                                                                           # yaw the whole bookcase about its centre (xc, yc)
            dx, dy = pos[0] - xc, pos[1] - yc
            pos = (xc + np.cos(yaw) * dx - np.sin(yaw) * dy, yc + np.sin(yaw) * dx + np.cos(yaw) * dy, pos[2])
            kw["quat"] = [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
        W.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(hs), pos=list(pos), contype=0 if vis else 1, conaffinity=0 if vis else 1,
                   friction=[world.counter_mu, *SC.FRIC], rgba=[0.62, 0.45, 0.28, 1], **kw)
    zf = g["z_floor"]
    fh = hyi if floor_w is None else floor_w / 2
    box(su["geom"], (hxs, fh, t / 2), (xc, yc, zf - t / 2))                                                      # goal support (top = counter top), top of the plinth
    zb0 = zf - plinth_h                                                                                      # top of the full-width compartment floor
    box("bookcase_l1_base", (hxs, hyi, t / 2), (xc, yc, zb0 - t / 2))
    if zf - t - zb0 > 1e-9:
        box("bookcase_plinth", (hxs, fh, (zf - t - zb0) / 2), (xc, yc, (zf - t + zb0) / 2))                                            # goal support: top = counter top
    boards = _boards_of(world, su, zf)
    nb = len(boards)
    for j, (zb_, zt_) in enumerate(boards):
        nm = "bookcase_top" if j == nb - 1 else ("bookcase_mid" if j == 0 else f"bookcase_mid{j + 1}")      # roof of level j + 1 = floor of level j + 2
        box(nm, (hxs, hyi, t / 2), (xc, yc, (zb_ + zt_) / 2))
    zb, zt = floor_z, g["z_top_top"]                                                                            # sides and back run from the floor to the top board
    for nm, sy in (("bookcase_side_left", 1), ("bookcase_side_right", -1)):
        box(nm, (hxs, t / 2, (zt - zb) / 2), (xc, yc + sy * (hyi + t / 2), (zt + zb) / 2))
    box("bookcase_back", (t / 2, hyi + t, (zt - zb) / 2), (xb - t / 2, yc, (zt + zb) / 2))
    return g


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
    tab = np.array(c.table_half, float)
    ctr = mirror_centre(retreat, advance)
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
    a `mirror_counter` support = the mirrored second table / counter 2, a `shelf_unit` = the bookcase; `counter` and `wall_shelf` come from the contents builder / world fields).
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
        if sup["type"] == "shelf_unit":
            _add_bookcase(spec, world, float(spec.geom("floor").pos[2]), sc)
        elif sup["type"] == "mirror_counter" and second_table:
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
    mirror_centre() + c2_dxy; `shelf_unit` = the end of the insert (bookcase_geometry goal_xy)."""
    sc = scene_of_world(world) if scene is None else scene
    goals = [s for s in sc["supports"] if s.get("goal") and s["type"] in ("mirror_counter", "shelf_unit")]
    if not goals:
        raise ValueError("the scene has no mirror_counter / shelf_unit support flagged goal: true")
    g = goals[0]
    if g["type"] == "shelf_unit":
        return np.array(bookcase_geometry(world, sc)["goal_xy"])
    return mirror(world.obj_xy, mirror_centre(param(g, "retreat_m"), param(g, "advance_m"))) + np.asarray(world.c2_dxy, float)


def support_tops_behind(world, scene=None):
    """support tops and xy extents of the table-behind scene: {'counter': dict(top, x, y), <mirror_counter name>: dict(top, x, y), <shelf_unit name>: dict(...)}.
    MODEL: a mirror_counter = the point mirror of the counter about mirror_centre(), same size and height (build_spec)."""
    sc = scene_of_world(world) if scene is None else scene
    out = dict(SC.support_tops(world))
    for sup in sc["supports"]:
        if sup["type"] == "shelf_unit":
            g = bookcase_geometry(world, sc)
            floor_w = bc_dim(world, "floor_w", sup)
            fh = bc_dim(world, "inner_w", sup) / 2 if floor_w is None else floor_w / 2
            yc = (g["y0"] + g["y1"]) / 2
            xc, yc = g["centre"]
            hxs = (g["x_open"] - g["x_back_in"]) / 2
            yaw = g["yaw"]
            ex, ey = abs(np.cos(yaw)) * hxs + abs(np.sin(yaw)) * fh, abs(np.sin(yaw)) * hxs + abs(np.cos(yaw)) * fh      # AABB of the oriented plinth rectangle
            out[sup["name"]] = dict(top=g["z_floor"], x=(float(xc - ex), float(xc + ex)), y=(float(yc - ey), float(yc + ey)), z_roof=g["z_mid_bot"],
                                    yaw=yaw, centre=(float(xc), float(yc)), half=(float(hxs), float(fh)))       # x / y = AABB; yaw / centre / half = the oriented rectangle (MODEL)
        elif sup["type"] == "mirror_counter":
            cx, cy = mirror(world.counter_centre[:2], mirror_centre(param(sup, "retreat_m"), param(sup, "advance_m"))) + np.asarray(world.c2_dxy, float)
            hx, hy, _ = world.counter_half
            out[sup["name"]] = dict(top=float(world.counter_top), x=(float(cx - hx), float(cx + hx)), y=(float(cy - hy), float(cy + hy)),
                                    yaw=0.0, centre=(float(cx), float(cy)), half=(float(hx), float(hy)))   # box faces are axis-aligned: the 180-deg mirror keeps the half sizes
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
