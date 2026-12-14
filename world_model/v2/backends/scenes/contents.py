"""backends/scenes/contents.py -- MuJoCo builder of the hidden-contents scenes (tray with mugs, closed box with a hidden block, covered pot).
SIMULATION ONLY.  The worlds, constants and geometry helpers are the spec in core/worlds/contents.py.  Scene geometry only: the owner adds the grasp
weld equalities to `build_spec(world)` before compiling.  Robot, floor and table are those of the pan scene (backends/scenes/pan.py).
"""
from __future__ import annotations

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import build_variant as BV
from world_model.v2.core.worlds.contents import *                  # noqa: F401,F403  (the spec: Common, TrayWorld, BoxWorld, PotWorld, ...)
from world_model.v2.core.worlds.contents import (_P, _distribute, _qmul, _qz, _tabs, _vol, ASSUMED_COVERED, BoxWorld, Common, CUP_BOT,  # noqa: F401
                                                 CUP_RIN, FRIC, GRASP_Z, PotWorld, TrayWorld, WATER, pot_parts)
from world_model.v2.backends.scenes import pan as PS               # after the star import: the spec module is also named PS there

_GEOM_TYPE = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}   # spec geom type name -> MuJoCo enum


def _base(spec_, c: Common):
    spec = mujoco.MjSpec.from_string(BV.variant_xml(lift=False, gravcomp=c.gravcomp, tau=C.tau_limits(c.tau_preset)))
    W = spec.worldbody
    W.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    top = "counter"                                                     # the geom the object starts on
    if c.support_asset:
        add_furniture(spec, top, c.support_asset, c.counter_centre, c.counter_half, 0.0, c.counter_mu, c.support_block)
        return spec
    tab = np.array(c.table_half, float); cx, cy = c.table_centre_xy
    W.add_geom(name="pan_table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(tab), pos=[cx, cy, c.table_top_z - tab[2]],
               contype=1, conaffinity=1, friction=[c.table_mu, *FRIC], rgba=[0.55, 0.45, 0.35, 1])
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        W.add_geom(name=f"pan_table_leg{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, (c.table_top_z - 2 * tab[2]) / 2],
                   pos=[cx + sx * (tab[0] - 0.03), cy + sy * (tab[1] - 0.03), (c.table_top_z - 2 * tab[2]) / 2],
                   contype=0, conaffinity=0, rgba=[0.4, 0.35, 0.3, 1])
    W.add_geom(name=top, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(c.counter_half), pos=list(c.counter_centre),
               contype=1, conaffinity=1, friction=[c.counter_mu, *FRIC], rgba=[0.5, 0.5, 0.5, 1])
    return spec


def add_furniture(spec, name, model, top_centre, top_half, yaw, mu, block=False):
    """a MolmoSpaces piece as static box geoms: `<name>` = its top box at top_centre (world) with half sizes top_half, `<name>_part<i>` = its other collision boxes, rigidly placed
    relative to the top (backends/scenes/molmo_asset.furniture: width along y, front to -x at yaw 0).  ValueError when top_half is not the model's own (the piece is never resized).
    block=True: one solid box `<name>` of half sizes top_half at top_centre instead (a measured piece, any size)."""
    from world_model.v2.backends.scenes import molmo_asset as MA
    parts = [("top", top_half, (0.0, 0.0, 0.0))] if block else MA.furniture(model)
    if not block and not np.allclose(top_half, parts[0][1], atol=1e-4):
        raise ValueError(f"{name}: top half sizes {tuple(top_half)} are not those of {model} {parts[0][1]}")
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    q = {} if yaw == 0.0 else dict(quat=[float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))])
    for part, half, off in parts:
        pos = [top_centre[0] + cy * off[0] - sy * off[1], top_centre[1] + sy * off[0] + cy * off[1], top_centre[2] + off[2]]
        spec.worldbody.add_geom(name=name if part == "top" else f"{name}_{part}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(top_half if part == "top" else half), pos=pos,
                                contype=1, conaffinity=1, friction=[mu, *FRIC], rgba=[0.55, 0.38, 0.22, 1], **q)


def _box_geom(body, name, half, pos, mass, mu, rgba):
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), pos=list(pos), mass=float(mass),
                  friction=[mu, *FRIC], contype=1, conaffinity=1, rgba=rgba)



def _obj_body(W, c, name_sites_z):
    b = W.add_body(name="obj", pos=[c.obj_xy[0], c.obj_xy[1], c.counter_top + c.drop_eps])
    if c.obj_yaw != 0.0:
        b.quat = [float(np.cos(c.obj_yaw / 2)), 0.0, 0.0, float(np.sin(c.obj_yaw / 2))]
    b.add_freejoint(name="obj_free")
    b.add_site(name="obj_ref", pos=[0, 0, 0], size=[0.004, 0, 0], rgba=[0.2, 1, 0.2, 1])
    b.add_site(name="obj_grasp_left", pos=[0, c.grasp_y, c.grasp_z], size=[0.006, 0, 0], rgba=[1, 0.2, 0.2, 1])
    b.add_site(name="obj_grasp_right", pos=[0, -c.grasp_y, c.grasp_z], size=[0.006, 0, 0], rgba=[1, 0.2, 0.2, 1])
    return b



def build_spec(world):
    c = world
    spec = _base(None, c)
    W = spec.worldbody
    b = _obj_body(W, c, None)
    if isinstance(world, TrayWorld):
        w = world
        xy, fills = w.layout()
        hx, hy, bt, rt, rh = w.tray_lx / 2, w.tray_ly / 2, w.base_t, w.rim_t, w.rim_h
        parts = [("tray_base", [hx, hy, bt / 2], [0, 0, bt / 2]),
                 ("tray_rim_n", [hx, rt / 2, rh / 2], [0, hy - rt / 2, bt + rh / 2]),
                 ("tray_rim_s", [hx, rt / 2, rh / 2], [0, -hy + rt / 2, bt + rh / 2]),
                 ("tray_rim_e", [rt / 2, hy - rt, rh / 2], [hx - rt / 2, 0, bt + rh / 2]),
                 ("tray_rim_w", [rt / 2, hy - rt, rh / 2], [-hx + rt / 2, 0, bt + rh / 2])]
        parts += [(n, h, p) for n, h, p in _tabs(w)]
        ms = _distribute(parts, w.tray_mass)
        for (n, h, p), m in zip(parts, ms):
            _box_geom(b, n, h, p, m, w.tray_mu, [0.8, 0.75, 0.6, 1])
        top = bt
        for i, ((x, y), f) in enumerate(zip(xy, fills)):
            cb = W.add_body(name=f"cup{i}", pos=[c.obj_xy[0] + x, c.obj_xy[1] + y, c.counter_top + c.drop_eps + top + 1e-4])
            cb.add_freejoint(name=f"cup{i}_free")
            cb.add_geom(name=f"cup{i}_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[w.cup_D / 2, w.cup_H / 2, 0],
                        pos=[0, 0, w.cup_H / 2], mass=w.cup_mass, friction=[w.cup_mu, *FRIC], contype=1, conaffinity=1,
                        rgba=[0.95, 0.95, 0.95, 1])
            if f > 0:
                h = f / (WATER * np.pi * CUP_RIN ** 2)          # MODEL: fill height of a rigid cylinder of water
                cb.add_geom(name=f"cup{i}_fill", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CUP_RIN, h / 2, 0],
                            pos=[0, 0, CUP_BOT + h / 2], mass=f, contype=0, conaffinity=0, rgba=[0.4, 0.25, 0.1, 0.6])
    elif isinstance(world, PotWorld):
        w = world
        pot, lid = pot_parts(w)
        pm = w.mu_scale
        for g in pot:
            b.add_geom(name=g["name"], type=_GEOM_TYPE[g["type"]], size=g["size"], pos=g["pos"], quat=g["quat"], density=g["density"],
                       friction=[PS.ASSUMED["pan_mu"] * pm, *FRIC], contype=1, conaffinity=1,
                       rgba=[0.2, 0.45, 0.8, 1] if not g["name"].startswith("pan_handle") else [0.15, 0.3, 0.6, 1])
        for g in list(W.geoms):                                                  # counter friction scaled with mu_scale (THETA mu_scale)
            if g.name == "counter":
                g.friction = [c.counter_mu * pm, *FRIC]
        a = ASSUMED_COVERED
        pp = w.pan_params()
        if lid:
            z0 = c.counter_top + c.drop_eps
            lb = W.add_body(name="lid", pos=[c.obj_xy[0], c.obj_xy[1], z0 + lid[0]["z_lid"]])
            lb.add_freejoint(name="lid_free")
            for g in lid:
                lb.add_geom(name=g["name"], type=_GEOM_TYPE[g["type"]], size=g["size"], pos=g["pos"], quat=g["quat"], density=g["density"],
                            friction=[PS.ASSUMED["pan_mu"] * pm * w.lid_mu_scale, *FRIC], priority=1, contype=1, conaffinity=1,
                            rgba=[0.2, 0.45, 0.8, 0.95])
        cx, cy = w.contents_xy
        cb = W.add_body(name="contents", pos=[c.obj_xy[0] + cx, c.obj_xy[1] + cy, c.counter_top + c.drop_eps + pp.pan_bottom_t + a["puck_h"] / 2 + 1e-3])
        cb.add_freejoint(name="contents_free")
        cb.add_geom(name="contents_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[a["puck_r"], a["puck_h"] / 2, 0], mass=float(w.puck_kg),
                    friction=[a["puck_mu"] * pm, *FRIC], contype=1, conaffinity=1, rgba=[0.55, 0.3, 0.15, 1])
    else:
        w = world
        X, Y, Z = w.box_outer; t = w.wall_t
        parts = [("box_floor", [X / 2, Y / 2, t / 2], [0, 0, t / 2]),
                 ("box_lid", [X / 2, Y / 2, t / 2], [0, 0, Z - t / 2]),
                 ("box_wall_e", [t / 2, Y / 2, (Z - 2 * t) / 2], [X / 2 - t / 2, 0, Z / 2]),
                 ("box_wall_w", [t / 2, Y / 2, (Z - 2 * t) / 2], [-X / 2 + t / 2, 0, Z / 2]),
                 ("box_wall_n", [X / 2 - t, t / 2, (Z - 2 * t) / 2], [0, Y / 2 - t / 2, Z / 2]),
                 ("box_wall_s", [X / 2 - t, t / 2, (Z - 2 * t) / 2], [0, -Y / 2 + t / 2, Z / 2])]
        parts += _tabs(w)
        ms = _distribute(parts, w.box_mass)
        for (n, h, p), m in zip(parts, ms):
            _box_geom(b, n, h, p, m, w.box_mu, [0.7, 0.55, 0.35, 1])
        ch = np.array(w.contents_half, float)
        cyw = float(c.obj_yaw)                                   # contents_xy is in the BOX frame: rotate it by the crate's start yaw (identical at yaw 0); the block turns with the crate
        cxy = (c.obj_xy[0] + np.cos(cyw) * w.contents_xy[0] - np.sin(cyw) * w.contents_xy[1], c.obj_xy[1] + np.sin(cyw) * w.contents_xy[0] + np.cos(cyw) * w.contents_xy[1])
        cb = W.add_body(name="contents", pos=[cxy[0], cxy[1], c.counter_top + c.drop_eps + t + ch[2] + 1e-4])
        if cyw != 0.0:
            cb.quat = [float(np.cos(cyw / 2)), 0.0, 0.0, float(np.sin(cyw / 2))]
        cb.add_freejoint(name="contents_free")
        cb.add_geom(name="contents_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(ch), mass=w.contents_kg,
                    friction=[w.contents_mu, *FRIC], contype=1, conaffinity=1, rgba=[0.3, 0.3, 0.8, 1])
        if w.shelf:
            x0, x1 = w.shelf_x
            W.add_geom(name="shelf", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, w.shelf_yhalf, w.shelf_t / 2],
                       pos=[(x0 + x1) / 2, w.shelf_yc, w.shelf_top - w.shelf_t / 2], contype=1, conaffinity=1,
                       friction=[w.shelf_mu, *FRIC], rgba=[0.6, 0.5, 0.4, 1])
    if tuple(float(v) for v in getattr(world, "base_dpose", (0.0, 0.0, 0.0))) != (0.0, 0.0, 0.0):
        apply_base_pose(spec, world.base_dpose)
    return spec



def apply_base_pose(spec, base_pose):
    """THE spec edit that moves the robot base (the one implementation: nyu_hold base_pose, build_spec of a world with base_dpose, the swerve scene through it).
    base_pose = (dx, dy, dyaw_deg): T' = Trans(dx, dy) . Rot_z(dyaw about the base geometry centre backends/scenes/base_geometry.base_geometry()[0]) . T0 on body "base" (pos, quat; MODEL).
    The pose T0 is the one the spec compiles to now (a spec that was moved before is moved again, additively)."""
    from world_model.v2.backends.scenes.base_geometry import base_geometry
    dx, dy, dyaw = (float(v) for v in base_pose)
    m0 = spec.compile()
    bid = m0.body("base").id
    assert int(m0.body_parentid[bid]) == 0, "body 'base' is not a child of the world body"
    p0, q0 = m0.body_pos[bid].copy(), m0.body_quat[bid].copy()
    c = np.asarray(base_geometry()[0], float)[:2]
    a = np.deg2rad(dyaw)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = p0.copy()
    p[:2] = c + R @ (p0[:2] - c) + np.array([dx, dy])
    b = spec.body("base")
    b.pos = p.tolist()
    b.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    b.quat = _qmul(_qz(dyaw), q0).tolist()
    return spec


def compose(world):
    return PS.apply_sim_defaults(build_spec(world).compile())


def settle(m, d, seconds=1.0):
    """step with the arms' position servos as in pan.scene.settle; returns the displacement of `obj` [m]."""
    mujoco.mj_forward(m, d)
    b = m.body("obj").id
    p0 = d.xpos[b].copy()
    for _ in range(int(seconds / m.opt.timestep)):
        PS.step(m, d)
    return float(np.linalg.norm(d.xpos[b] - p0))


def _free_bodies(m):
    return [m.body("obj").id] + [b for b in range(m.nbody) if (m.body(b).name.startswith("cup") or m.body(b).name in ("contents", "lid"))]



def object_truth(m, d):
    """Truth in the obj frame at obj_ref.  empty = tray / box shell alone; contents = mugs incl. fills / the block."""
    ob = m.body("obj").id
    R = d.xmat[ob].reshape(3, 3); o = d.site_xpos[m.site("obj_ref").id]
    to_obj = lambda p: R.T @ (np.asarray(p) - o)
    m_e, c_e = float(m.body_mass[ob]), to_obj(d.xipos[ob])
    lid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "lid")
    if lid >= 0:                                               # pot: the loose lid belongs to the empty object
        ml = float(m.body_mass[lid])
        c_e = (m_e * c_e + ml * to_obj(d.xipos[lid])) / (m_e + ml)
        m_e += ml
    cb = [b for b in range(m.nbody) if m.body(b).name.startswith("cup") or m.body(b).name == "contents"]
    ms = np.array([m.body_mass[b] for b in cb]); cs = np.array([to_obj(d.xipos[b]) for b in cb]).reshape(-1, 3)
    m_c = float(ms.sum()); c_c = (ms[:, None] * cs).sum(0) / m_c if m_c > 0 else np.zeros(3)
    tot = m_e + m_c
    return dict(empty_mass=m_e, empty_com=c_e, contents_mass=m_c, contents_com=c_c, total_mass=tot,
                total_com=(m_e * c_e + m_c * c_c) / tot)

