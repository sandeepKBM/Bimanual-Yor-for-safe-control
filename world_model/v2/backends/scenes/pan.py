"""backends/scenes/pan.py -- MuJoCo builder of the pan-serving scene: YOR-NERO + table + stove pad + a light 3D-printed PLA pan with a
designed handle + loose food beads + a PLA spatula + a serving plate.  SIMULATION ONLY.  The parameters and the pan geometry are the spec in
core/worlds/pan.py; this module turns them into an MjSpec and holds the stepping / settling helpers.

USER 10-28: the pan is a light 3D-printed plastic (PLA) pan, so the NERO claw can plausibly hold it; the hidden food
amount then decides whether the grip holds (that is the regime the claims need).

Geometry is built from exact MuJoCo primitives (disk bottom = cylinder, wall = N box segments, handle = box), so contact is exact
(no convex decomposition).  Mass and inertia come from geometry x PLA density (MuJoCo computes them per geom).  Food = N free
spheres; amount and position are the hidden parameters.  Grasp: left claw pinches the handle top/bottom
(jaw axis z), approaching along -y from the handle end; the site `pan_handle_grasp` marks the pinch point.

    python -m world_model.v2.nero.pan.scene [--food-n 8] [--food-mass 0.02] [--settle 2.0] [--reach] [--render out.png]
"""
from __future__ import annotations

import argparse
import dataclasses
import json

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import config as C
from world_model.v2.robots.nero_arm import build_variant as BV
from world_model.v2.core.worlds.pan import *                       # noqa: F401,F403  (the spec: PanParams, ASSUMED, G, ...)
from world_model.v2.core.worlds.pan import (ASSUMED, ASSUMED_COVERED, G, HANDLE_T, PanParams, _axis_angle_z, _pan_local,  # noqa: F401
                                            handle2_local)

SCENE_OUT = C.scene_path("yor_nero_pan")
_GEOM_TYPE = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}   # spec geom type name -> MuJoCo enum


def build_spec(p: PanParams | None = None):
    """-> MjSpec (not yet compiled)."""
    p = p or PanParams()
    tau = C.tau_limits(p.tau_preset)
    spec = mujoco.MjSpec.from_string(BV.variant_xml(lift=False, gravcomp=p.gravcomp, tau=tau))
    W = spec.worldbody
    W.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    tab = np.array(p.table_half, float)
    cx, cy = p.table_centre_xy
    W.add_geom(name="pan_table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(tab), pos=[cx, cy, p.table_top_z - tab[2]],
               contype=1, conaffinity=1, friction=[p.table_mu, 0.005, 0.0001], rgba=[0.55, 0.45, 0.35, 1])
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):   # visual legs
        W.add_geom(name=f"pan_table_leg{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, (p.table_top_z - 2 * tab[2]) / 2],
                   pos=[cx + sx * (tab[0] - 0.03), cy + sy * (tab[1] - 0.03), (p.table_top_z - 2 * tab[2]) / 2],
                   contype=0, conaffinity=0, rgba=[0.4, 0.35, 0.3, 1])
    px, py = p.pan_centre_xy
    W.add_geom(name="stove_pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(p.stove_half),
               pos=[px, py, p.table_top_z + p.stove_half[2]], contype=1, conaffinity=1,
               friction=[p.table_mu, 0.005, 0.0001], rgba=[0.15, 0.15, 0.15, 1])
    if p.with_plate:
        W.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[p.plate_radius, p.plate_h / 2, 0],
                   pos=[p.plate_centre_xy[0], p.plate_centre_xy[1], p.table_top_z + p.plate_h / 2], contype=1, conaffinity=1,
                   friction=[p.table_mu, 0.005, 0.0001], rgba=[0.95, 0.95, 0.92, 1])

    # pan (free body, PLA density -> mass/inertia from geometry)
    pan = W.add_body(name="pan", pos=[px, py, p.pan_base_z() + 1e-4])
    pan.add_freejoint(name="pan_free")
    geoms, grasp = _pan_local(p)
    for g in geoms:
        pan.add_geom(name=g["name"], type=_GEOM_TYPE[g["type"]], size=g["size"], pos=g["pos"], quat=g["quat"], density=p.pla_density,
                     friction=[p.pan_mu, 0.005, 0.0001], contype=1, conaffinity=1,
                     rgba=[0.2, 0.45, 0.8, 1] if not g["name"].startswith("pan_handle") else [0.15, 0.3, 0.6, 1])
    pan.add_site(name="pan_handle_grasp", pos=list(grasp), size=[0.006, 0, 0], rgba=[1, 0.2, 0.2, 1])
    if p.handle2_len > 0:
        pan.add_site(name="pan_handle2_grasp", pos=list(handle2_local(p)), size=[0.006, 0, 0], rgba=[1, 0.2, 0.2, 1])
    pan.add_site(name="pan_centre", pos=[0, 0, p.pan_bottom_t], size=[0.004, 0, 0], rgba=[0.2, 1, 0.2, 1])

    # food beads: hidden amount and position (seeded positions inside the pan, resting on the bottom)
    rng = np.random.default_rng(p.food_seed)
    for i in range(p.food_n):
        for _ in range(200):
            r, a = p.food_spread * np.sqrt(rng.random()), 2 * np.pi * rng.random()
            xy = np.array([r * np.cos(a), r * np.sin(a)])
            if i == 0 or all(np.linalg.norm(xy - q) > 2.05 * p.food_radius for q in _placed):
                break
        _placed = ([] if i == 0 else _placed) + [xy]
        b = W.add_body(name=f"food{i}", pos=[px + xy[0], py + xy[1],
                                            p.pan_base_z() + p.pan_bottom_t + p.food_radius + 1e-3])
        b.add_freejoint(name=f"food{i}_free")
        b.add_geom(name=f"food{i}_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[p.food_radius, 0, 0], mass=p.food_mass,
                   friction=[p.food_mu, 0.005, 0.0001], contype=1, conaffinity=1, rgba=[0.85, 0.6, 0.2, 1])

    if p.with_spatula:
        _add_spatula(W, p)
    return spec


def _add_spatula(W, p):
    # spatula (PLA): handle + thin blade on two narrow rests near the right arm (top-down claw, fingers straddle the handle)
    sx, sy = p.spatula_centre_xy
    hl, hw, ht = p.spatula_handle
    bl, bw, bt = p.spatula_blade
    rl, rw, rh = p.spatula_rest
    for nm, rx in (("spatula_rest_handle", sx - hl / 2 + rl / 2 + 0.005), ("spatula_rest_blade", sx + hl / 2 + bl / 2)):
        W.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=[rl / 2, rw / 2, rh / 2], pos=[rx, sy, p.table_top_z + rh / 2],
                   contype=1, conaffinity=1, friction=[p.table_mu, 0.005, 0.0001], rgba=[0.3, 0.3, 0.3, 1])
    sp = W.add_body(name="spatula", pos=[sx, sy, p.table_top_z + rh + ht / 2 + 1e-4])
    sp.add_freejoint(name="spatula_free")
    sp.add_geom(name="spatula_handle", type=mujoco.mjtGeom.mjGEOM_BOX, size=[hl / 2, hw / 2, ht / 2], density=p.pla_density,
                friction=[p.pan_mu, 0.005, 0.0001], rgba=[0.9, 0.4, 0.2, 1])
    sp.add_geom(name="spatula_blade", type=mujoco.mjtGeom.mjGEOM_BOX, size=[bl / 2, bw / 2, bt / 2], density=p.pla_density,
                pos=[hl / 2 + bl / 2, 0, -ht / 2 + bt / 2], friction=[p.pan_mu, 0.005, 0.0001], rgba=[0.9, 0.4, 0.2, 1])
    sp.add_site(name="spatula_grasp", pos=[0.02, 0, 0], size=[0.005, 0, 0], rgba=[1, 0.2, 0.2, 1])


def apply_sim_defaults(m):
    """11-01 USER: the pan/pot scenes run the NERO claws at config.claw_default() (40 N; MJCF says 10 N). In memory only."""
    f = float(C.claw_default())
    for s in C.SIDES:
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_arm_gripper_pos")
        if a >= 0:
            m.actuator_forcerange[a] = (-f, f)
    return m


def step(m, d, nsub=None):
    """one control step of m.opt.timestep as nsub physics substeps (applied torque/ctrl held). nsub None = config.substeps_default()."""
    n = C.substeps_default() if nsub is None else int(nsub)
    if n <= 1:
        mujoco.mj_step(m, d)
        return
    dt = m.opt.timestep
    m.opt.timestep = dt / n
    try:
        for _ in range(n):
            mujoco.mj_step(m, d)
    finally:
        m.opt.timestep = dt


def compose(p: PanParams | None = None, dt: float | None = None):
    spec = build_spec(p)
    m = spec.compile()
    if dt is not None:
        m.opt.timestep = dt
    return apply_sim_defaults(m)


def write_mjcf(p: PanParams | None = None, path=SCENE_OUT):
    spec = build_spec(p)
    spec.compile()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.to_xml())
    return path


def handle_moment(m, d):
    """Gravity moment [Nm] the claw must resist at the pinch point, about the horizontal axis normal to the handle, for the pan +
    every food bead whose centre is inside the pan footprint (current state).  Also returns the masses used."""
    pan = m.body("pan").id
    gp = d.site_xpos[m.site("pan_handle_grasp").id]
    hb = m.geom("pan_handle").id
    ax = d.geom_xmat[hb].reshape(3, 3)[:, 0]                                 # handle long axis (box local x)
    ax[2] = 0.0; ax /= np.linalg.norm(ax)
    centre = d.site_xpos[m.site("pan_centre").id]
    m_pan = float(m.body_mass[pan]); com_pan = d.xipos[pan]
    tot = m_pan * G * float(np.dot(gp - com_pan, ax))
    m_food, inside = 0.0, 0
    for i in range(m.nbody):
        nm = m.body(i).name
        if nm.startswith("food"):
            c = d.xpos[i]
            if np.linalg.norm((c - centre)[:2]) < 0.12:
                mf = float(m.body_mass[i]); m_food += mf; inside += 1
                tot += mf * G * float(np.dot(gp - c, ax))
    return dict(moment_Nm=tot, m_pan=m_pan, m_food_in_pan=m_food, beads_in_pan=inside,
                lever_pan_com_m=float(np.dot(gp - com_pan, ax)))


def settle(m, d, seconds=2.0):
    mujoco.mj_forward(m, d)
    pan = m.body("pan").id
    p0 = d.xpos[pan].copy()
    for _ in range(int(seconds / m.opt.timestep)):
        step(m, d)
    return float(np.linalg.norm(d.xpos[pan] - p0))


def reach_report(m, d, lift=0.08, n_sol=8, seeds=40):
    """Can the left claw reach the handle pinch (approach -y, jaw z) at rest and lifted by `lift`; right claw the spatula grasp
    (approach -z top-down, jaw y = across the handle).  Uses nero.ik.ArmIK.collect (7-DoF, posture nullspace)."""
    from world_model.v2.nero.ik import ArmIK
    out = {}
    gp = d.site_xpos[m.site("pan_handle_grasp").id].copy()
    left = ArmIK(m, "left")
    for tag, z in (("handle_rest", 0.0), ("handle_lifted", lift)):
        sols = left.collect(gp + [0, 0, z], np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), n_sol=n_sol, seeds=seeds)
        out[tag] = dict(target=(gp + [0, 0, z]).round(4).tolist(), n_solutions=len(sols))
    sg = d.site_xpos[m.site("spatula_grasp").id].copy()
    right = ArmIK(m, "right")
    sols = right.collect(sg + [0, 0, 0.0], np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0]), n_sol=n_sol, seeds=seeds)
    out["spatula"] = dict(target=sg.round(4).tolist(), n_solutions=len(sols))
    return out


def render(m, d, path, w=640, h=480):
    r = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.45, -0.25, 0.82]; cam.distance, cam.azimuth, cam.elevation = 1.1, 200, -35
    r.update_scene(d, camera=cam)
    img = r.render()
    import imageio.v2 as iio
    iio.imwrite(path, img)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--food-n", type=int, default=ASSUMED["food_n"])
    ap.add_argument("--food-mass", type=float, default=ASSUMED["food_mass"])
    ap.add_argument("--food-seed", type=int, default=0)
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--reach", action="store_true")
    ap.add_argument("--render", default=None)
    ap.add_argument("--write", action="store_true", help=f"write {SCENE_OUT}")
    a = ap.parse_args(argv)
    p = PanParams(food_n=a.food_n, food_mass=a.food_mass, food_seed=a.food_seed)
    m = compose(p)
    d = mujoco.MjData(m)
    drift = settle(m, d, a.settle)
    rep = dict(params=dataclasses.asdict(p), nbody=m.nbody, nv=m.nv, timestep=m.opt.timestep,
               pan_settle_drift_m=drift, moment=handle_moment(m, d),
               claw_effort_N=C.GRIPPER_EFFORT)
    if a.reach:
        rep["reach"] = reach_report(m, d)
    if a.render:
        rep["render"] = str(render(m, d, a.render))
    if a.write:
        rep["wrote"] = str(write_mjcf(p))
    print(json.dumps(rep, default=lambda o: list(o) if isinstance(o, tuple) else str(o), indent=1))

