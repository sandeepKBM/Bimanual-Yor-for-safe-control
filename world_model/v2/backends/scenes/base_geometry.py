"""The swerve variant's base geometry (MODEL, read from the compiled MJCF): the rotation centre the base pose turns about and the floor height.
Both scene builders (backends/scenes/base_scene.py, backends/scenes/contents.py) read it from here."""
from __future__ import annotations

import functools

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import build_variant as BV


@functools.lru_cache(maxsize=1)
def base_geometry():
    """(rotation centre xy, floor z) of the swerve variant at its XML pose: MODEL, read from the compiled model."""
    m = mujoco.MjModel.from_xml_string(BV.variant_xml(base="swerve"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    P = np.array([d.xanchor[m.joint(f"{n}_steer").id] for n in ("front_left", "back_left", "front_right", "back_right")])
    zs = []
    for h in ("MK4_Colson_Hub_4_X_1.5", "MK4_Colson_Hub_4_X_1.5_2", "MK4_Colson_Hub_4_X_1.5_3", "MK4_Colson_Hub_4_X_1.5_4"):
        g = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == h and m.geom_contype[g] | m.geom_conaffinity[g]][0]
        me = m.geom_dataid[g]
        vs = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]]
        zs.append((vs @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())
    return P[:, :2].mean(0), float(np.mean(zs))


HUBS = ("MK4_Colson_Hub_4_X_1.5", "MK4_Colson_Hub_4_X_1.5_2", "MK4_Colson_Hub_4_X_1.5_3", "MK4_Colson_Hub_4_X_1.5_4")


@functools.lru_cache(maxsize=1)
def wheel_cylinders():
    """the round tyre that replaces each wheel's collision mesh in contact (USER 2026-12-03 "Change wheel contact"; MODEL, read from the compiled MJCF):
    the YOR collision mesh is a 72-facet prism (its convex hull, which MuJoCo collides with), and rolling over the facets drives a 72-per-revolution
    oscillation of the base (docs/status/base_peak_diag_2026-12-03.md).  Per hub: {hub body: dict(geom = the collision mesh geom's name, pos, quat
    (body frame; the cylinder's z axis = the mesh's narrowest extent, the wheel axle), radius = the largest distance of a mesh vertex from the axle
    (the hull's circumradius: the lowest point of the round tyre at rest = the lowest vertex the floor height is set to, base_geometry), half_length =
    half the mesh's extent along the axle, and the contact parameters of the mesh geom (copied unchanged))}."""
    m = mujoco.MjModel.from_xml_string(BV.variant_xml(base="swerve"))
    out = {}
    for h in HUBS:
        g = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == h and m.geom_contype[g] | m.geom_conaffinity[g]][0]
        me = m.geom_dataid[g]
        vs = np.array(m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]], float)
        lo, hi = vs.min(0), vs.max(0)
        ax = int(np.argmin(hi - lo))                                    # the axle: the narrowest extent of the wheel mesh
        c = (lo + hi) / 2.0
        others = [i for i in range(3) if i != ax]
        r = float(np.max(np.hypot(vs[:, others[0]] - c[others[0]], vs[:, others[1]] - c[others[1]])))
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        e = np.zeros(3)
        e[ax] = 1.0
        q_ax = np.zeros(4)
        mujoco.mju_quatZ2Vec(q_ax, e)                                    # cylinder z -> the axle, in the mesh geom frame
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, m.geom_quat[g], q_ax)
        out[h] = dict(geom=m.geom(g).name, pos=(m.geom_pos[g] + R @ c).tolist(), quat=q.tolist(), radius=r, half_length=float((hi - lo)[ax] / 2.0),
                      contype=int(m.geom_contype[g]), conaffinity=int(m.geom_conaffinity[g]), condim=int(m.geom_condim[g]), priority=int(m.geom_priority[g]),
                      friction=m.geom_friction[g].tolist(), solref=m.geom_solref[g].tolist(), solimp=m.geom_solimp[g].tolist(),
                      solmix=float(m.geom_solmix[g]), margin=float(m.geom_margin[g]), gap=float(m.geom_gap[g]), group=int(m.geom_group[g]))
    return out
