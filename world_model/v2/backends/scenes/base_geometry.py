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
