"""backends/episode_weld.py -- the rigid-weld equality constraint of a claw: set it to the CURRENT relative pose (on) or release it (off).
Shared by the episode classes (carry, pan); MuJoCo only."""
import mujoco
import numpy as np


def set_weld(m, d, i, on):
    if on:
        b1, b2 = m.eq_obj1id[i], m.eq_obj2id[i]
        R1 = d.xmat[b1].reshape(3, 3)
        qi, q = np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(qi, d.xquat[b1])
        mujoco.mju_mulQuat(q, qi, d.xquat[b2])
        m.eq_data[i, 0:3] = 0.0
        m.eq_data[i, 3:6] = R1.T @ (d.xpos[b2] - d.xpos[b1])
        m.eq_data[i, 6:10] = q
        m.eq_data[i, 10] = 1.0
    d.eq_active[i] = 1 if on else 0
