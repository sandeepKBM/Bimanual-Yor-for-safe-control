"""robots/nero_arm/chain_kin.py -- pose helpers of a two-arm hold: the TCP target for an object offset and the FK check of chosen joint configurations.
Pure kinematics (numpy + the arm object's fk); the closed-chain planner and the motion rows both use them.  SIMULATION ONLY.
"""
from __future__ import annotations

import numpy as np


def tcp_pose(T0, off):
    """the grasp TCP pose T0 (4x4) translated by the object offset `off` (3,): the hold is a weld, so the TCP moves with the object."""
    T = T0.copy()
    T[:3, 3] = T0[:3, 3] + off
    return T


def fk_check(arm, T0, offs, q):
    """MuJoCo FK of every chosen configuration vs the target pose (position miss [m], rotation miss [rad])."""
    pe, re = np.zeros(len(offs)), np.zeros(len(offs))
    for i in range(len(offs)):
        T = arm.fk(q[i])
        Tt = tcp_pose(T0, offs[i])
        pe[i] = np.linalg.norm(T[:3, 3] - Tt[:3, 3])
        dR = Tt[:3, :3].T @ T[:3, :3]
        re[i] = np.arctan2(np.linalg.norm([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2, (np.trace(dR) - 1) / 2)
    return pe, re


def rotvec_err(R, R0):
    """world-frame small rotation vector taking R to R0 (R0 R^T)."""
    E = R0 @ R.T
    return 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
