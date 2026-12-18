"""cart_dev.py -- the CARTESIAN deviation of the executed motion from its planned path (review 2026-12-10).  SIMULATION: it reads the sim's MjData (truth).

Definition: points = the 8 corners of the local AABB of every collision geom of the robot (chassis, carriage, both arms, gripper); the AABB corners bound every point of the geom's hull (a rigid displacement is convex in the
point).  For a measured whole-body state x (base pose, lift, active-arm joints; the idle arm and the fingers as they are) and the dense planned path {x*_s}:

    dev(x) = min over s in a window around the clock of ( max over points k of || p_k(x) - p_k(x*_s) || )          [m]

= the smallest Cartesian distance by which the robot's hull points are off the swept planned path.  The planned clearance at x*_s then shrinks by at most dev(x) (triangle inequality per point pair).  This replaces the
max of 11 weighted components (not a Cartesian bound: a link's deviation can reach their sum).
"""
from __future__ import annotations

import mujoco
import numpy as np

ROOT_BODY = "yor_root"
DENSE_STEP = 0.01          # ASSUMED (a numerical resolution of the reference, not a bound): max-norm step [m, rad] between dense reference samples


class CartDeviation:
    def __init__(self, sim, arm):
        m = sim.m
        self.sim, self.m, self.arm = sim, m, arm
        root = m.body(ROOT_BODY).id
        sub = {b for b in range(m.nbody) if self._under(m, b, root)}
        gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.geoms = np.array(gs, int)
        c, h = m.geom_aabb[self.geoms, :3], m.geom_aabb[self.geoms, 3:]
        sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)           # (8, 3)
        self.corners = c[:, None, :] + h[:, None, :] * sg[None, :, :]                                    # (G, 8, 3) in the geom frame
        # the gripper group: every geom below the active arm's gripper base (palm, jaws, fingers) is carried RIGIDLY with the gripper base at its CURRENT relative configuration: the jaws closing / opening is the
        # gripper's own motion, not path tracking.  The group's points are compared in the gripper base's frame, so they still carry the arm's joint error at the fingertip lever.
        self.gb = m.body(f"{arm}_arm_gripper_base").id
        gsub = {b for b in range(m.nbody) if self._under(m, b, self.gb)}
        gm_ = np.array([int(m.geom_bodyid[g]) in gsub for g in self.geoms], bool)
        self.gmask = np.repeat(gm_, 8)                                                                   # per point (8 per geom)
        self.scr = mujoco.MjData(m)
        self.jq = [int(m.jnt_qposadr[m.joint(f"{arm}_arm_joint{i}").id]) for i in range(1, 8)]
        self.slider_q = list(sim.slider_q)
        self.ref = None

    @staticmethod
    def _under(m, b, root):
        while True:
            if b == root:
                return True
            if b == 0:
                return False
            b = int(m.body_parentid[b])

    def _points(self, d):
        xp = d.geom_xpos[self.geoms]                                  # (G, 3)
        xm = d.geom_xmat[self.geoms].reshape(-1, 3, 3)                # (G, 3, 3)
        return (np.einsum("gij,gcj->gci", xm, self.corners) + xp[:, None, :]).reshape(-1, 3)

    def _fk(self, base, lift, q_arm):
        d = self.scr
        d.qpos[:] = self.sim.d.qpos
        d.mocap_pos[0] = (float(base[0]), float(base[1]), 0.0)
        d.mocap_quat[0] = _yaw_quat(float(base[2]))
        cur = np.array([self.sim.d.qpos[q] for q in self.slider_q], float)          # the telescope has two sliders that share the height: keep their current ratio (equal when at rest)
        w = cur / cur.sum() if abs(float(cur.sum())) > 1e-6 else np.full(len(cur), 1.0 / len(cur))
        for q, wk in zip(self.slider_q, w):
            d.qpos[q] = float(lift) * float(wk)
        for a, q in zip(self.jq, q_arm):
            d.qpos[a] = float(q)
        mujoco.mj_kinematics(self.m, d)
        return self._points(d), d.xpos[self.gb].copy(), d.xmat[self.gb].reshape(3, 3).copy()

    def set_reference(self, base, lift, arm, param, lever=(1.0, 1.0, 0.586, 1.0)):
        """the dense reference.  base (n, 3), lift (n,), arm (n, 7): the waypoints; param (n,): their clock (time for the transit, segment index for a leg).  Dense samples every DENSE_STEP in the max-norm of the weighted change
        (base xy m, yaw rad * 0.586, lift m, arm rad)."""
        base, lift, arm, param = (np.asarray(a, float) for a in (base, lift, arm, param))
        P, S, prm = [], [], []
        for i in range(len(base) - 1):
            ch = max(float(np.hypot(*(base[i + 1, :2] - base[i, :2]))), 0.586 * abs(float(base[i + 1, 2] - base[i, 2])), abs(float(lift[i + 1] - lift[i])), float(np.abs(arm[i + 1] - arm[i]).max()))
            n = max(1, int(np.ceil(ch / DENSE_STEP)))
            for j in range(n):
                f = j / n
                prm.append(param[i] + f * (param[i + 1] - param[i]))
                S.append((base[i] + f * (base[i + 1] - base[i]), float(lift[i] + f * (lift[i + 1] - lift[i])), arm[i] + f * (arm[i + 1] - arm[i])))
        prm.append(param[-1])
        S.append((base[-1], float(lift[-1]), arm[-1]))
        self._S = S
        fk = [self._fk(b, h, q) for b, h, q in S]
        self.ref_pts = np.stack([f[0] for f in fk])                             # (Ns, K, 3)
        self.ref_gt = np.stack([f[1] for f in fk])                              # (Ns, 3) gripper base position
        self.ref_gR = np.stack([f[2] for f in fk])                              # (Ns, 3, 3)
        self.ref_param = np.array(prm)

    def ref_min_h(self, pb):
        """diagnostic: the minimum over the dense reference of the controller's arm-arm HOCBF row value (pb = nero adapters.PairBarriers); the QP holds the row >= its H_MARGIN, so a reference below it is not followable."""
        d = self.scr
        hs = []
        for b, h, q in self._S:
            self._fk(b, h, q)
            hs.append(pb.min_h(d))
        return float(min(hs))

    def deviation(self, param_now, window):
        """dev(x) for the sim's current state; the reference samples with |param - param_now| <= window."""
        mk = np.abs(self.ref_param - float(param_now)) <= window
        if not mk.any():
            mk = np.ones(len(self.ref_param), bool)
        d = self.sim.d
        P = self._points(d)
        tm, Rm = d.xpos[self.gb], d.xmat[self.gb].reshape(3, 3)
        loc = (P[self.gmask] - tm) @ Rm                                        # the group's points in the gripper base frame (measured)
        ref = self.ref_pts[mk].copy()
        ref[:, self.gmask, :] = np.einsum("sij,kj->ski", self.ref_gR[mk], loc) + self.ref_gt[mk][:, None, :]
        dist = np.linalg.norm(ref - P[None, :, :], axis=2).max(axis=1)
        return float(dist.min())


def _yaw_quat(yaw):
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)])
