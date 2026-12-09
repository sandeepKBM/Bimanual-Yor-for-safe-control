"""The house baseline's arm controllers (SIMULATION ONLY): thin drivers around the unmodified FL-MPC.  house/phase1.py and phase2.py
re-export them under their old names (P1.Ctl, P1.FL_KW, P1.geom_class, P2.Ctl2, P2.TILT_MAX, P2.CONE_FACETS).

  Ctl    holds q_hold for both arms, applies qfrc_applied (phase1)
  Ctl2   Ctl + the tray tilt cone and an optional per-joint torque box (phase2)
"""
from __future__ import annotations

import numpy as np
import mujoco

from world_model.v2.core import contracts as CT

FL_KW = dict(NC=4, L=8, W_POS_EGO=3000.0, W_VEL_EGO=15.0)     # same as latent_hj.scenario.FL_KW
TILT_MAX = 0.10          # rad, FL-MPC tray tilt bound (scenario.py uses 0.10 box / 0.30 cone)
CONE_FACETS = 8


def geom_class(m):
    """geom -> 'L','R' (arm links+fingers), 'B' (rest of YOR: base/lift/wheels), 'T' tray, 'P' ball, 'H' house."""
    cls = np.empty(m.ngeom, dtype="<U1")
    root = m.body("yor_root").id
    bcls = {}
    for b in range(m.nbody):
        nm = m.body(b).name or ""
        x = b
        under = False
        while x > 0:
            if x == root:
                under = True
                break
            x = int(m.body_parentid[x])
        if nm == "tray":
            bcls[b] = "T"
        elif nm == "ball":
            bcls[b] = "P"
        elif under:
            bcls[b] = "L" if nm.startswith("left_arm_") else ("R" if nm.startswith("right_arm_") else "B")
        else:
            bcls[b] = "H"
    for g in range(m.ngeom):
        cls[g] = bcls[int(m.geom_bodyid[g])]
    return cls


class Ctl(CT.Controller):
    """Thin driver around the unmodified FLMPC: holds q_hold for both arms, applies qfrc_applied."""

    def __init__(self, C, dt_ctrl=None):
        from world_model.v2.controllers.flmpc import mpc_fl  # 2026-11-03: package (was sys.path `import mpc_fl`)
        import sim_common as sc
        self.sc, self.m = sc, C.m
        # arm description (backends/house/arms.ArmDesc, put on the rig by the scene builder); a container without one (build.compose: Piper) keeps the old code path
        self.arm = getattr(C, "arm", None)
        nv = 6 if self.arm is None else self.arm.nv
        self.pairs_fn = None if self.arm is None else self.arm.pairs(C.m)       # None = sim_common.all_pair_barriers (Piper keypoints)
        if self.arm is None:
            self.lj, self.lq, self.ld = sc.joint_addrs(C.m, sc.LEFT_ARM_JOINTS)
            self.rj, self.rq, self.rd = sc.joint_addrs(C.m, sc.RIGHT_ARM_JOINTS)
        else:
            self.lj, self.lq, self.ld = sc.joint_addrs(C.m, self.arm.joints("left"))
            self.rj, self.rq, self.rd = sc.joint_addrs(C.m, self.arm.joints("right"))
        kw = dict(FL_KW)
        if self.arm is not None:
            kw.update(self.arm.flmpc_kw())
        if dt_ctrl is not None:
            kw["DT"] = dt_ctrl
        # FL-MPC implementation: 'py' (mpc_fl.FLMPC, default, unchanged) or 'rt' (RTFLMPC, exact Goldfarb-Idnani QP) via
        # env BIMANUAL_FLMPC_IMPL; the read-only monitor records feasible/fallback/table-row violations (qp_stats()).
        from world_model.v2.controllers.qp_safety import QPRecorder, StepMonitor, make_flmpc
        self.fl = make_flmpc(C.m, **kw)
        self.qpmon = StepMonitor.attach(self.fl)
        if self.fl.impl == "py":
            QPRecorder.install(mpc_fl.sc)          # the module FL-MPC resolves its QP from (flmpc._sc)
        NP = self.fl.NP
        self.qe_ref = np.tile(np.array(C.info["hold_q"]["left"]), (NP + 1, 1))
        self.qi_ref = np.tile(np.array(C.info["hold_q"]["right"]), (NP + 1, 1))
        self.z = np.zeros((NP + 1, nv))
        self.n_infeasible = 0

    def tau(self, d):
        # mj_forward first: after mj_step, d.qM / qfrc_bias / xpos are the PRE-integration values (one step stale) and
        # after mj_setState they are not restored at all; FLMPC reads them directly.  Forward makes the call a pure
        # function of (qpos, qvel, warmstart) -> bitwise restorable.
        mujoco.mj_forward(self.m, d)
        pairs = (self.pairs_fn or self.sc.all_pair_barriers)(self.m, d, self.ld, self.rd)
        te, ti, ok = self.fl.step(self.m, d, self.lq, self.ld, self.rq, self.rd,
                                  self.qe_ref, self.z, self.qi_ref, self.z, pairs)
        if not ok:
            self.n_infeasible += 1
        return te, ti

    def qp_stats(self):
        """Read-only solver/constraint report: this controller's StepMonitor (+ the process-wide py-path QPRecorder)."""
        from world_model.v2.controllers.qp_safety import QPRecorder
        out = self.qpmon.summary()
        if self.fl.impl == "py":
            out["py_qp"] = QPRecorder.summary()
        return out

    def state(self):
        return (self.fl.a_ego_prev.copy(), self.fl.a_int_prev.copy())

    def set_state(self, s):
        self.fl.a_ego_prev, self.fl.a_int_prev = s[0].copy(), s[1].copy()


class Ctl2(Ctl):
    """phase1.Ctl + tray tilt cone (and optional per-joint 8 Nm torque box through FLMPC.tau_max_vec)."""

    def __init__(self, C, tilt=True, tau_cap=None):
        super().__init__(C)
        self.lee = C.m.body("left_arm_gripper_base").id
        self.tilt = tilt
        if tau_cap is not None:
            # real-arm emulation: the sim arm has built-in gravcomp (FL-MPC's tau excludes gravity); the real feed-forward
            # must also carry gravity (hold-pose |qfrc_gravcomp| up to ~5.4 Nm), so the box on the FL part is 8 - |g|.
            mujoco.mj_forward(C.m, C.d)
            g = np.maximum(np.abs(C.d.qfrc_gravcomp[self.ld]), np.abs(C.d.qfrc_gravcomp[self.rd]))
            self.fl.tau_max_vec = np.maximum(float(tau_cap) - g, 0.5)

    def tau(self, d):
        mujoco.mj_forward(self.m, d)
        pairs = (self.pairs_fn or self.sc.all_pair_barriers)(self.m, d, self.ld, self.rd)
        kw = dict(left_ee_body=self.lee, tilt_max_rad=TILT_MAX, cup_cone_facets=CONE_FACETS) if self.tilt else {}
        te, ti, ok = self.fl.step(self.m, d, self.lq, self.ld, self.rq, self.rd,
                                  self.qe_ref, self.z, self.qi_ref, self.z, pairs, **kw)
        if not ok:
            self.n_infeasible += 1
        self.last_ok = ok
        return te, ti


# ------------------------------------------------------------------------------------------------- distances
