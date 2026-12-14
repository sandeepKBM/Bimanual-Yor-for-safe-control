"""The hold controller of the YOR-NERO tray hold (SIMULATION ONLY): a driver around the BASIC FL-MPC skill (flmpc.basic.FLMPCBasic, NV=7)
that holds q_hold for both arms.  nero/hold_test.py (the 5 s hold run) and the pan skills use it; hold_test re-exports Ctl and FL_KW.
"""
from __future__ import annotations

import numpy as np
import mujoco

from world_model.v2.robots.nero_arm import config as C
from world_model.v2.nero import adapters as A
from world_model.v2.core import contracts as CT

FL_KW = dict(NC=4, L=8, W_POS_EGO=3000.0, W_VEL_EGO=15.0, W_POS_INT=3000.0, W_VEL_INT=15.0)       # == house/phase1.FL_KW (== latent_hj.scenario.FL_KW) for the ego arm; USER 2026-12-10 ("everywhere okay"): the interaction arm has the ego arm's weights (was FLMPC's 600 / 8)


class _MeasureOnlyPairs:
    """Callers still write `self.pairs(d)`; the basic tracker has no clearance rows, so calling returns [] (nothing is built or passed).
    `.min_h(d)` etc. delegate to a lazily built A.PairBarriers (MEASUREMENT only, e.g. hold_test's min proxy distance)."""

    def __init__(self, m):
        self._m, self._pb = m, None

    def __call__(self, d):
        return []

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if self._pb is None:
            self._pb = A.PairBarriers(self._m)
        return getattr(self._pb, name)


class Ctl(CT.Controller):
    """Driver around the BASIC FL-MPC skill (flmpc.basic.FLMPCBasic, NV=7): holds q_hold for both arms."""

    def __init__(self, m, hold_q, tau_vec, **kw):
        from world_model.v2.controllers.flmpc.basic import FLMPCBasic  # the only FL-MPC entry the research stack may use (USER 11-09)
        self.m = m
        self.lq, self.ld = A.arm_addrs(m, "left")
        self.rq, self.rd = A.arm_addrs(m, "right")
        k = dict(FL_KW)
        k["qd_max"] = np.radians(np.asarray(C.MANUAL["joint_speed_deg_s"], float))   # OFFICIAL config.MANUAL (NERO manual), rad/s; the tracker has no default
        k.update(kw)
        from world_model.v2.nero import fl_log as FLL
        self.fl = FLL.recording_class(FLMPCBasic)(m, NV=C.N_ARM, tau_max_vec=tau_vec, **k)   # 11-03 F2: logging subclass, step() logic unchanged
        NP = self.fl.NP
        self.qe_ref = np.tile(np.array(hold_q["left"]), (NP + 1, 1))
        self.qi_ref = np.tile(np.array(hold_q["right"]), (NP + 1, 1))
        self.z = np.zeros((NP + 1, C.N_ARM))
        self.pairs = _MeasureOnlyPairs(m)
        self.n_infeasible = 0
        self.n_fallback = 0
        self.rec = self.fl._rec = FLL.FLRecorder(m, self.fl, tau_vec)   # 11-03 F2: fallback counters + true residuals (logging only)

    def tau(self, d):
        mujoco.mj_forward(self.m, d)           # qM / qfrc_bias / xpos are stale after mj_step otherwise
        pairs = self.pairs(d)
        te, ti, ok = self.fl.step(self.m, d, self.lq, self.ld, self.rq, self.rd,
                                  self.qe_ref, self.z, self.qi_ref, self.z, pairs)
        if not ok:
            self.n_infeasible += 1
        if self.fl.last_fallback:
            self.n_fallback += 1
        return te, ti
