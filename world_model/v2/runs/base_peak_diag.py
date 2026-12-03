"""runs/base_peak_diag.py -- where the achieved base acceleration peaks come from (SIMULATION ONLY, CPU; Part C step 1 diagnosis).

  python -m world_model.v2.runs.base_peak_diag light|heavy --task tray6|box --level L1|L2|L3 --out DIR [--follower path|mpc]
  (--follower mpc: the route is driven by controllers/base_mpc.MPCFollower with the level's numbers as the command box)

Runs the G0 loaded route of runs/base_smoke.py (envs/table_behind/base_episode.run_loaded, unchanged) with one extra read-only step hook that logs,
per 5 ms step: time, route phase, commanded body twist (SwerveBase._v), measured base velocity (freejoint qvel), steer error |th_cmd - steer| per
module, wheel reversals, drive-command clipping.  Achieved acceleration uses the G0Monitor filter (|v(t) - v(t - 0.05 s)| / 0.05 s).  Writes
DIR/<task>_<kind>_<level>.npz (the series) and prints a JSON summary: the top achieved peaks (>= 0.2 s apart), each with the commanded acceleration
in the same window, the steer error and reversals within +-0.1 s, and the time from the phase start / to the phase end.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from world_model.v2.envs.table_behind import base_episode as BE
from world_model.v2.envs.table_behind.worlds import heaviest_seed, task_world

WIN = 10                    # steps: the G0Monitor 0.05 s window (BE.G0Monitor.SMOOTH)
NEAR_S = 0.1                # s: window around a peak for steer error / reversals
TOP = 8                     # peaks reported per run
SEP_S = 0.2                 # s: minimum spacing of reported peaks


class StepLog:
    """read-only step hook; finds the base driver among the episode's hooks on the first call."""

    def __init__(self, ep, box=None):
        self.ep, self.drv, self.rows, self.on, self.box, self.ki = ep, None, [], False, box, None
        m = ep.m
        self.dof = m.jnt_dofadr[m.joint("floating_base").id]

    def __call__(self, ep):
        if self.drv is None:
            self.drv = next((h for h in ep.step_hooks if hasattr(h, "sb") and hasattr(h, "phase")), None)
            if self.drv is None:
                return
            if self.ki is not None:
                self.drv.sb.lim = __import__("dataclasses").replace(self.drv.sb.lim, ki_wheel=float(self.ki))
            if self.box is not None:                         # --follower mpc: the base MPC at the level's own numbers (same box as the PathFollower)
                from world_model.v2.controllers import base_mpc as BM_
                self.drv.make_follower = lambda sb: BM_.MPCFollower(sb, self.box)
        if not getattr(self.drv, "active", False):
            return
        sb, d = self.drv.sb, ep.d
        q = d.qvel[self.dof:self.dof + 6]
        yaw = float(sb.pose()[2])
        c, s = np.cos(yaw), np.sin(yaw)
        vcmd_w = np.array([c * sb._v[0] - s * sb._v[1], s * sb._v[0] + c * sb._v[1], sb._v[2]])   # commanded twist in the world frame
        th_err = np.abs((sb.th_cmd - sb.steer() + np.pi) % (2 * np.pi) - np.pi) if sb._have_cmd else np.zeros(4)
        clipped = 0
        for i in range(4):
            w = d.qvel[sb.drive_v[i]]
            du = sb.tau_cap / sb.kv_drive[i]
            clipped += int(abs(d.ctrl[sb.a_drive[i]] - w) >= du - 1e-9)
        self.rows.append([ep.k * BE.DT, hash(self.drv.phase()) % 100000, *vcmd_w, q[0], q[1], q[5], float(th_err.max()), sb.n_reversal, clipped])
        self.mods = getattr(self, "mods", [])            # per module: steer angle, steer command, wheel speed, drive command (the 50 Hz bisection)
        self.mods.append([*sb.steer(), *(sb.th_cmd if sb._have_cmd else np.full(4, np.nan)), *[d.qvel[sb.drive_v[i]] for i in range(4)],
                          *[d.ctrl[sb.a_drive[i]] for i in range(4)]])
        self.phases = getattr(self, "phases", {})
        self.phases.setdefault(hash(self.drv.phase()) % 100000, self.drv.phase())


def analyse(rows, phases):
    A = np.asarray(rows, float)
    t, pid = A[:, 0], A[:, 1].astype(int)
    vc, va = A[:, 2:5], A[:, 5:8]
    th, rev, clip = A[:, 8], A[:, 9], A[:, 10]
    n = len(t)

    def acc(v):
        a = np.zeros((n, 2))
        a[WIN:, 0] = np.linalg.norm(v[WIN:, :2] - v[:-WIN, :2], axis=1) / (WIN * BE.DT)
        a[WIN:, 1] = np.abs(v[WIN:, 2] - v[:-WIN, 2]) / (WIN * BE.DT)
        return a

    ac, aa = acc(vc), acc(va)
    starts = {}
    for k in range(n):
        starts.setdefault(pid[k], [t[k], t[k]])
        starts[pid[k]][1] = t[k]
    out = {}
    for j, name in ((0, "lin"), (1, "ang")):
        order = np.argsort(-aa[:, j])
        picked = []
        for k in order:
            if len(picked) >= TOP:
                break
            if any(abs(t[k] - t[p]) < SEP_S for p in picked):
                continue
            picked.append(k)
        rep = []
        for k in picked:
            near = np.abs(t - t[k]) <= NEAR_S
            p0, p1 = starts[pid[k]]
            rep.append(dict(t=round(t[k], 3), phase=phases.get(pid[k], "?"), achieved=round(float(aa[k, j]), 3),
                            commanded_same_window=round(float(ac[k, j]), 3), commanded_max_near=round(float(ac[near, j].max()), 3),
                            steer_err_max_near_rad=round(float(th[near].max()), 3), reversals_near=int(rev[near].max() - rev[near].min()),
                            clipped_steps_near=int((clip[near] > 0).sum()), since_phase_start_s=round(t[k] - p0, 3), to_phase_end_s=round(p1 - t[k], 3),
                            cmd_speed=round(float(np.linalg.norm(vc[k, :2])) if j == 0 else abs(float(vc[k, 2])), 3)))
        out[name] = rep
    out["max_achieved"] = dict(lin=round(float(aa[:, 0].max()), 3), ang=round(float(aa[:, 1].max()), 3))
    out["max_commanded"] = dict(lin=round(float(ac[:, 0].max()), 3), ang=round(float(ac[:, 1].max()), 3))
    return out, A


def main(argv):
    def opt(name, default):
        if name in argv:
            i = argv.index(name)
            v = argv[i + 1]
            del argv[i:i + 2]
            return v
        return default

    level, task, out_dir, follower = opt("--level", "L1"), opt("--task", "tray6"), opt("--out", None), opt("--follower", "path")
    phys = opt("--phys", None)      # diagnosis only (the 50 Hz bisection): substeps=N, wheel_solref=T, drive_kv=K, wheel_mu=F (comma separated)
    ki, qset = opt("--ki", None), opt("--set", None)     # tuning sweep: Limits.ki_wheel [1/s], base_mpc constants NAME=V,... (diagnosis only)
    if qset:
        from world_model.v2.controllers import base_mpc as BM_
        for kv in qset.split(","):
            k_, v_ = kv.split("=")
            assert hasattr(BM_, k_), k_
            setattr(BM_, k_, float(v_))
    kind = argv[1] if len(argv) > 1 else "light"
    assert kind in ("light", "heavy") and out_dir, argv
    w = task_world(task, None if kind == "light" else heaviest_seed(task=task)[1])
    logs = []
    orig = BE.make_ep

    if phys:
        from world_model.v2.robots.nero_arm import config as NC
        for kv in phys.split(","):
            if kv.startswith("substeps="):
                NC.PHYSICS_SUBSTEPS = int(kv.split("=")[1])

    def _phys(m):
        from world_model.v2.robots.yor_base.swerve import MODULES
        for kv in (phys or "").split(","):
            if not kv or kv.startswith("substeps="):
                continue
            k_, v_ = kv.split("=")
            v_ = float(v_)
            for n in MODULES:
                body = m.jnt_bodyid[m.joint(f"drive_{n}").id]
                geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]
                if k_ == "wheel_solref":
                    for g in geoms:
                        m.geom_solref[g, 0] = v_
                elif k_ == "wheel_mu":
                    for g in geoms:
                        m.geom_friction[g, 0] = v_
                elif k_ == "drive_kv":
                    act = m.actuator(f"drive_{n}_ctrl").id
                    m.actuator_gainprm[act, 0] = v_
                    m.actuator_biasprm[act, 2] = -v_
                else:
                    raise ValueError(k_)

    def make_ep(*a, **k):
        ep = orig(*a, **k)
        _phys(ep.m)
        box = None
        if follower == "mpc":
            from world_model.v2.controllers import base_mpc as BM_
            from world_model.v2.robots.yor_base import swerve as SW
            v, a, w_, al = SW.LEVELS[level]
            box = BM_.CommandBox(v=v, a=a, w=w_, alpha=al, src=f"swerve.LEVELS[{level}] (comparison at the same box)")
        lg = StepLog(ep, box)
        lg.ki = ki
        ep.step_hooks.append(lg)
        logs.append(lg)
        return ep

    BE.make_ep = make_ep
    try:
        res = BE.run_loaded(w, base="swerve", turn=True, dz=0.02, level=level, g0=True)
    finally:
        BE.make_ep = orig
    lg = logs[0]
    summ, A = analyse(lg.rows, lg.phases)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{task}_{kind}_{level}_{follower}" + (f"_ki{ki}" if ki else "") + (f"_{qset.replace('=', '').replace(',', '_')}" if qset else "") + (f"_phys_{phys.replace('=', '').replace(',', '_')}" if phys else "")
    np.savez_compressed(os.path.join(out_dir, tag + ".npz"), rows=A, cols=np.array(["t", "phase_id", "vcmd_x", "vcmd_y", "vcmd_wz", "v_x", "v_y", "wz",
                                                                                     "steer_err_max", "n_reversal", "n_clipped"]),
                        phases=np.array([f"{k}:{v}" for k, v in lg.phases.items()]),
                        mods=np.asarray(getattr(lg, "mods", []), float), mods_cols=np.array([f"{n}{i}" for n in ("steer", "th_cmd", "wheel_w", "drive_ctrl") for i in range(4)]))
    summ.update(run=tag, g0_card_peaks={k: (res.get("g0") or {}).get(k) for k in ("base_acc_ach_lin_smooth", "base_acc_ach_ang_smooth")},
                n_steps=len(lg.rows), sim_only=True, follower=follower, T=res.get("T"), seg_timeouts=res.get("seg_timeouts"),
                seg_pos_err_mm=res.get("seg_pos_err_mm"), seg_yaw_err_deg=res.get("seg_yaw_err_deg"),
                mpc=None if follower != "mpc" or lg.drv is None or lg.drv.last is None else dict(n_solve=lg.drv.last.mpc.n_solve, n_fallback=lg.drv.last.mpc.n_fallback))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main(list(sys.argv))
