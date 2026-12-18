"""backends/arm_dev_sampler.py -- the arm tracking deviation at EVERY control step (USER 2026-12-15 "Measure + limit").  SIMULATION ONLY.

Same quantity as backends/tube_clearance.arm_geom_dev (the arm-track card's): for every arm collision geom the largest hull-point displacement between FK(q actual) and FK(q commanded) at the ACTUAL base pose, both arms.
Differences: (1) vectorised and allocation-free so it can run at 200 Hz (tube_clearance.arm_geom_dev builds an MjData per call: it is the every-0.25-s version); (2) per step it also keeps the commanded joint velocity and
acceleration (central differences of ep._cmd), the joint error, the torque ratio of the arm joints and the measured joint speed ratio, so a cause can be tested from the same record.
The distances (worst geom to the nearest static geom, to the carried crate) cost an mj_geomDistance sweep and are taken every `dist_every` steps and at the running maximum of the part.
ArmDevSampler.hook is an `ep.step_hooks` callable.  Never a bound: sim truth, no sensor noise.
"""
from __future__ import annotations

import numpy as np

CARRY_PARTS = ("P1", "P2", "P3")      # the parts where the crate rides (welded)
CRATE_COLS = ("t_rel", "dev_m", "corner", "geom", "side", "trans_m", "rot_axis_deg", "rot_perp_deg", "dev_left_m", "dev_right_m", "arm_dev_m", "armpart_m", "weldpart_m")
COLS = ("t_rel", "dev_m", "geom", "qerr_rad", "ref_vel_max", "ref_acc_max", "tau_ratio", "qd_ratio", "ref_jerk_max")


def part_stats(dev, minimum_n=1):
    """-> dict(n, p50, p95, max) of a 1-D array of per-run (or per-step) values; n < minimum_n -> None."""
    a = np.asarray(dev, float)
    if a.size < minimum_n or a.size == 0:
        return None
    return dict(n=int(a.size), p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), max=float(a.max()))


class ArmDevSampler:
    def __init__(self, ep, dist_every=10, dist_max_m=0.5, crate=False):
        import mujoco
        from world_model.v2.robots.nero_arm import clearance as CL
        self.mj, self.ep = mujoco, ep
        m = ep.m
        self.m = m
        self.d2 = mujoco.MjData(m)
        self.arm_g = [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(("left_arm_", "right_arm_")) and (m.geom_contype[g] | m.geom_conaffinity[g])]
        pts, gi, off = [], [], []
        for k, g in enumerate(self.arm_g):
            P = np.asarray(CL._hull_pts(m, g)[0], float)
            off.append(sum(len(p) for p in pts))
            pts.append(P)
            gi += [g] * len(P)
        self.P = np.vstack(pts)
        self.gi = np.asarray(gi)
        self.off = np.asarray(off)
        self.names = [m.geom(g).name for g in self.arm_g]
        rootid = m.body_rootid
        self.static_g = [g for g in range(m.ngeom) if (m.geom_contype[g] | m.geom_conaffinity[g]) and int(rootid[m.geom_bodyid[g]]) == 0]
        self.crate_g = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in tuple(getattr(ep, "carried", ())) and (m.geom_contype[g] | m.geom_conaffinity[g])]       # same set as tube_clearance.arm_geom_dev (crate, contents)
        self.dist_every, self.dist_max = int(dist_every), float(dist_max_m)
        # the crate (body `obj`): every collidable geom of that body, its hull points (a box: its 8 corners) in the geom frame.  Used by crate_dev (the planned crate pose = the commanded arm's gripper base through the weld's relative pose)
        self.crate_body = int(ep.obj)
        self.crate_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == self.crate_body and (m.geom_contype[g] | m.geom_conaffinity[g])]
        self.crate_P = {g: np.asarray(CL._hull_pts(m, g)[0], float) for g in self.crate_geoms}
        self.crate_rows = []              # per step on the carry parts: see CRATE_COLS
        self.crate_names = [m.geom(g).name or f"geom{g}" for g in self.crate_geoms]
        self.part = None
        self.crate_on = bool(crate)
        self.rows = []                    # per step: (part, k, t_rel, dev, geom_idx, qerr, ref_vel, ref_acc, tau_ratio, qd_ratio, ref_jerk)
        self.samples = []                 # per sampled step: dict with distances
        self.t_start = 0.0
        self._best = {}
        self._qd_max = None
        self._n = 0

    # ---- per-step quantities ------------------------------------------------------------------------------------------------------------------
    def dev_per_geom(self):
        ep, d, d2, mj = self.ep, self.ep.d, self.d2, self.mj
        t = ep.k * _dt()
        d2.qpos[:] = d.qpos
        for sd in ("left", "right"):
            d2.qpos[ep.addr[sd]] = np.asarray(ep._cmd(sd, t), float)
        mj.mj_kinematics(self.m, d2)
        Ra = d.geom_xmat[self.gi].reshape(-1, 3, 3)
        Rb = d2.geom_xmat[self.gi].reshape(-1, 3, 3)
        Wa = np.einsum("nij,nj->ni", Ra, self.P) + d.geom_xpos[self.gi]
        Wb = np.einsum("nij,nj->ni", Rb, self.P) + d2.geom_xpos[self.gi]
        return np.maximum.reduceat(np.linalg.norm(Wa - Wb, axis=1), self.off)

    def ref_kin(self):
        """commanded joint velocity / acceleration / jerk of the reference at the current command time: max |.| over the 14 joints (central differences, step DT)."""
        ep = self.ep
        DT = _dt()
        t = ep.k * DT
        q = {sd: np.stack([np.asarray(ep._cmd(sd, t + i * DT), float) for i in (-2, -1, 0, 1, 2)]) for sd in ("left", "right")}
        v = max(float(np.abs((q[s][3] - q[s][1]) / (2 * DT)).max()) for s in q)
        a = max(float(np.abs((q[s][3] - 2 * q[s][2] + q[s][1]) / DT ** 2).max()) for s in q)
        j = max(float(np.abs((q[s][4] - 2 * q[s][3] + 2 * q[s][1] - q[s][0]) / (2 * DT ** 3)).max()) for s in q)
        return v, a, j

    def crate_dev(self):
        """-> dict or None (a weld is off): the crate's displacement from the PLANNED crate pose at this control step.  The planned pose of the crate = the pose the commanded arm configuration (ep._cmd, at the actual base pose)
        gives the crate through the weld: T_gb(q cmd) o rel, rel = the weld's relative pose of the crate in the gripper-base frame (m.eq_data, written at weld-on).  The two welds give two planned poses (left / right: they
        differ by what the plan's two arm references disagree on); dev = the larger of the two against the ACTUAL crate.  Per side: the displacement of every hull point of every crate geom (a box: its 8 corners);
        the pose error T_actual (T_plan)^-1 split into translation [m] (body origin) and the rotation vector's part about the grip axis (the line from the left to the right gripper base, actual) and about the others [deg]."""
        ep, d, d2, mj, m = self.ep, self.ep.d, self.d2, self.mj, self.m
        if not all(int(d.eq_active[ep.weld_id[s]]) for s in ("left", "right")):
            return None
        t = ep.k * _dt()
        d2.qpos[:] = d.qpos
        for sd in ("left", "right"):
            d2.qpos[ep.addr[sd]] = np.asarray(ep._cmd(sd, t), float)
        mj.mj_kinematics(m, d2)
        Ra_b = d.xmat[self.crate_body].reshape(3, 3)
        pa_b = d.xpos[self.crate_body]
        axis = d.xpos[int(m.eq_obj1id[ep.weld_id["right"]])] - d.xpos[int(m.eq_obj1id[ep.weld_id["left"]])]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        out = dict(dev=0.0, corner=None, geom=None, side=None, per_side={})
        for s in ("left", "right"):
            i = ep.weld_id[s]
            b1 = int(m.eq_obj1id[i])
            R1, p1 = d2.xmat[b1].reshape(3, 3), d2.xpos[b1]
            rq = np.asarray(m.eq_data[i, 6:10], float)
            Rr = np.zeros(9)
            mj.mju_quat2Mat(Rr, rq)
            Rp_b = R1 @ Rr.reshape(3, 3)                                              # planned crate body orientation
            pp_b = p1 + R1 @ np.asarray(m.eq_data[i, 3:6], float)                     # planned crate body origin
            best, bg, bc = 0.0, None, None
            for g, P in self.crate_P.items():
                Rl = np.zeros(9)
                mj.mju_quat2Mat(Rl, np.asarray(m.geom_quat[g], float))
                Rl = Rl.reshape(3, 3)
                Wa = P @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                Wp = P @ (Rp_b @ Rl).T + (pp_b + Rp_b @ np.asarray(m.geom_pos[g], float))
                n = np.linalg.norm(Wa - Wp, axis=1)
                j = int(np.argmax(n))
                if n[j] > best:
                    best, bg, bc = float(n[j]), g, j
            R1a, p1a = d.xmat[b1].reshape(3, 3), d.xpos[b1]                            # the crate where the ACTUAL gripper base would put it through the weld (no weld compliance): FK(q actual) o rel
            Rf_b, pf_b = R1a @ Rr.reshape(3, 3), p1a + R1a @ np.asarray(m.eq_data[i, 3:6], float)
            a_part, w_part = 0.0, 0.0
            for g, P in self.crate_P.items():
                Rl = np.zeros(9)
                mj.mju_quat2Mat(Rl, np.asarray(m.geom_quat[g], float))
                Rl = Rl.reshape(3, 3)
                Wa = P @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                Wp = P @ (Rp_b @ Rl).T + (pp_b + Rp_b @ np.asarray(m.geom_pos[g], float))
                Wf = P @ (Rf_b @ Rl).T + (pf_b + Rf_b @ np.asarray(m.geom_pos[g], float))
                a_part = max(a_part, float(np.linalg.norm(Wf - Wp, axis=1).max()))       # arm part: the arm's tracking error carried to the crate corners (FK actual vs FK commanded, same rel)
                w_part = max(w_part, float(np.linalg.norm(Wa - Wf, axis=1).max()))       # weld part: the crate against the actual gripper's weld pose (compliance of the weld / the grasp under load)
            Re = Ra_b @ Rp_b.T                                                        # rotation error (actual relative to planned), world frame
            c = 0.5 * (np.trace(Re) - 1.0)
            ang = float(np.arccos(np.clip(c, -1.0, 1.0)))
            w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            rv = (w / (2.0 * np.sin(ang)) * ang) if ang > 1e-9 else np.zeros(3)
            about = float(abs(rv @ axis))
            out["per_side"][s] = dict(dev=best, trans=float(np.linalg.norm(pa_b - pp_b)), rot_axis_deg=float(np.degrees(about)), rot_perp_deg=float(np.degrees(np.linalg.norm(rv - (rv @ axis) * axis))), geom=bg, corner=bc, armpart=a_part, weldpart=w_part)
            if best > out["dev"]:
                out.update(dev=best, corner=bc, geom=bg, side=s)
        L, R = out["per_side"]["left"], out["per_side"]["right"]
        out.update(trans=max(L["trans"], R["trans"]), rot_axis_deg=max(L["rot_axis_deg"], R["rot_axis_deg"]), rot_perp_deg=max(L["rot_perp_deg"], R["rot_perp_deg"]))
        return out

    def hook(self, ep):
        from world_model.v2.backends.carry import carry as CR
        if self.part is None:
            return
        dev = self.dev_per_geom()
        gi = int(np.argmax(dev))
        d = ep.d
        v, a, j = self.ref_kin()
        qerr = max(float(np.abs(d.qpos[ep.addr[s]] - ep._cmd(s, ep.k * _dt())).max()) for s in ("left", "right"))
        tr = max(float(np.max(np.abs(d.qfrc_applied[ep.ctl.ld]) / ep.tau_lim)), float(np.max(np.abs(d.qfrc_applied[ep.ctl.rd]) / ep.tau_lim)))
        qd = max(float(np.max(np.abs(d.qvel[ep.ctl.ld]) / CR._QD_MAX)), float(np.max(np.abs(d.qvel[ep.ctl.rd]) / CR._QD_MAX)))
        tr_ = ep.k * _dt() - self.t_start
        self.rows.append((self.part, ep.k, tr_, float(dev[gi]), gi, qerr, v, a, tr, qd, j))
        if self.crate_on and self.part in CARRY_PARTS:
            c = self.crate_dev()
            if c is not None:
                self.crate_rows.append((self.part, ep.k, tr_, c["dev"], c["corner"], self.crate_geoms.index(c["geom"]) if c["geom"] is not None else -1, c["side"], c["trans"], c["rot_axis_deg"], c["rot_perp_deg"],
                                        c["per_side"]["left"]["dev"], c["per_side"]["right"]["dev"], float(dev[gi]), c["per_side"][c["side"] or "left"]["armpart"], c["per_side"][c["side"] or "left"]["weldpart"]))
        self._n += 1
        b = self._best.get(self.part)
        new_max = b is None or dev[gi] > b
        if new_max:
            self._best[self.part] = float(dev[gi])
        if self._n % self.dist_every == 0 or (new_max and dev[gi] > 0.005):
            self.samples.append(self._sample(gi, dev[gi], tr_, v, a, new_max))

    def _sample(self, gi, dev, t_rel, v, a, is_max):
        mj, m, d = self.mj, self.m, self.ep.d
        g = self.arm_g[gi]
        fromto = np.zeros(6)
        best_s, who_s = self.dist_max, None
        for h in self.static_g:
            x = mj.mj_geomDistance(m, d, g, h, self.dist_max, fromto)
            if x < best_s:
                best_s, who_s = float(x), m.geom(h).name
        best_c = self.dist_max
        for h in self.crate_g:
            x = mj.mj_geomDistance(m, d, g, h, self.dist_max, fromto)
            if x < best_c:
                best_c = float(x)
        return dict(part=self.part, t_rel=round(float(t_rel), 4), dev_mm=round(1e3 * float(dev), 3), geom=self.names[gi], d_static_mm=round(1e3 * best_s, 1), static_geom=who_s,
                    d_crate_mm=round(1e3 * best_c, 1), ref_vel_max=round(v, 4), ref_acc_max=round(a, 3), running_max=bool(is_max))

    # ---- summaries -----------------------------------------------------------------------------------------------------------------------------
    def part_summary(self, part):
        rr = [r for r in self.rows if r[0] == part]
        if not rr:
            return None
        dev = np.array([r[3] for r in rr])
        i = int(np.argmax(dev))
        smp = [s for s in self.samples if s["part"] == part]
        at_max = [s for s in smp if abs(s["t_rel"] - rr[i][2]) < 2e-3]
        return dict(part=part, n_steps=len(rr), dev_max_m=float(dev.max()), dev_p50_m=float(np.percentile(dev, 50)), dev_p95_m=float(np.percentile(dev, 95)), t_at_max=float(rr[i][2]),
                    geom_at_max=self.names[rr[i][4]], qerr_max_rad=float(max(r[5] for r in rr)), ref_vel_max=float(max(r[6] for r in rr)), ref_acc_max=float(max(r[7] for r in rr)),
                    ref_jerk_max=float(max(r[10] for r in rr)), tau_ratio_max=float(max(r[8] for r in rr)), qd_ratio_max=float(max(r[9] for r in rr)),
                    at_max=(at_max[0] if at_max else None))

    def crate_summary(self, part):
        """max / p50 / p95 over the control steps of the part of the crate-corner deviation, where the max sits (time, corner index, geom, which weld's planned pose), the pose error there (translation, rotation about / across the grip axis),
        and the arm-geom deviation at the same step."""
        rr = [r for r in self.crate_rows if r[0] == part]
        if not rr:
            return None
        dev = np.array([r[3] for r in rr])
        i = int(np.argmax(dev))
        r = rr[i]
        return dict(part=part, n_steps=len(rr), dev_max_m=float(dev.max()), dev_p50_m=float(np.percentile(dev, 50)), dev_p95_m=float(np.percentile(dev, 95)), t_at_max=float(r[2]), corner_at_max=r[4],
                    geom_at_max=(self.crate_names[r[5]] if r[5] >= 0 else None), side_at_max=r[6], trans_at_max_m=float(r[7]), rot_axis_deg_at_max=float(r[8]), rot_perp_deg_at_max=float(r[9]),
                    dev_left_at_max_m=float(r[10]), dev_right_at_max_m=float(r[11]), arm_dev_at_max_m=float(r[12]), trans_max_m=float(max(x[7] for x in rr)), rot_axis_deg_max=float(max(x[8] for x in rr)),
                    rot_perp_deg_max=float(max(x[9] for x in rr)), arm_dev_max_m=float(max(x[12] for x in rr)), dev_at_t0_m=float(rr[0][3]), armpart_at_max_m=float(r[13]), weldpart_at_max_m=float(r[14]), armpart_max_m=float(max(x[13] for x in rr)), weldpart_max_m=float(max(x[14] for x in rr)))

    def arrays(self):
        """per-step record as a dict of arrays (np.savez)."""
        parts = sorted({r[0] for r in self.rows})
        out = dict(part=np.array([r[0] for r in self.rows]), k=np.array([r[1] for r in self.rows]), **{c: np.array([r[2 + i] for r in self.rows], float) for i, c in
                   enumerate(("t_rel", "dev_m", "geom", "qerr_rad", "ref_vel_max", "ref_acc_max", "tau_ratio", "qd_ratio", "ref_jerk_max"))})
        out["geom_names"] = np.array(self.names)
        if self.crate_rows:
            out["crate_part"] = np.array([r[0] for r in self.crate_rows])
            out["crate_k"] = np.array([r[1] for r in self.crate_rows])
            for i, c in enumerate(CRATE_COLS):
                if c in ("side",):
                    out["crate_" + c] = np.array([r[2 + i] for r in self.crate_rows])
                else:
                    out["crate_" + c] = np.array([r[2 + i] for r in self.crate_rows], float)
        return out


def _dt():
    from world_model.v2.core.types import DT
    return DT
