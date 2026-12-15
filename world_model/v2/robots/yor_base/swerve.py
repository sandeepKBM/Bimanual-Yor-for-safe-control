"""robots/yor_base/swerve.py -- swerve controller for the YOR base in MuJoCo (SIMULATION ONLY).

Model (build_variant.variant_xml(base="swerve")): freejoint `floating_base`; per module m in (front_left, back_left, front_right, back_right)
a steer hinge `{m}_steer` (position servo kp=10 kv=1 over +-pi, YOR text) and a drive hinge `drive_{m}` (velocity servo kv=1, no force limit in YOR).
Geometry is READ from the compiled model (MODEL): steer pivots, wheel offset from the pivot (along the axle), wheel radius = hub height - lowest
wheel vertex.  Steer 0 = the wheel rolls along robot +x; +steer = CCW about +z; +drive = roll forward (checked in smoke.py).

Labels: MEASURED = YOR source value; MODEL = derived from the compiled MJCF; ASSUMED = chosen here (listed in LIMITS / README of the smoke report).
"""
from __future__ import annotations

from dataclasses import dataclass


import numpy as np
import mujoco


MODULES = ("front_left", "back_left", "front_right", "back_right")

# ---- limits ---------------------------------------------------------------------------------------------------------------------------
# MEASURED YOR/robot/yor.py:55-56 + base_motor.py:323-324: the real Base defaults max_vel = max_accel = (1.0, 1.0, 1.57) (m/s, m/s, rad/s; m/s^2, m/s^2, rad/s^2).
YOR_MAX_VEL = np.array([1.0, 1.0, 1.57])
YOR_MAX_ACCEL = np.array([1.0, 1.0, 1.57])


@dataclass
class Limits:
    # the speed / acceleration box of a route is the command box (core/base_box), not a Limits field (levels removed, USER 2026-12-03)
    steer_rate_max: float = 4.0  # rad/s ASSUMED: slew limit of the steer TARGET (avoids a step command into the position servo)
    v_floor: float = 1e-3        # m/s: below this a module keeps its steer angle and its wheel stops
    v_hold: float = 0.005        # m/s ASSUMED USER 11-22: below 5 mm/s pivot speed a module holds its steer angle (the wheel still gets its speed command along the held direction)
    steer_margin: float = 0.05   # rad ASSUMED: the steer target and its slewed command stay inside [-pi+margin, pi-margin] (joint range is +-pi, build_variant.py)
    ki_wheel: float = 30.0       # 1/s ASSUMED: integral gain on the wheel-speed error (YOR's drive servo is a bare kv=1 velocity servo; under the contact-patch
                                 # torsional friction of an in-place turn it droops ~18 %)
    i_max: float = 6.0           # rad/s ASSUMED: clamp of that integral term
    mu_wheel: float = 0.8        # ASSUMED: tyre-floor friction used for the per-wheel drive TORQUE cap tau_cap = mu * (m_total g / 4) * R_wheel (YOR gives no limit)
    gate_e0: float = 0.30        # rad ASSUMED: steer misalignment below which the twist is not reduced (module direction error of the DESIRED twist)
    gate_e1: float = 0.90        # rad ASSUMED: ... at and above which the twist command is held at 0 until the steers have caught up
    gate_min: float = 0.05       # ASSUMED: floor of the gate, so the commanded direction (hence the steer target) survives while the modules swing
    comp_off: float = 1.0        # MODEL: 1 = subtract the steer-rate term of the offset wheel centre from the wheel-speed command (0 = off)
    stop_tau: float = 0.15       # s ASSUMED: decay time of the wheel-speed command when the route ends (soft stop)
    i_leak: float = 3.0          # 1/s ASSUMED: anti-windup leak of the wheel integral while the drive torque is clipped or the wheel has reversed


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _steer_target(t, th_now, margin):
    """direction t [rad] of the pivot velocity, current steer th_now (absolute) -> (absolute target inside [-pi+margin, pi-margin], sgn, travel).
    Candidates: t (sgn +1) and t+pi (wheel reversed, sgn -1), each reached from th_now by the shortest move; the one inside the range with the smaller move wins."""
    lim = np.pi - margin
    cands = []
    for c, sg in ((t, 1.0), (t + np.pi, -1.0)):
        d = float(_wrap(c - th_now))
        a = th_now + d
        cands.append((abs(a) <= lim, abs(d), a, sg))
    ins = [c for c in cands if c[0]]
    if ins:
        _, _, a, sg = min(ins, key=lambda c: c[1])
    else:                                                  # cannot happen for margin < pi/2; nearest to the range, clamped
        _, _, a, sg = min(cands, key=lambda c: abs(abs(c[2]) - lim))
        a = float(np.clip(a, -lim, lim))
    return float(a), sg, float(a - th_now)


class SwerveBase:
    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, lim: Limits | None = None):
        self.m, self.d, self.lim = m, d, lim or Limits()
        mujoco.mj_forward(m, d)
        self.steer_q = [m.jnt_qposadr[m.joint(f"{n}_steer").id] for n in MODULES]
        self.steer_v = [m.jnt_dofadr[m.joint(f"{n}_steer").id] for n in MODULES]
        self.drive_q = [m.jnt_qposadr[m.joint(f"drive_{n}").id] for n in MODULES]
        self.drive_v = [m.jnt_dofadr[m.joint(f"drive_{n}").id] for n in MODULES]
        self.a_steer = [m.actuator(f"{n}_steer_ctrl").id for n in MODULES]
        self.a_drive = [m.actuator(f"drive_{n}_ctrl").id for n in MODULES]
        self.hub = [m.body(h).id for h in ("MK4_Colson_Hub_4_X_1.5", "MK4_Colson_Hub_4_X_1.5_2", "MK4_Colson_Hub_4_X_1.5_3", "MK4_Colson_Hub_4_X_1.5_4")]
        # pivots (MODEL) in the world frame at the initial pose; robot frame := world axes rotated so that +x = (front - back)
        P = np.array([d.xanchor[m.joint(f"{n}_steer").id] for n in MODULES])
        H = np.array([d.xanchor[m.joint(f"drive_{n}").id] for n in MODULES])
        self._yaw0 = self._yaw_from(P)
        c = P[:, :2].mean(0)
        R0 = self._rot(self._yaw0)
        self.r = (P[:, :2] - c) @ R0                      # pivot offsets in the robot frame (MODEL)
        off_w = self._tyre_centres(H)[:, :2] - P[:, :2]
        self.off = np.linalg.norm(off_w, axis=1)           # wheel centre offset from the pivot, along the axle (MODEL)
        self.off_sign = np.sign((off_w @ R0)[:, 1])        # +1: the offset is on +y_body at steer 0
        self.R_wheel = self._wheel_radius()                # MODEL
        self.th_cmd = np.zeros(4)
        self._have_cmd = False
        self.kv_drive = np.array([-m.actuator_biasprm[a, 2] for a in self.a_drive])                    # MODEL: velocity-servo gain [N m s/rad]
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.m_total = float(sum(m.body_subtreemass[m.jnt_bodyid[j]] for j in free))                    # MODEL: all free-joint trees (base+arms+tray+mugs)
        self.tau_cap = self.lim.mu_wheel * (self.m_total * 9.81 / 4.0) * self.R_wheel                    # ASSUMED mu (see Limits)
        self._sgn = np.ones(4)
        self._dt = 0.005
        self.n_reversal = 0
        self._wi = np.zeros(4)                             # integral of the wheel-speed error [rad/s]
        self.yaw_off = 0.0
        self._v = np.zeros(3)                              # current (rate-limited) body twist command
        self.yaw_nom = None                                # NOMINAL heading: turns add to it, lines hold it (no accumulation of the measured yaw error)
        self.xy_nom = None                                 # NOMINAL position (USER 12-04 "go with c"): a segment starts from the previous segment's goal, not the measured pose; None = start from the measured pose

    # ---- model readout --------------------------------------------------------------------------------------------------
    @staticmethod
    def _rot(yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s], [s, c]])

    def _yaw_from(self, P):
        f = P[[0, 2], :2].mean(0) - P[[1, 3], :2].mean(0)
        return float(np.arctan2(f[1], f[0]))

    def _tyre_centres(self, H):
        """MODEL: world-frame centre (bounding-box centre of the tyre collision mesh) of each wheel at the initial pose.  The drive-joint anchor H is the
        HUB body origin (YOR/robot/yor-description/robot.mjcf:109, pos 0.021272 0 -0.075425), 21.3 mm from the steer axis, but the tyre mesh is not centred on it:
        its centre is 1.05 mm from the steer axis (11-11 diagnosis)."""
        m, d = self.m, self.d
        out = []
        for i, h in enumerate(self.hub):
            g = self._hub_mesh(h)
            me = m.geom_dataid[g]
            vs = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]]
            w = vs @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            out.append((w.min(0) + w.max(0)) / 2.0)
        return np.array(out)

    def _hub_mesh(self, h):
        """the hub's collision MESH geom (named *_collision; the YOR wheel geometry): with round tyres it no longer collides (backends/scenes/base_scene.round_wheels),
        it still gives the tyre centre and radius."""
        m = self.m
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == h and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        return next((g for g in gs if (m.geom(g).name or "").endswith("_collision")), gs[0])

    def _wheel_radius(self):
        m, d = self.m, self.d
        out = []
        for h, n in zip(self.hub, MODULES):
            g = self._hub_mesh(h)
            me = m.geom_dataid[g]
            vs = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]]
            w = vs @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            out.append(d.xpos[h][2] - w[:, 2].min())
        return float(np.mean(out))

    def pivots(self):
        d, m = self.d, self.m
        return np.array([d.xanchor[m.joint(f"{n}_steer").id][:2] for n in MODULES])

    def pose(self):
        """(x, y, yaw) of the module-pivot centre, absolute yaw of the robot +x axis (world frame; sim truth; no odometry error is modelled -- ASSUMED)."""
        P = np.array([self.d.xanchor[self.m.joint(f"{n}_steer").id] for n in MODULES])
        return np.array([*P[:, :2].mean(0), self._yaw_from(P)])

    def steer(self):
        return np.array([self.d.qpos[i] for i in self.steer_q])

    def wheel_slip(self):
        """per-wheel horizontal speed [m/s] of the tyre contact point (zero = pure rolling): v_hub + w x (-R z)."""
        m, d = self.m, self.d
        out, res = [], np.zeros(6)
        for h in self.hub:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, h, res, 0)
            w, v = res[:3], res[3:]
            vc = v + np.cross(w, np.array([0, 0, -self.R_wheel]))
            out.append(float(np.linalg.norm(vc[:2])))
        return np.array(out)

    # ---- inverse kinematics ---------------------------------------------------------------------------------------------
    def module_cmd(self, tw):
        """body twist tw = (vx, vy, wz) [robot frame] -> (steer targets [rad], drive speeds [rad/s]) with wheel reversal (steer error <= pi/2)."""
        vx, vy, wz = tw
        th_now = self.steer()
        thd_now = np.array([self.d.qvel[i] for i in self.steer_v])
        th, qd = np.zeros(4), np.zeros(4)
        for i in range(4):
            rx, ry = self.r[i]
            v = np.array([vx - wz * ry, vy + wz * rx])     # pivot velocity (robot frame)
            sp = float(np.linalg.norm(v))
            if sp < self.lim.v_floor:
                th[i], qd[i] = th_now[i], 0.0
                continue
            t = float(np.arctan2(v[1], v[0]))
            if sp < self.lim.v_hold:                       # near-zero twist: hold the steer angle, wheel speed along the held direction
                e = float(_wrap(t - th_now[i]))
                sgn = 1.0
                if abs(e) > np.pi / 2:
                    e, sgn = float(_wrap(e + np.pi)), -1.0
                t = float(th_now[i])
            else:                                          # joint-range-aware choice of t or t+pi (reversed wheel), absolute angle
                t, sgn, e = _steer_target(t, float(th_now[i]), self.lim.steer_margin)
            th[i] = t
            # wheel centre sits `off` from the pivot along the axle: v_hub.u = v_pivot.u - off*sign*steer_rate (MODEL, derived in the module doc)
            vu = sgn * sp * max(np.cos(e), 0.0) - self.lim.comp_off * self.off_sign[i] * self.off[i] * thd_now[i]
            qd[i] = vu / self.R_wheel
        return th, qd

    def align_gate(self, tw):
        """in [gate_min,1]: 1 when every module that has to move is pointed within gate_e0 of the direction the DESIRED twist needs, gate_min beyond gate_e1.
        Scaling the twist (before the acceleration limiter) keeps the wheels from scrubbing sideways while a module is still swinging."""
        L = self.lim
        vx, vy, wz = tw
        th_now = self.steer()
        emax = 0.0
        for i in range(4):
            rx, ry = self.r[i]
            v = np.array([vx - wz * ry, vy + wz * rx])
            if np.linalg.norm(v) < 0.02:                   # ASSUMED: modules slower than 2 cm/s are not gated
                continue
            _, _, e = _steer_target(float(np.arctan2(v[1], v[0])), float(th_now[i]), L.steer_margin)
            emax = max(emax, abs(e))                       # travel the module will actually make; a reversed wheel is aligned too
        return float(np.clip((L.gate_e1 - emax) / (L.gate_e1 - L.gate_e0), L.gate_min, 1.0))

    def apply(self, tw, dt, steer_tw=None):
        """rate-limited twist -> steer/drive controls (writes d.ctrl).  Returns the steer targets.
        steer_tw (whole-body tracking only; None = unchanged behaviour): the steers aim at the targets of this (ungated) twist while the wheels get
        the speeds of `tw`; a module still more than gate_e0 from its target gets wheel speed 0.  Without it a gated twist below v_hold holds every
        steer, so a module that must swing never does and the gate never lifts (measured 11-29, hpp_wb_smoke world 3)."""
        L = self.lim
        self._dt = dt
        th, qd = self.module_cmd(tw)
        if steer_tw is not None:
            th, _ = self.module_cmd(steer_tw)
            far = np.abs(th - self.steer()) > L.gate_e0
            qd = np.where(far, 0.0, qd)
        mx = L.steer_rate_max * dt                         # slew-limit the steer TARGET (ASSUMED rate)
        prev = self.th_cmd if self._have_cmd else self.steer()
        lim = np.pi - L.steer_margin
        self.th_cmd = np.clip(prev + np.clip(th - prev, -mx, mx), -lim, lim)    # absolute angles, never leaves the joint range
        self._have_cmd = True
        th = self.th_cmd
        for i in range(4):
            w = self.d.qvel[self.drive_v[i]]
            sg = np.sign(qd[i])
            if sg != 0 and sg != self._sgn[i]:             # wheel reversal: restart the integral
                self._wi[i] = 0.0
                self.n_reversal += 1
            if sg != 0:
                self._sgn[i] = sg
            self._wi[i] = np.clip(self._wi[i] + L.ki_wheel * (qd[i] - w) * dt, -L.i_max, L.i_max)
            u = qd[i] + self._wi[i]
            du = self.tau_cap / self.kv_drive[i]           # velocity-servo torque = kv (ctrl - w): clip |ctrl - w| so the torque stays within tau_cap
            uc = float(np.clip(u, w - du, w + du))
            if uc != u:                                    # clipped: bleed the integral (anti-windup)
                self._wi[i] -= self._wi[i] * min(1.0, L.i_leak * dt)
            self.d.ctrl[self.a_steer[i]] = th[i]
            self.d.ctrl[self.a_drive[i]] = uc
        return th

    def pre_steer(self, theta, dt):
        """stand STILL (twist 0, wheel speed command 0) while the steer modules swing to `theta` [rad] (same slew limit as apply); used before a holonomic shift (USER 11-17)."""
        L = self.lim
        self._dt = dt
        mx = L.steer_rate_max * dt
        prev = self.th_cmd if self._have_cmd else self.steer()
        lim = np.pi - L.steer_margin
        tgt = float(np.clip(_wrap(theta), -lim, lim))
        self.th_cmd = np.clip(prev + np.clip(tgt - prev, -mx, mx), -lim, lim)
        self._have_cmd = True
        self._wi[:] = 0.0
        self._v[:] = 0.0
        for i in range(4):
            self.d.ctrl[self.a_steer[i]] = self.th_cmd[i]
            self.d.ctrl[self.a_drive[i]] = 0.0

    def stop(self):
        """no active route: hold the steers, let the wheel-speed command decay (tau = stop_tau) instead of a step to 0 (a step is a spurious deceleration spike)."""
        th_now = self.steer()
        self._wi[:] = 0.0
        self._have_cmd = False
        k = min(1.0, self._dt / self.lim.stop_tau)
        for i in range(4):
            self.d.ctrl[self.a_steer[i]] = th_now[i]
            self.d.ctrl[self.a_drive[i]] *= (1.0 - k)


# ---- segment end test (the route follower is controllers/base_mpc.MPCFollower) ----------------------------------------------------------------------------------------------------------------
POS_TOL_M = 0.02        # MEASURED (read from the) YOR source: YOR/robot/base.py:228-229 (BaseController defaults pos_tol, theta_tol)
THETA_TOL_RAD = 0.03    # MEASURED (read from the) YOR source: YOR/robot/base.py:228-229 (BaseController defaults pos_tol, theta_tol)
SEG_TIMEOUT_S = 6.0     # ASSUMED USER 2026-12-14 ("approved for all 3"): wall-time cap of a route segment = T_seg + SEG_TIMEOUT_S (YOR's MOVE_TO has no timeout)
SETTLE_POS_M = 0.005    # USER 12-04 ("go with c", "values approved keep going"): after the reference ends, a segment holds its goal until it is inside
SETTLE_YAW_RAD = 0.01   # USER     SETTLE_POS_M / SETTLE_YAW_RAD, or for at most SETTLE_MAX_S once inside the YOR tolerance (then it ends as before);
SETTLE_MAX_S = 4.0      # USER 2026-12-14 ("go for 4 directly"): the wall cap T_seg + SEG_TIMEOUT_S is unchanged (controllers/base_mpc.MPCFollower.done)
SETTLE_V_MPS = 0.005    # USER 12-04 ("go with c", "values approved keep going"): settled also needs the base stopped: mean speed over SETTLE_WIN_S below this
SETTLE_W_RADPS = 0.01   # USER     and mean yaw rate below this
SETTLE_WIN_S = 0.05     # USER     window of the speed estimate (= drive.ACC_WIN_STEPS * DT)
