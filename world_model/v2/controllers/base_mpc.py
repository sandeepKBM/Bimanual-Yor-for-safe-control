"""controllers/base_mpc.py -- acceleration-planning MPC of the YOR swerve base (Part C, USER 2026-12-03 "Build base MPC (Rec.)").  SIMULATION ONLY.

The only route follower of the base.  A trapezoid feed-forward with P feedback and a rate limit on the OPEN-LOOP commanded twist lets the base lag and then catch up faster than the limit.  The diagnosis
(docs/status/base_peak_diag_2026-12-03.md) showed the achieved peaks are a catch-up: the base lags the rate-limited command, then closes the lag
faster than the limit.  This MPC re-plans from the MEASURED pose at every control step; its velocity state is the COMMANDED velocity (the
command the wheel servos follow), so the command changes at most by the box acceleration per step and a position lag is closed by a new plan
inside the box, not by a catch-up of the open-loop command.

Model (MODEL, exact for the planner): world-frame (x, y, yaw) double integrator, piecewise-constant acceleration on N knots of DT_P.
  v_{k+1} = v_k + DT_P a_k,   p_{k+1} = p_k + DT_P v_k + DT_P^2 / 2 a_k
Rows (hard):  |a_xy| <= a, |alpha| <= alpha, |v_xy| <= v, |w| <= w of the command box (checks/base_bound), the planar norms as the K-gon INSCRIBED in the
disc (n_i . x <= r cos(pi / K): every point of the polygon has |x| <= r, so the rows are sound and conservative by at most 1 - cos(pi / K)).
Cost: Q_P |p - r_p|^2 + Q_V |v - r_v|^2 + R |a|^2 + R_D |a_k - a_{k-1}|^2 over the horizon (a_{-1} = the last applied acceleration).
State: p0 = the measured pose (module-pivot centre, SwerveBase.pose()), v0 = the last commanded velocity in the world frame.  (A velocity state taken
from the measured velocity was tried first and fails in sim: a command v_meas + lead * a cannot start the base against the wheel friction, and once the
wheel-speed integral breaks it free the command follows the measured velocity, a positive feedback that ran the base at 1.5 m/s in a 0.25 m/s box;
docs/status/base_peak_diag_2026-12-03.md.)
Output: the body twist command v0 + DT * a_0 (world -> body by the measured yaw) to the unchanged module layer (swerve.SwerveBase.apply); the
commanded acceleration is a_0, inside the box.  The steer-alignment gate (SwerveBase.align_gate) may lower the sent twist; the sent twist is the next v0.
Infeasible QP (v0 outside the box after a gate change cannot happen: the gate only lowers the speed; kept as a guard): brake inside the box
(a = -min(a, |v|/DT) v/|v|, alpha likewise), recorded in n_fallback.
Control rate: one solve per 5 ms control step (DT = carry.DT, unchanged).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from world_model.v2.core.base_box import INSCRIBED, K, CommandBox, segment_limits, trap  # noqa: F401  (the box and the reference profile live in core)

DT = 0.005          # s: control period (= carry.DT, the arm FL-MPC rate); unchanged
DT_P = 0.05         # s USER 2026-12-03 (accepted; sim tuning): knot spacing of the plan
N = 10              # USER 2026-12-03 (accepted): knots (horizon N * DT_P = 0.5 s)
Q_P = 100.0         # USER 2026-12-03 (accepted) weights, sim tuning ( docs/status/base_peak_diag_2026-12-03.md: Q_P 4 ended 25-37 mm short on a servo model and timed out
Q_V = 20.0          # in sim; 100 / 20 / R_D 5 ended within 1.4 mm with a 0.3 s lag, static friction at 0.05 m/s, or neither)
Q_YAW = 100.0
Q_W = 20.0
R = 1.0
R_D = 5.0



def _polygon(k=K):
    th = 2.0 * np.pi * np.arange(k) / k
    return np.c_[np.cos(th), np.sin(th)], math.cos(math.pi / k)


def _solve(H, f, A, b):
    """min 0.5 x'Hx + f'x s.t. A x <= b (OSQP).  None when infeasible."""
    import osqp
    from scipy import sparse
    Hs = 0.5 * (H + H.T)
    prob = osqp.OSQP()
    prob.setup(P=sparse.csc_matrix(np.triu(Hs)), q=f, A=sparse.csc_matrix(A), l=np.full(len(b), -np.inf), u=b,
               eps_abs=1e-7, eps_rel=1e-7, max_iter=20000, polishing=False, verbose=False)
    res = prob.solve()
    if res.info.status_val not in (1, 2) or res.x is None or not np.all(np.isfinite(res.x)):
        return None
    return np.asarray(res.x, float)


class BaseMPC:
    """one QP per control step.  Decision vector x = [a_x (N), a_y (N), alpha (N)] (world frame)."""

    def __init__(self, box: CommandBox):
        self.box = box
        self.a_prev = np.zeros(3)
        self.n_solve = 0
        self.n_fallback = 0
        L = np.tril(np.ones((N, N)))
        self.Sv = DT_P * L                                               # v_{1..N} - v_0 = Sv a
        self.Sp = DT_P * DT_P * (L @ L - 0.5 * L)                         # p_{1..N} - p_0 - t v_0 = Sp a: entry (i, j <= i) = DT_P^2 (i - j + 1/2)
        self.tk = DT_P * np.arange(1, N + 1)
        self._G, self._c = _polygon()

    def plan(self, p0, v0, ref_p, ref_v):
        """p0, v0: measured (x, y, yaw), (vx, vy, w) world.  ref_p, ref_v: (N, 3) references at t + tk (yaw unwrapped near p0[2]).
        -> (a0 (3,) world acceleration for this step, info)."""
        b = self.box
        Sv, Sp, tk = self.Sv, self.Sp, self.tk
        n3 = 3 * N
        H = np.zeros((n3, n3))
        f = np.zeros(n3)
        for ax in range(3):
            qp, qv = (Q_P, Q_V) if ax < 2 else (Q_YAW, Q_W)
            sl = slice(ax * N, (ax + 1) * N)
            ep = p0[ax] + tk * v0[ax] - ref_p[:, ax]                         # free response minus reference
            ev = v0[ax] - ref_v[:, ax]
            D = np.eye(N) - np.eye(N, k=-1)
            H[sl, sl] += 2 * (qp * Sp.T @ Sp + qv * Sv.T @ Sv + R * np.eye(N) + R_D * D.T @ D)
            d0 = np.zeros(N)
            d0[0] = self.a_prev[ax]
            f[sl] += 2 * (qp * Sp.T @ ep + qv * Sv.T @ ev - R_D * D.T @ d0)
        rows, rhs = [], []
        G, c = self._G, self._c
        I = np.eye(N)
        for gx, gy in G:                                                     # |a_xy| <= a (inscribed K-gon)
            rows.append(np.hstack([gx * I, gy * I, np.zeros((N, N))]))
            rhs.append(np.full(N, c * b.a))
        for gx, gy in G:                                                     # |v_xy| <= v: v_k = v0 + Sv a
            rows.append(np.hstack([gx * Sv, gy * Sv, np.zeros((N, N))]))
            rhs.append(np.full(N, c * b.v - (gx * v0[0] + gy * v0[1])))
        rows += [np.hstack([np.zeros((N, 2 * N)), I]), np.hstack([np.zeros((N, 2 * N)), -I])]                     # |alpha| <= alpha
        rhs += [np.full(N, b.alpha), np.full(N, b.alpha)]
        rows += [np.hstack([np.zeros((N, 2 * N)), Sv]), np.hstack([np.zeros((N, 2 * N)), -Sv])]                   # |w| <= w
        rhs += [b.w - v0[2] * np.ones(N), b.w + v0[2] * np.ones(N)]
        A, bb = np.vstack(rows), np.concatenate(rhs)
        self.n_solve += 1
        x = _solve(H, f, A, bb)
        if x is None:
            self.n_fallback += 1
            a0 = self.brake(v0)
            info = dict(fallback=True)
        else:
            a0 = clip_to_box(np.array([x[0], x[N], x[2 * N]]), b)      # an inexact OSQP result never leaves the box (review 12-03 U6)
            info = dict(fallback=False)
        self.a_prev = a0
        return a0, info

    def brake(self, v0):
        """inside the box: planar deceleration along -v (|a| <= a), yaw deceleration toward 0 (|alpha| <= alpha)."""
        b = self.box
        sp = float(np.hypot(v0[0], v0[1]))
        axy = np.zeros(2) if sp < 1e-12 else -min(b.a, sp / DT) * np.array([v0[0], v0[1]]) / sp
        al = -float(np.sign(v0[2])) * min(b.alpha, abs(float(v0[2])) / DT)
        return np.array([axy[0], axy[1], al])

    @staticmethod
    def twist_command(p0, v0, a0, dt=DT):
        """(world velocity command v0 + dt a0, body twist (vx, vy, wz) = R(yaw)^T of it)."""
        vw = np.asarray(v0, float) + dt * np.asarray(a0, float)
        c, s = math.cos(p0[2]), math.sin(p0[2])
        return vw, np.array([c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1], float(vw[2])])


def clip_to_box(a0, box):
    """|a_xy| <= box.a (the disc the rows bound; the 8-gon is inside it), |alpha| <= box.alpha."""
    a0 = np.asarray(a0, float).copy()
    n = math.hypot(a0[0], a0[1])
    if n > box.a:
        a0[:2] *= box.a / n
    a0[2] = min(max(a0[2], -box.alpha), box.alpha)
    return a0


def rate_limit(v_new, v_old, box, dt=DT):
    """the sent command changes by at most box.a dt (planar norm) and box.alpha dt (yaw rate) per step: the commanded acceleration stays in the box
    also when the steer-alignment gate lowers the speed (review 12-03 G2)."""
    return np.asarray(v_old, float) + clip_to_box((np.asarray(v_new, float) - np.asarray(v_old, float)) / dt, box) * dt


# ---- the route follower on the swerve base (the interface robots/yor_base/drive.BaseDriver calls) ----------------------------------------------
class MPCFollower:
    """turn_in_place(dyaw) / drive_line(dist, heading_rel) / hold on the goal, tracked by BaseMPC from the measured state.  The reference is the trapezoid
    of the command box (feasible for the box).  End test: the YOR MOVE_TO tolerance after the reference ends, then the settle (swerve.SETTLE_*); wall cap T + SEG_TIMEOUT_S."""

    def __init__(self, sb, box: CommandBox):
        self.sb, self.box = sb, box
        self.mpc = BaseMPC(box)
        self.kind, self.wall, self.timed_out, self.t, self.T = None, 0.0, False, 0.0, 0.0
        self._tol_since = None                                      # wall time the segment first ended inside the YOR tolerance (settle start)
        self._ph = []                                               # measured poses of the last SETTLE_WIN_S (speed estimate of the settle test)
        y = float(sb.pose()[2])                                     # v0: the last sent body twist (continuous across segments), in the world frame;
        c, s = math.cos(y), math.sin(y)                             # zero after SwerveBase.stop() (it clears _have_cmd but keeps _v: review 12-03 G3)
        b = np.asarray(sb._v, float) if sb._have_cmd else np.zeros(3)
        self.vcmd = np.array([c * b[0] - s * b[1], s * b[0] + c * b[1], b[2]])

    def __copy__(self):
        """snapshot copy (CarryEpisode.snapshot / restore, branch rollouts): the solver state (a_prev, counters) is per copy, so a branch never
        changes the plan of the episode it was copied from; the SwerveBase is shared (the driver restores its state separately)."""
        c = object.__new__(type(self))
        c.__dict__.update(self.__dict__)
        c.mpc = copy.copy(self.mpc)
        c.mpc.a_prev = np.array(self.mpc.a_prev, float)
        c.vcmd = np.array(self.vcmd, float)
        c._ph = list(self._ph)
        return c

    def horizon(self):
        """the plan's knot times [s] after now (the reference a tracker supplies is sampled there)."""
        return self.mpc.tk.copy()

    def track(self, rp, rv):
        """whole-body tracking (drive.BaseDriver.start_track): one step toward a timed SE2 reference sampled at now + horizon(): rp (N, 3) poses
        (x, y, yaw of the module-pivot centre, world), rv (N, 3) world velocities.  The commanded twist stays inside the box (the MPC rows);
        the reference itself may leave it (the plan then lags).  -> body twist."""
        from world_model.v2.robots.yor_base import swerve as SW
        rp = np.array(rp, float)
        yaw_now = float(self.sb.pose()[2])
        rp[:, 2] = yaw_now + np.array([float(SW._wrap(y - yaw_now)) for y in rp[:, 2]])
        self.wall += DT
        return self._twist(rp, np.asarray(rv, float))

    def _start(self, p):
        """the segment's start = the previous segment's goal (sb.yaw_nom, sb.xy_nom), so end errors do not add up along a route; the measured pose when unset."""
        if self.sb.yaw_nom is None:
            self.sb.yaw_nom = p[2]
        if getattr(self.sb, "xy_nom", None) is None:
            self.sb.xy_nom = np.array(p[:2], float)
        p = p.copy()
        p[2] = self.sb.yaw_nom
        p[:2] = self.sb.xy_nom
        return p

    def turn_in_place(self, dyaw):
        p = self._start(self.sb.pose())
        self.kind, self.p0 = "turn", p
        self.T, self.f = trap(dyaw, *segment_limits("turn", self.box))           # yaw rows are boxes: the reference is inside them
        self.t = 0.0
        self.goal = p.copy(); self.goal[2] = p[2] + dyaw
        self.sb.yaw_nom = float(self.goal[2])
        return self.T

    def drive_line(self, dist, rel_heading=0.0):
        p = self._start(self.sb.pose())
        self.kind, self.p0 = "line", p
        self.dir = np.array([math.cos(p[2] + rel_heading), math.sin(p[2] + rel_heading)])
        self.T, self.f = trap(dist, *segment_limits("line", self.box))           # INSCRIBED v, a: inside the 8-gon rows in every direction (review 12-03)
        self.t = 0.0
        self.goal = p.copy(); self.goal[:2] = p[:2] + dist * self.dir
        self.sb.xy_nom = np.array(self.goal[:2], float)
        return self.T

    def _refs(self, t0, yaw_now):
        from world_model.v2.robots.yor_base import swerve as SW
        rp, rv = np.zeros((N, 3)), np.zeros((N, 3))
        for k, tk in enumerate(t0 + self.mpc.tk):
            s, v = self.f(tk) if self.kind is not None and tk < self.T else (self.f(self.T)[0] if self.kind is not None else 0.0, 0.0)
            if self.kind == "turn":
                rp[k] = (self.p0[0], self.p0[1], self.p0[2] + s); rv[k] = (0.0, 0.0, v)
            else:
                rp[k, :2] = self.p0[:2] + s * self.dir; rp[k, 2] = self.p0[2]; rv[k, :2] = v * self.dir
        rp[:, 2] = yaw_now + np.array([float(SW._wrap(y - yaw_now)) for y in rp[:, 2]])      # unwrap near the measured yaw
        return rp, rv

    def _twist(self, rp, rv):
        sb = self.sb
        p0 = sb.pose()
        a0, info = self.mpc.plan(p0, self.vcmd, rp, rv)
        vw, tw = BaseMPC.twist_command(p0, self.vcmd, a0)
        self.last_plan_twist = BaseMPC.twist_command(p0, self.vcmd, a0, DT_P)[1]    # the planned twist one knot ahead (the steer direction of tracking)
        g = sb.align_gate(tw) if sb.lim.gate_e1 > 0 else 1.0       # steer alignment: the speed is reduced while a module swings (only lowers the speed),
        self.last_gate = float(g)
        vw = rate_limit(vw * g, self.vcmd, self.box)               # at most at the box deceleration
        c, s_ = math.cos(p0[2]), math.sin(p0[2])
        self.vcmd, tw = vw, np.array([c * vw[0] + s_ * vw[1], -s_ * vw[0] + c * vw[1], vw[2]])
        sb._v = tw.copy()                                          # the commanded twist (recorded by the monitors)
        return tw

    def step(self, dt):
        self.wall += dt
        rp, rv = self._refs(self.t, self.sb.pose()[2])
        self.t += dt
        return self._twist(rp, rv)

    def hold_twist(self, dt):
        """after the profile (rest gap): hold the segment's goal (the reference at T)."""
        rp, rv = self._refs(self.T, self.sb.pose()[2])
        return self._twist(rp, rv)

    def zero_twist(self, dt):
        """no segment and no goal (abort / first rest gap): brake inside the box from the last command."""
        sb = self.sb
        p0 = sb.pose()
        a0 = self.mpc.brake(self.vcmd)
        self.vcmd, tw = BaseMPC.twist_command(p0, self.vcmd, a0)
        sb._v = tw.copy()
        return tw

    def within_tol(self):
        from world_model.v2.robots.yor_base import swerve as SW
        e, ey = self.error()
        return bool(e < SW.POS_TOL_M and abs(ey) < SW.THETA_TOL_RAD)

    def done(self):
        """after the reference ends (t >= T): done inside the settle tolerance, or inside the YOR tolerance once SETTLE_MAX_S has passed since the
        segment first entered it.  Settled = inside SETTLE_POS_M / SETTLE_YAW_RAD and stopped (stopped()).  At the wall cap T + SEG_TIMEOUT_S: ends; a timeout
        unless inside the YOR tolerance."""
        from world_model.v2.robots.yor_base import swerve as SW
        p = np.array(self.sb.pose(), float)
        self._ph.append(p)
        nw = int(round(SW.SETTLE_WIN_S / DT))
        if len(self._ph) > nw + 1:
            self._ph.pop(0)
        if self.t >= self.T and self.within_tol():
            e, ey = self.error()
            if self._tol_since is None:
                self._tol_since = self.wall
            if (e < SW.SETTLE_POS_M and abs(ey) < SW.SETTLE_YAW_RAD and self.stopped()) or self.wall - self._tol_since >= SW.SETTLE_MAX_S - 1e-9:
                return True
        if self.wall >= self.T + SW.SEG_TIMEOUT_S - 1e-9:
            self.timed_out = not self.within_tol()                  # inside the YOR tolerance at the cap (still settling): ends, not a timeout
            return True
        return False

    def stopped(self):
        """mean speed and yaw rate over the last SETTLE_WIN_S of measured poses below SETTLE_V_MPS / SETTLE_W_RADPS (False until the window is full)."""
        from world_model.v2.robots.yor_base import swerve as SW
        nw = int(round(SW.SETTLE_WIN_S / DT))
        if len(self._ph) < nw + 1:
            return False
        a, b = self._ph[0], self._ph[-1]
        T = nw * DT
        return bool(np.linalg.norm(b[:2] - a[:2]) / T < SW.SETTLE_V_MPS and abs(SW._wrap(b[2] - a[2])) / T < SW.SETTLE_W_RADPS)

    def error(self):
        from world_model.v2.robots.yor_base import swerve as SW
        p = self.sb.pose()
        return float(np.linalg.norm(p[:2] - self.goal[:2])), float(SW._wrap(p[2] - self.goal[2]))
