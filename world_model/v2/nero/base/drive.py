"""nero/base/drive.py -- the swerve base driver of a CarryEpisode (SIMULATION ONLY).  Promoted from smoke.BaseDrive (11-09).

A step hook of the episode: while a route runs it drives `SwerveBase` from a `PathFollower` (one trapezoid profile per segment at a speed LEVEL,
P hold on the segment goal in the rest gap after each); while idle it holds the steers and lets the wheel command decay (`SwerveBase.stop`).
The arms are held by the carry controller (joint references), they are not touched here (ASSUMED A4: no concurrent arm and base motion).

  ep.base_move(ref, branch=None)   (CarryEpisode method, calls BaseDriver.run)
      ref = {"route": [["line", d_m] | ["turn", deg], ...], "level": "L1" | "L2" | "L3"}   line d along the robot's CURRENT +x, turn deg CCW.
      Steps the episode until the route is finished (each segment ends inside the YOR MOVE_TO tolerance, swerve.POS_TOL_M / THETA_TOL_RAD, or at its wall cap T_seg + SEG_TIMEOUT_S: flag
      route_unfinished with the segment index, then abort) + END_SETTLE_S; branch(ep, t_rel) every 0.25 s of wall time, t_rel on the NOMINAL timeline.
      -> dict(start, end, nominal_end, err_mm, err_deg, T_s = measured elapsed until finished, T_nom_s = planned, T_max_s, timeouts).

Bounds: GAP_S (rest after each segment) = the G0 smoke gap, ASSUMED; END_SETTLE_S = the extra hold after the last gap of the G0 smoke, ASSUMED;
ROUTE_TOL_M / ROUTE_TOL_DEG (route_unfinished, ASSUMED) live in monitors.py.
"""
from __future__ import annotations

import copy

import numpy as np

from world_model.v2.nero.base import monitors as MON
from world_model.v2.nero.base import swerve as SW

DT = 0.005                 # = carry.DT (checked by the base tests)
GAP_S = 0.5                # ASSUMED s: rest after each route segment (G0 smoke)
END_SETTLE_S = 0.5         # ASSUMED s: extra hold after the last rest gap (G0 smoke ran route + 0.5 s)
BRANCH_PERIOD_S = 0.25     # same as the arm moves
PRE_STEER_MAX_S = 1.0      # ASSUMED s (USER 11-17 "wait for wheels"): the base stands STILL (twist 0) while the steer modules swing to +-90 deg before a "shift"; the shift starts when every module is within the swerve gate's
                           # gate_e0 (0.30 rad, existing ASSUMED) of that direction; after PRE_STEER_MAX_S without it the shift and the rest of the route are ABORTED and reported (flag shift_misaligned), never driven misaligned
ACC_WIN_STEPS = 10         # ASSUMED: achieved base acceleration = |v(t) - v(t - 0.05 s)| / 0.05 s of the base freejoint xy velocity (recording only; one step is contact-noisy)
from world_model.v2.stack.checks import base_stop as _BS      # pure; the checker mirrors PRE_STEER_MAX_S (and owns SHIFT_YAW_SCRUB_RAD)
assert SW.SEG_TIMEOUT_S == _BS.SEG_TIMEOUT_S, "SEG_TIMEOUT_S must be equal in swerve.py and base_stop.py (base_route imports it)"
assert PRE_STEER_MAX_S == _BS.PRE_STEER_MAX_S, "PRE_STEER_MAX_S must be equal in drive.py, base_route.py and base_stop.py"


def route_to_segments(route):
    """[["line", d_m] | ["turn", deg], ...] -> [("line", d_m) | ("turn", rad), ...]; validated."""
    out = []
    for seg in route:
        kind, a = seg[0], float(seg[1])
        if kind in ("line", "shift"):                       # "shift" (11-17, internal: the executor's holonomic sideways correction) = a line at rel_heading +pi/2
            out.append((str(kind), a))
        elif kind == "turn":
            out.append(("turn", float(np.radians(a))))
        else:
            raise ValueError(f"route segment must be line, shift or turn, got {kind!r}")
    return out


def nominal_end(p0, route):
    """nominal end pose (x, y, yaw) of `route` from the base pose p0 = (x, y, yaw): lines along the current heading, turns add to it."""
    x, y, yaw = float(p0[0]), float(p0[1]), float(p0[2])
    for kind, a in route_to_segments(route):
        if kind == "line":
            x, y = x + a * np.cos(yaw), y + a * np.sin(yaw)
        elif kind == "shift":                                # +a = along the base's own +y (left)
            x, y = x - a * np.sin(yaw), y + a * np.cos(yaw)
        else:
            yaw += a
    return np.array([x, y, yaw])


class BaseDriver:
    """step hook; registered by CarryEpisode(base="swerve") at the END of its constructor (so it runs after the carry step, like smoke.BaseDrive)."""

    def __init__(self, ep, sb):
        self.ep, self.sb = ep, sb
        self.reset()
        ep.step_hooks.append(self)

    def reset(self):
        self.queue, self.pf, self.gap_left, self.seg_err = [], None, 0.0, []
        self.seg_idx, self.seg_kind, self.last, self._pend, self.gap = -1, "", None, False, GAP_S
        self.active = False
        self.pre_left, self._pre_ok, self.pre_times, self.shift_aborted = None, False, [], False
        self.slip_peak = 0.0
        self.nom_t0, self.nom_t1, self.timeouts, self.aborted_index, self.T_nom, self.T_max, self._nom_end = [], [], [], None, 0.0, 0.0, 0.0
        self.acc_peak = {}                  # 11-13 recording only: segment index -> [peak achieved base acceleration m/s^2, episode time s]
        self._vh = []                       # last ACC_WIN_STEPS+1 world-frame base xy velocities (rolling window of the acceleration estimate)

    # ---- the route clock (same logic as smoke.BaseDrive) -------------------------------------------------------------------
    def start_route(self, route, gap=GAP_S):
        """route = [("line", m) | ("turn", rad)]; -> T_max [s] = sum (T_seg + SEG_TIMEOUT_S + gap) (+ PRE_STEER_MAX_S per shift): the longest the route can run (a segment ends inside the YOR
        tolerance or at its wall cap).  Also sets self.T_nom (the planned time, sum (T_seg + gap), = the checker's nominal timeline) and the nominal t0 / t1 of every segment."""
        self.queue, self.gap, self.gap_left, self.pf, self.seg_err, self.last, self._pend = list(route), gap, 0.0, None, [], None, False
        self.seg_idx, self.seg_kind = -1, ""
        T_nom = T_max = 0.0
        self.nom_t0, self.nom_t1, self.timeouts, self.aborted_index = [], [], [], None
        L = self.sb.lim
        self.pre_left, self._pre_ok, self.pre_times, self.shift_aborted = None, False, [], False
        for kind, a in route:
            if kind == "shift":
                T_nom += PRE_STEER_MAX_S                      # upper bound: the pre-steer phase before a shift (ends early once aligned); a REST phase of the nominal timeline
                T_max += PRE_STEER_MAX_S
            Ts = SW.trap_profile(a, L.v_max, L.a_max)[0] if kind in ("line", "shift") else SW.trap_profile(a, L.w_max, L.alpha_max)[0]
            self.nom_t0.append(T_nom)
            self.nom_t1.append(T_nom + Ts)
            T_nom += Ts + gap
            T_max += Ts + SW.SEG_TIMEOUT_S + gap
        self.T_nom, self.T_max = T_nom, T_max
        self._nom_end = T_nom
        self.active = True
        return T_max

    def actual_index(self):
        """the route segment the base is in (a rest gap or the pre-steer phase: the NEXT one; len(route) once every segment ended) -- the interrupted index of a stop NOW."""
        return self.seg_idx if self.pf is not None else self.seg_idx + 1

    def nominal_t(self):
        """position on the NOMINAL timeline (the one of base_stop.segment_table / base_route.route_duration): finished segments and gaps at their planned length plus the current reference time tau
        (clamped to the segment's t1 while the follower holds), the gap elapsed in a rest gap, the pre-steer time elapsed before a shift."""
        t0, t1, i = self.nom_t0, self.nom_t1, self.seg_idx
        if self.pf is not None:
            return t0[i] + min(self.pf.t, self.pf.T)
        if i >= 0:
            t = t1[i] + (self.gap - max(self.gap_left, 0.0))
            if self.pre_left is not None:
                t += min(PRE_STEER_MAX_S - self.pre_left, PRE_STEER_MAX_S)
            return min(t, self._nom_end)
        return (PRE_STEER_MAX_S - self.pre_left) if self.pre_left is not None else 0.0

    def finished(self):
        return not self.queue and self.pf is None and self.gap_left <= 0.0 and not self._pend

    def _advance(self):
        if self.pf is not None and self.pf.done():
            if self.pf.timed_out:                                  # USER 11-22: the segment did not reach the pose inside T_seg + SEG_TIMEOUT_S -> flag and abort the route
                e, ey = self.pf.error()
                self.timeouts.append(dict(seg=self.seg_idx, err_mm=1e3 * e, yaw_err_deg=float(np.degrees(ey))))
                if getattr(self.ep, "bmon", None) is not None:          # the G0 smoke episode has no base monitors: there the timeout is reported through self.timeouts only
                    self.ep.base_flag("route_unfinished", self.ep.k * DT, seg=self.seg_idx, err_mm=1e3 * e, yaw_err_deg=float(np.degrees(ey)), why="segment timeout",
                                      tol=f"T_seg + {SW.SEG_TIMEOUT_S} s ASSUMED; YOR tol {1e3 * SW.POS_TOL_M:.0f} mm / {SW.THETA_TOL_RAD} rad")
                self.abort()
                return
            self.last, self.pf, self.gap_left, self._pend = self.pf, None, self.gap, True
        if self.pf is None and self.gap_left <= 0.0 and self._pend:
            self.seg_err.append(self.last.error())          # segment error AFTER the rest gap (P hold on the segment's goal)
            self._pend = False
        if self.pf is None and self.gap_left <= 0.0 and self.queue:
            kind, a = self.queue[0]
            if kind == "shift" and not self._pre_ok:             # pre-steer phase (11-17): creep sideways at PRE_STEER_MPS until the modules point along +-y (the swerve gate would hold a short shift while they swing)
                if self.pre_left is None:
                    self.pre_left = PRE_STEER_MAX_S
                if self.sb.align_gate(np.array([0.0, float(np.sign(a)) * 0.05, 0.0])) >= 1.0:
                    self.pre_times.append(PRE_STEER_MAX_S - self.pre_left)
                elif self.pre_left > 0.0:
                    return
                else:                                              # timeout: never drive the shift misaligned
                    self.shift_aborted = True
                    self.pre_times.append(float("inf"))
                    self.queue = []
                    self.ep.base_flag("shift_misaligned", self.ep.k * DT, timeout_s=PRE_STEER_MAX_S, tol="PRE_STEER_MAX_S 1.0 s, gate_e0 0.30 rad ASSUMED")
                    self.pre_left, self._pre_ok = None, False
                    return
                self._pre_ok = True
            self.queue.pop(0)
            self.pre_left, self._pre_ok = None, False
            self.seg_idx, self.seg_kind = self.seg_idx + 1, kind
            self.pf = SW.PathFollower(self.sb)
            if kind == "shift":                                    # holonomic sideways drive, yaw held (USER 11-17): a line at rel_heading +pi/2 (a > 0 = left)
                self.pf.drive_line(a, rel_heading=np.pi / 2)
            else:
                (self.pf.drive_line if kind == "line" else self.pf.turn_in_place)(a)

    def abort(self):
        """drop the rest of the route; while still active, __call__ rate-limits the twist to 0 at the level's a / alpha (PathFollower._limit).
        The next route references the actual heading (yaw_nom cleared), not the aborted segment's goal."""
        self.aborted_index = self.actual_index() if (self.active and self.aborted_index is None) else self.aborted_index      # the segment this abort interrupts (the executor's resume reads it)
        self.queue, self.pf, self.last, self.gap_left, self._pend = [], None, None, 0.0, False
        self.sb.yaw_nom = None

    def phase(self):
        if not self.active or self.seg_idx < 0:
            return "pre" if self.active else "post"
        return f"seg{self.seg_idx}_{self.seg_kind}" if self.pf is not None else f"rest{self.seg_idx}"

    def moving(self):
        return self.active

    def __call__(self, ep):
        if self.active:
            self._advance()
            if self.pf is not None:
                tw = self.pf.step(DT)
            elif self.gap_left <= 0.0 and self.queue and self.queue[0][0] == "shift" and not self._pre_ok:
                self.pre_left -= DT
                tw = None
                self.sb.pre_steer(float(np.sign(self.queue[0][1])) * np.pi / 2, DT)
            else:
                self.gap_left -= DT
                tw = self.last.hold_twist(DT) if self.last is not None else SW.PathFollower(self.sb)._limit(np.zeros(3), DT)      # rest gap: P on the last goal
            if tw is not None:
                self.sb.apply(tw, DT)
        else:
            self.sb.stop()
        self.slip_peak = max(self.slip_peak, float(self.sb.wheel_slip().max()))
        self._record_acc(ep)

    def _record_acc(self, ep):
        """recording only (BA4): peak achieved base acceleration per route segment (rest gaps count to the segment before them)."""
        m, d = ep.m, ep.d
        a0 = m.jnt_dofadr[m.joint("floating_base").id]
        self._vh.append(np.array(d.qvel[a0:a0 + 2], float))
        if len(self._vh) > ACC_WIN_STEPS + 1:
            self._vh.pop(0)
        if self.active and len(self._vh) == ACC_WIN_STEPS + 1:
            a = float(np.linalg.norm(self._vh[-1] - self._vh[0])) / (ACC_WIN_STEPS * DT)
            if a > self.acc_peak.get(self.seg_idx, [-1.0, 0.0])[0]:
                self.acc_peak[self.seg_idx] = [a, float(ep.k * DT)]

    # ---- state for CarryEpisode.snapshot / restore -------------------------------------------------------------------------
    def state(self):
        """everything the route clock needs (the PathFollowers are shallow-copied: their arrays are never modified in place)."""
        sb = self.sb
        return dict(queue=list(self.queue), gap_left=self.gap_left, gap=self.gap, seg_err=list(self.seg_err), seg_idx=self.seg_idx, seg_kind=self.seg_kind,
                    pend=self._pend, pre=(self.pre_left, self._pre_ok), active=self.active, slip=self.slip_peak,
                    nom=(list(self.nom_t0), list(self.nom_t1), self._nom_end, self.T_nom, self.T_max), timeouts=list(self.timeouts), aborted_index=self.aborted_index,
                    acc_peak={k: list(v) for k, v in self.acc_peak.items()}, vh=[v.copy() for v in self._vh],
                    pf=None if self.pf is None else copy.copy(self.pf), last=None if self.last is None else copy.copy(self.last),
                    sb=dict(th_cmd=sb.th_cmd.copy(), have_cmd=sb._have_cmd, sgn=sb._sgn.copy(), n_rev=sb.n_reversal, wi=sb._wi.copy(), yaw_off=sb.yaw_off,
                            v=sb._v.copy(), yaw_nom=sb.yaw_nom, lim=sb.lim))

    def set_state(self, s):
        self.queue, self.gap_left, self.gap, self.seg_err = list(s["queue"]), s["gap_left"], s["gap"], list(s["seg_err"])
        self.pre_left, self._pre_ok = s.get("pre", (None, False))
        self.seg_idx, self.seg_kind, self._pend, self.active, self.slip_peak = s["seg_idx"], s["seg_kind"], s["pend"], s["active"], s["slip"]
        self.acc_peak, self._vh = {k: list(v) for k, v in s.get("acc_peak", {}).items()}, [v.copy() for v in s.get("vh", [])]
        if "nom" in s:
            (self.nom_t0, self.nom_t1, self._nom_end, self.T_nom, self.T_max), self.timeouts, self.aborted_index = (list(s["nom"][0]), list(s["nom"][1]), *s["nom"][2:]), list(s["timeouts"]), s["aborted_index"]
        self.pf = None if s["pf"] is None else copy.copy(s["pf"])
        self.last = None if s["last"] is None else copy.copy(s["last"])
        b, sb = s["sb"], self.sb
        sb.th_cmd, sb._have_cmd, sb._sgn, sb.n_reversal, sb._wi = b["th_cmd"].copy(), b["have_cmd"], b["sgn"].copy(), b["n_rev"], b["wi"].copy()
        sb.yaw_off, sb._v, sb.yaw_nom, sb.lim = b["yaw_off"], b["v"].copy(), b["yaw_nom"], b["lim"]

    def drive_until_done(self, ep, branch=None):
        """step the episode until the route is finished (every segment ended inside the YOR tolerance or timed out and aborted, the last rest gap done) plus END_SETTLE_S, or until the cap
        T_max + END_SETTLE_S.  branch(ep, t_rel) every BRANCH_PERIOD_S of wall time with t_rel on the NOMINAL timeline (monotone).  Sets self.T_run_s (elapsed until finished, no settle),
        self.settle_s; returns the total elapsed [s]."""
        step = int(round(BRANCH_PERIOD_S / DT))
        n_cap = int(round((self.T_max + END_SETTLE_S) / DT))
        i, n_fin, t_prev = 0, None, 0.0
        while i < n_cap:
            if n_fin is None and self.finished():
                n_fin = i
            if n_fin is not None and i - n_fin >= int(round(END_SETTLE_S / DT)):
                break
            if branch is not None and i > 0 and i % step == 0:
                t_prev = max(t_prev, self.nominal_t() if n_fin is None else self._nom_end + (i - n_fin) * DT)
                branch(ep, t_prev)
            ep._step()
            i += 1
        self.T_run_s = (i if n_fin is None else n_fin) * DT
        self.settle_s = 0.0 if n_fin is None else (i - n_fin) * DT
        return i * DT

    # ---- one route --------------------------------------------------------------------------------------------------------
    def run(self, ref, branch=None):
        """run the route of `ref` at its level while the episode keeps the arms (steps the episode).  Raises ValueError on a bad level / segment."""
        from world_model.v2.nero.base import smoke as SM                         # LEVELS / level_limits live in smoke (the design's one level table); imported late (smoke imports carry)
        ep, sb = self.ep, self.sb
        level = ref.get("level", "L1")
        if level not in SM.LEVELS:
            raise ValueError(f"level must be one of {sorted(SM.LEVELS)}, got {level!r}")
        sb.lim = SM.level_limits(level)
        route = route_to_segments(ref["route"])
        p0 = sb.pose()
        nom = nominal_end(p0, ref["route"])
        T_max = self.start_route(route)
        self.acc_peak = {}
        n_mark = len(getattr(ep, "base_log", []))
        ep.mark_contents(f"base_start{n_mark}")
        T_run = self.drive_until_done(ep, branch)
        self.active = False
        ep.mark_contents(f"base_end{n_mark}")
        pb = sb.pose()
        dyaw = float((pb[2] - nom[2] + np.pi) % (2 * np.pi) - np.pi)
        e_m, e_deg = float(np.linalg.norm(pb[:2] - nom[:2])), float(np.degrees(dyaw))
        if (e_m > MON.ROUTE_TOL_M or abs(e_deg) > MON.ROUTE_TOL_DEG) and not self.timeouts:      # a segment timeout already flagged route_unfinished (with the segment index)
            ep.base_flag("route_unfinished", ep.k * DT, err_mm=1e3 * e_m, yaw_err_deg=e_deg, tol=f"{1e3 * MON.ROUTE_TOL_M:.0f} mm / {MON.ROUTE_TOL_DEG} deg ASSUMED")
        return dict(pre_steer_s=list(self.pre_times), shift_aborted=bool(self.shift_aborted), level=level, T_s=float(self.T_run_s), T_nom_s=float(self.T_nom), T_max_s=float(self.T_max), settle_s=float(self.settle_s), timeouts=list(self.timeouts), start=p0.tolist(), end=pb.tolist(), nominal_end=nom.tolist(), err_mm=e_m, err_m=e_m, err_deg=e_deg,        # NOTE: `err_mm` holds METRES (legacy name, kept so recorded numbers do not change); `err_m` is the same value, correctly named
                    
                    seg_pos_err_mm=[1e3 * e[0] for e in self.seg_err], seg_yaw_err_deg=[float(np.degrees(e[1])) for e in self.seg_err],
                    slip_peak_mps=self.slip_peak,
                    seg_acc_peak=[dict(seg=k, kind=route[k][0], a_peak_mps2=v[0], t_s=v[1], a_cmd_mps2=float(sb.lim.a_max if route[k][0] in ("line", "shift") else sb.lim.alpha_max))
                                  for k, v in sorted(self.acc_peak.items()) if 0 <= k < len(route)])      # BA4 recording: achieved |a_xy| (0.05 s window) vs the level's command (line: m/s^2, turn: a_cmd is rad/s^2)
