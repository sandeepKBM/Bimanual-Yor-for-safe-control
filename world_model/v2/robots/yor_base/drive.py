"""robots/yor_base/drive.py -- the swerve base driver of a CarryEpisode (SIMULATION ONLY).  Promoted from smoke.BaseDrive (11-09).

A step hook of the episode: while a route runs it drives `SwerveBase` from a route follower built by the injected factory make_follower(sb, box)
(the backends pass controllers/base_mpc.MPCFollower: the base MPC inside the admitted command box, core/base_box.CommandBox; one trapezoid
reference per segment, hold on the segment goal in the rest gap after each; robots/ may not import controllers/); while idle it holds the steers and lets the wheel command decay (`SwerveBase.stop`).
The arms are held by the carry controller (joint references), they are not touched here (ASSUMED A4: no concurrent arm and base motion), except in
whole-body tracking (H5, the HPP planner): `start_track(refs)` follows a timed SE2 reference while the arms track their own joint references.

  ep.base_move(ref, branch=None)   (CarryEpisode method, calls BaseDriver.run)
      ref = {"route": [["line", d_m] | ["turn", deg], ...], "box": CommandBox | {"v", "a", "w", "alpha"}}   (a "level" key is refused: levels are removed, USER 2026-12-03)   line d along the robot's CURRENT +x, turn deg CCW.
      Steps the episode until the route is finished (each segment ends inside the YOR MOVE_TO tolerance, swerve.POS_TOL_M / THETA_TOL_RAD, or at its wall cap T_seg + SEG_TIMEOUT_S: flag
      route_unfinished with the segment index, then abort) + END_SETTLE_S; branch(ep, t_rel) every 0.25 s of wall time, t_rel on the NOMINAL timeline.
      -> dict(start, end, nominal_end, err_mm, err_deg, T_s = measured elapsed until finished, T_nom_s = planned, T_max_s, timeouts).

Bounds: GAP_S (rest after each segment) = the G0 smoke gap, ASSUMED; END_SETTLE_S = the extra hold after the last gap of the G0 smoke, ASSUMED;
ROUTE_TOL_M / ROUTE_TOL_DEG (route_unfinished, ASSUMED) live in monitors.py.
"""
from __future__ import annotations

import copy

import numpy as np

from world_model.v2.robots.yor_base import monitors as MON
from world_model.v2.robots.yor_base import swerve as SW
from world_model.v2.core.route import nominal_end, route_to_segments  # noqa: F401  (the route geometry)
from world_model.v2.core import contracts as CT
from world_model.v2.core import base_box as BX

DT = 0.005                 # = carry.DT (checked by the base tests)
GAP_S = 0.5                # ASSUMED s: rest after each route segment (G0 smoke)
END_SETTLE_S = 0.5         # ASSUMED s: extra hold after the last rest gap (G0 smoke ran route + 0.5 s)
BRANCH_PERIOD_S = 0.25     # same as the arm moves
def _trk_copy(tr):
    """copy of the tracking state (lists copied, the follower copied as for routes: it holds the SwerveBase, never deep-copy it)."""
    if tr is None:
        return None
    out = {k: (list(v) if isinstance(v, list) else copy.copy(v) if k == "fol" else v) for k, v in tr.items()}
    if isinstance(tr.get("tube"), dict):                              # the tube record's series are per-branch (a restored snapshot must not see the later steps); r and the refs are read-only
        out["tube"] = {k: (list(v) if isinstance(v, list) else v) for k, v in tr["tube"].items()}
    return out


TRACE_EVERY = 5            # ASSUMED: one trace row per this many control steps (5 = 40 Hz at DT = 0.005); 0 = no trace (set drive.TRACE_EVERY).  Training data of any future drive (USER 2026-12-15, data-driven drift model)
TRACE_MAX_ROWS = 60000     # ASSUMED: rows kept per drive (a drive longer than 60000 x TRACE_EVERY steps keeps the first rows and says so)
TRACE_COLS = ("t_s", "ref_x", "ref_y", "ref_yaw", "ref_vx", "ref_vy", "ref_wz", "x", "y", "yaw", "vx", "vy", "wz",
              "steer0", "steer1", "steer2", "steer3", "steer_rate0", "steer_rate1", "steer_rate2", "steer_rate3", "wheel_w0", "wheel_w1", "wheel_w2", "wheel_w3",
              "gate", "cmd_vx", "cmd_vy", "cmd_wz", "clock_rate", "load_kg")
TRACE_DOC = ("per-step record of the base drive (sim truth, no sensing model): world-frame reference pose / twist (NaN in route mode: the route follower has no sampled reference), measured pivot-centre pose and its twist "
             "(finite difference over one trace period), steer angles [rad] and rates [rad/s] and wheel speeds [rad/s] of the 4 modules (swerve.MODULES order), the alignment gate, the commanded body twist (robot frame), "
             "the path-clock rate (1 outside wb_track), the carried load mass [kg] (the weld / load bodies of the episode)")
TUBE_SLOW_FRAC = 0.5       # ASSUMED: the tube factor of the path clock is 1 while (measured deviation + the reference run-ahead of the clock's own stop) is <= (1 - this fraction) of r, and falls to 0 as it approaches r
TUBE_PREVIEW_EVERY = 10    # ASSUMED: control steps between two clock-stop previews (the preview replays path_clock.clock_step to rest: 20 Hz at DT = 0.005)
TUBE_PREVIEW_MAX = 4000    # MODEL cap on the preview's steps (20 s of clock time; a clock that has not stopped by then counts its whole run-ahead)
TRACK_STILL = 1e-9         # MODEL: a tracked base reference whose pose spread is below this stands still (moving() False: the load may rest on its support)
PRE_STEER_MAX_S = 1.0      # ASSUMED s (USER 11-17 "wait for wheels"): the base stands STILL (twist 0) while the steer modules swing to +-90 deg before a "shift"; the shift starts when every module is within the swerve gate's
                           # gate_e0 (0.30 rad, existing ASSUMED) of that direction; after PRE_STEER_MAX_S without it the shift and the rest of the route are ABORTED and reported (flag shift_misaligned), never driven misaligned
PRE_STEER_KINDS = ("shift", "line")   # segment kinds with the pre-steer REST phase before them: shift (USER 11-17 "wait for wheels"); line (owner fix
                                     # 2026-12-04, PENDING the user's ruling: the line start after a turn lagged the reference while the modules swung)
ACC_WIN_STEPS = 10         # ASSUMED: achieved base acceleration = |v(t) - v(t - 0.05 s)| / 0.05 s of the base freejoint xy velocity (recording only; one step is contact-noisy)






TUBE_WIN_BACK_S = 3.0           # ASSUMED s: the nearest-planned-pose search window reaches this far BEHIND the path clock (the base may lag the clock)
TUBE_WIN_FWD_S = 1.0            # ASSUMED s: ... and this far AHEAD of it
def spatial_nearest(base, p, x0, rho, back_s=None, fwd_s=None):
    """review F2 (USER 2026-12-15 "Both"): the planned pose nearest to the measured pose p = (x, y, psi) in the card's metric sqrt(dxy^2 + (rho dpsi)^2) (runs/end_error_card: perpendicular distance to the nearest planned pose),
    searched over the samples of `base` (n, 3) within [x0 - back, x0 + fwd] (x0 = the path clock's sample index; the window is clamped to the path, so before the first / past the last planned pose the nearest pose is that END pose
    and the deviation is the FULL offset from it: an overshoot past the end is not hidden by an along-track projection).  -> (index j, dev = |dxy| + rho |dpsi| at j): the number the tube radius r[j] is compared with
    (the tube's own metric, hpp_plan _half_bound).  A robot that lags along its path stays at ~0 (it is nearest to a pose behind the clock); one displaced sideways by more than r exceeds it."""
    n = len(base)
    lo = int(np.floor(x0 - (TUBE_WIN_BACK_S if back_s is None else back_s) / DT))
    hi = int(np.ceil(x0 + (TUBE_WIN_FWD_S if fwd_s is None else fwd_s) / DT))
    lo, hi = max(0, min(lo, n - 1)), max(0, min(hi, n - 1))
    seg = np.asarray(base[lo:hi + 1], float)
    dxy = seg[:, :2] - np.asarray(p[:2], float)
    dpsi = np.arctan2(np.sin(seg[:, 2] - p[2]), np.cos(seg[:, 2] - p[2]))
    m = np.sqrt(np.sum(dxy * dxy, axis=1) + (rho * dpsi) ** 2)
    k = int(np.argmin(m))
    return lo + k, float(np.linalg.norm(dxy[k]) + rho * abs(float(dpsi[k])))


class BaseDriver(CT.BaseDriver):
    """step hook; registered by CarryEpisode(base="swerve") at the END of its constructor (so it runs after the carry step, like smoke.BaseDrive)."""

    def __init__(self, ep, sb, make_follower):
        """make_follower(sb, box) -> a route follower (drive_line, turn_in_place, step, hold_twist, zero_twist, track, horizon, done, error, t, T, timed_out)."""
        self.ep, self.sb, self.make_follower = ep, sb, make_follower
        self.box = None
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
        self._trace, self._tr_prev, self._tr_n = [], None, 0       # per-step record (TRACE_COLS), emitted by run() / stop_track()
        self._vh = []                       # last ACC_WIN_STEPS+1 world-frame base xy velocities (rolling window of the acceleration estimate)

    # ---- the route clock (same logic as smoke.BaseDrive) -------------------------------------------------------------------
    def start_route(self, route, box, gap=GAP_S):
        """route = [("line", m) | ("turn", rad) | ("shift", m)], box = the command box (core/base_box.CommandBox); -> T_max [s] = sum (T_seg + SEG_TIMEOUT_S + gap) (+ PRE_STEER_MAX_S per shift): the longest the route can run (a segment ends inside the YOR
        tolerance or at its wall cap).  Also sets self.T_nom (the planned time, sum (T_seg + gap), = the checker's nominal timeline) and the nominal t0 / t1 of every segment."""
        self.queue, self.gap, self.gap_left, self.pf, self.seg_err, self.last, self._pend = list(route), gap, 0.0, None, [], None, False
        self.seg_idx, self.seg_kind = -1, ""
        T_nom = T_max = 0.0
        self.nom_t0, self.nom_t1, self.timeouts, self.aborted_index = [], [], [], None
        self.box = BX.from_dict(box)
        self.pre_left, self._pre_ok, self.pre_times, self.shift_aborted = None, False, [], False
        self.sb.xy_nom = None                                      # the route's position chain starts at the measured pose (the route is planned from it)
        for kind, a in route:
            if kind in PRE_STEER_KINDS:
                T_nom += PRE_STEER_MAX_S                      # upper bound: the pre-steer phase before a shift (ends early once aligned); a REST phase of the nominal timeline
                T_max += PRE_STEER_MAX_S
            Ts = BX.segment_time(kind, a, self.box)                # the follower's reference duration (core/base_box: one law for the driver, the stop rows, the route checks)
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
                                      tol=f"T_seg + {SW.SEG_TIMEOUT_S} s USER 2026-12-14; YOR tol {1e3 * SW.POS_TOL_M:.0f} mm / {SW.THETA_TOL_RAD} rad")
                self.abort()
                return
            self.last, self.pf, self.gap_left, self._pend = self.pf, None, self.gap, True
        if self.pf is None and self.gap_left <= 0.0 and self._pend:
            self.seg_err.append(self.last.error())          # segment error AFTER the rest gap (P hold on the segment's goal)
            self._pend = False
        if self.pf is None and self.gap_left <= 0.0 and self.queue:
            kind, a = self.queue[0]
            if kind in PRE_STEER_KINDS and not self._pre_ok:             # pre-steer phase (11-17): creep sideways at PRE_STEER_MPS until the modules point along +-y (the swerve gate would hold a short shift while they swing)
                if self.pre_left is None:
                    self.pre_left = PRE_STEER_MAX_S
                d = np.array([0.0, float(np.sign(a)) * 0.05, 0.0]) if kind == "shift" else np.array([float(np.sign(a)) * 0.05, 0.0, 0.0])
                if self.sb.align_gate(d) >= 1.0:
                    self.pre_times.append(PRE_STEER_MAX_S - self.pre_left)
                elif self.pre_left > 0.0:
                    return
                elif kind == "line":                               # line: after PRE_STEER_MAX_S drive anyway (the swerve gate holds the speed while a module swings)
                    self.pre_times.append(float("inf"))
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
            self.pf = self.make_follower(self.sb, self.box)
            if kind == "shift":                                    # holonomic sideways drive, yaw held (USER 11-17): a line at rel_heading +pi/2 (a > 0 = left)
                self.pf.drive_line(a, rel_heading=np.pi / 2)
            else:
                (self.pf.drive_line if kind == "line" else self.pf.turn_in_place)(a)

    def abort(self):
        """drop the rest of the route; while still active, __call__ brakes the twist to 0 inside the command box (follower.zero_twist).
        The next route references the actual heading and position (yaw_nom, xy_nom cleared), not the aborted segment's goal."""
        self.aborted_index = self.actual_index() if (self.active and self.aborted_index is None) else self.aborted_index      # the segment this abort interrupts (the executor's resume reads it)
        self.queue, self.pf, self.last, self.gap_left, self._pend = [], None, None, 0.0, False
        self.sb.yaw_nom = None
        self.sb.xy_nom = None

    def phase(self):
        if not self.active or self.seg_idx < 0:
            return "pre" if self.active else "post"
        return f"seg{self.seg_idx}_{self.seg_kind}" if self.pf is not None else f"rest{self.seg_idx}"

    def moving(self):
        tr = getattr(self, "trk", None)
        return self.active or (tr is not None and tr["moves"])          # a tracked reference that stands still (P1 / P3) is not base motion

    # ---- whole-body tracking (H5) -----------------------------------------------------------------------------------------
    def start_track(self, refs, box):
        """follow refs["base"] (n+1, 3) = x, y, yaw of the module-pivot centre (world; the pose SwerveBase.pose() reads) at the control period, with the
        feed-forward refs["base_d"] (world-frame xdot, ydot, yawdot), by the route follower's MPC inside the command box `box` (follower.track: the
        reference sampled at the plan's knots; the steers aim at the planned twist, the alignment gate lowers the sent one).  No new numbers."""
        if self.active:
            raise RuntimeError("start_track while a route runs")
        box = BX.from_dict(box)
        self._trace, self._tr_prev, self._tr_n = [], None, 0
        b = np.asarray(refs["base"], float)
        self.trk = dict(base=b, base_d=np.asarray(refs["base_d"], float), k=0, e_pos=[], e_yaw=[], gate=[],
                        fol=self.make_follower(self.sb, box), box=BX.as_dict(box), p0=self.sb.pose().tolist(),
                        moves=bool(np.ptp(b, axis=0).max() > TRACK_STILL), stop_req=None)
        tube = refs.get("tube")                                         # the planner's tube radius r(t) at the reference samples (planners/hpp_plan.tube_radius); None = no tube on this part
        if tube is not None and self.trk["moves"]:
            from world_model.v2.robots.yor_base import clearance_probe as CP
            r = np.asarray(tube["r"], float)
            if len(r) != len(b):
                raise ValueError(f"refs['tube']['r'] has {len(r)} samples, the base reference {len(b)}")
            probe = getattr(self.ep, "clearance_probe", None)
            load = probe.load_g if (probe is not None and probe.load_active()) else ()
            rho_geo = float(CP.rho_max_over_part(self.ep, refs, load))                      # MODEL RHO_MAX of this episode's geometry over the part
            rho = max(rho_geo, float(tube["rho"])) if tube.get("rho") is not None else rho_geo     # the plan's rho = the card's lever R (the measure e(v) was measured with): never below it
            if probe is not None:                                                            # the believed-clearance check period from the plan (MODEL, clearance_probe.query_period)
                probe.query_every = CP.query_period(tube.get("v_point_max"))
            self.trk["query_every"] = None if probe is None else int(probe.query_every)
            self.trk["tube"] = dict(r=r, rho=rho, rho_geo=rho_geo, rho_plan=tube.get("rho"), dev=[], dev_time=[], j=[], r_at=[], slack=[], exit=None, stop_dev=0.0, stop_dev_max=0.0, n_prev=0, refs=refs if "lim_a" in refs else None)

    def _ref_at(self, x):
        """the reference pose and feed-forward at the fractional sample index x (clamped to the reference)."""
        tr = self.trk
        n = len(tr["base"])
        x = min(max(float(x), 0.0), n - 1.0)
        k = min(int(x), n - 2) if n > 1 else 0
        w = x - k if n > 1 else 0.0
        k1 = min(k + 1, n - 1)
        ref = (1 - w) * tr["base"][k] + w * tr["base"][k1]
        ref[2] = tr["base"][k][2] + w * float(SW._wrap(tr["base"][k1][2] - tr["base"][k][2]))
        ff = (1 - w) * tr["base_d"][k] + w * tr["base_d"][k1]
        return ref, ff

    def _track_twist(self):
        tr, sb = self.trk, self.sb
        fol = tr["fol"]
        tk = fol.horizon()
        if "tau" in tr:                                                # path clock (executor wb_track): the reference at tau + r t_k, feed-forward scaled by r
            x0, rate = tr["tau"] / DT, tr["r"]
            tr["r_log"].append(tr["r"])
        else:
            x0, rate = float(tr["k"]), 1.0
        rp, rv = np.zeros((len(tk), 3)), np.zeros((len(tk), 3))
        for i, t in enumerate(tk):
            xi = x0 + rate * t / DT
            rp[i], ff = self._ref_at(xi)
            rv[i] = rate * ff if xi < len(tr["base"]) - 1 else 0.0     # past the end the reference stands still
        ref0, _ = self._ref_at(x0)
        p = sb.pose()
        tr["e_pos"].append(float(np.linalg.norm(ref0[:2] - p[:2])))
        tr["e_yaw"].append(abs(float(SW._wrap(ref0[2] - p[2]))))
        tube = None
        tb = tr.get("tube")
        if tb is not None:                                              # the tube radius at the planned pose NEAREST to the base, and the measured (spatial) deviation from it (review F2, USER 2026-12-15 "Both")
            grid = np.arange(len(tr["base"]), dtype=float)
            j = self._tube_measure(tb, tr["base"], p, x0, ref0)
            xs = np.array([float(j) + rate * t / DT for t in tk])      # the rows' reference point: the nearest pose, advanced at the clock rate over the horizon
            tube = dict(r=np.interp(xs, grid, tb["r"]), rho=tb["rho"], ref_p=np.array([self._ref_at(x)[0] for x in xs]))
        tw = fol.track(rp, rv, tube)
        if tb is not None:
            tb["slack"].append(float(fol.last_tube_info["tube_slack"]) if fol.last_tube_info is not None else 0.0)
        g = float(getattr(fol, "last_gate", 1.0))
        tr["gate"].append(g)
        if g < 1.0 - 1e-9 and "gate_drop" not in tr:                  # diagnosis: the first step the alignment gate reduces the twist
            tr["gate_drop"] = dict(k=tr["k"], tw=np.asarray(fol.last_plan_twist).tolist(), gate=g, steer=sb.steer().tolist(),
                                   v_hold=float(sb.lim.v_hold), v_floor=float(sb.lim.v_floor))
        tr["k"] += 1
        return tw, np.asarray(fol.last_plan_twist, float)

    @staticmethod
    def _tube_measure(tb, base, p, x0, ref0):
        """append this step's tube numbers to tb: j = the planned pose nearest to the base (spatial_nearest), r_at = r[j], dev = |dxy| + rho |dpsi| from it (THE stop quantity), dev_time = the time-synced deviation from
        the clock's reference ref0 (RECORD ONLY: it also counts along-track lag, so it never stops a run).  -> j."""
        j, dev_s = spatial_nearest(base, p, x0, tb["rho"])
        tb["j"].append(int(j))
        tb["r_at"].append(float(tb["r"][j]))
        tb["dev"].append(dev_s)
        tb["dev_time"].append(float(np.linalg.norm(ref0[:2] - p[:2]) + tb["rho"] * abs(float(SW._wrap(ref0[2] - p[2])))))
        return j

    def track_clock(self, tau, r):
        """the executor's path clock for the next step (tau [s] along the reference, rate r)."""
        if self.trk is not None:
            self.trk["tau"], self.trk["r"] = float(tau), float(r)
            self.trk.setdefault("r_log", [])

    def request_stop(self, kind, **kw):
        """a stop monitor fired (base_tube_exit / base_clearance_low; review 12-15 #3): the drive ENDS ALONG ITS PATH.  track_gate() returns r_goal = 0 from now on, so the executor's path clock decelerates the reference
        to rest within the plan's lim_a (the hpp_recovery stop: the same clock_step), the base follows it, and executor._run_wb leaves its loop once the clock has rested (stop_requested() and r = 0)."""
        tr = self.trk
        if tr is not None and tr.get("stop_req") is None:
            tr["stop_req"] = dict(kind=kind, k=int(tr["k"]), t_s=float(self.ep.k * DT), **kw)

    def stop_requested(self):
        tr = self.trk
        return None if tr is None else tr.get("stop_req")

    def track_gate(self):
        """the clock's r_goal: the alignment gate of the last tracking step, lowered to the tube factor (the follower's row margin, and the measured deviation against the tube radius) (1 before the first step); 0 once a stop
        monitor fired (request_stop)."""
        tr = self.trk
        if tr is not None and tr.get("stop_req") is not None:
            return 0.0
        g = float(tr["gate"][-1]) if tr is not None and tr["gate"] else 1.0
        tb = None if tr is None else tr.get("tube")
        if tb is not None and tb["dev"]:
            self._stop_run_ahead(tr, tb)                                # recorded (stop_run_ahead_max_m); no longer added to dev: the deviation is spatial (nearest pose), a reference running ahead of a held base does not move it
            r0, dev = max(tb["r_at"][-1], 1e-9), tb["dev"][-1]
            g = min(g, float(tr["fol"].last_tube_gate), float(np.clip((r0 - dev) / (TUBE_SLOW_FRAC * r0), 0.0, 1.0)))
        return g

    def _stop_run_ahead(self, tr, tb):
        """how far the REFERENCE would run ahead of a base that stands still while the path clock stops at its own limits: replay path_clock.clock_step with r_goal = 0 from the clock's (tau, r) to rest and take the tube
        metric |d ref_xy| + RHO_MAX |d ref_yaw| between now and there (the alignment gate can hold the base while the clock needs its plan-limit deceleration: the measured deviation then grows by this much).  MODEL, worst case
        (base held); refreshed every TUBE_PREVIEW_EVERY steps.  0 without a clock (no y_d / lim_a in the refs).  Diagnosis 2026-12-15: the smoke's base_tube_exit was this run-ahead (gate 0.05, clock rate 1.0 -> 0.95 in 0.4 s)."""
        refs = tb.get("refs")
        c = getattr(self.ep, "_clock", None)
        if refs is None or "tau" not in tr or c is None:
            return 0.0
        clock_step = getattr(self, "clock_step", None)                   # injected by the executor (executor._wb_piece: controllers/path_clock.clock_step, the one clock); robots/ may not import controllers/
        if clock_step is None:
            return 0.0
        if tr["k"] % TUBE_PREVIEW_EVERY == 0 or "stop_dev" not in tb:
            tau0, r0, T = tr["tau"], tr["r"], float(c["T"])
            tau, r, n = tau0, r0, 0
            while r > 1e-6 and tau < T - 1e-12 and n < TUBE_PREVIEW_MAX:
                tau, r = clock_step(refs, tau, r, 0.0, T)
                n += 1
            a, _ = self._ref_at(tau0 / DT)
            b, _ = self._ref_at(tau / DT)
            tb["stop_dev"] = float(np.linalg.norm(b[:2] - a[:2]) + tb["rho"] * abs(float(SW._wrap(b[2] - a[2]))))
            tb["stop_dev_max"] = max(tb["stop_dev_max"], tb["stop_dev"])
            tb["n_prev"] += 1
        return tb["stop_dev"]

    @staticmethod
    def _tube_record(tr):
        """the per-drive tube record (None without a tube): r min and where [sample index], the largest deviation and its ratio to r, slack max, stop reason."""
        tb = tr.get("tube")
        if tb is None:
            return None
        r_at = np.asarray(tb["r_at"] or [float("nan")])
        dev = np.asarray(tb["dev"] or [0.0])
        ratio = dev / np.maximum(r_at, 1e-9)
        i = int(np.argmax(ratio))
        dt_ = np.asarray(tb.get("dev_time") or [0.0])
        jj = np.asarray(tb.get("j") or [0])
        return dict(dev_time_max_m=float(dt_.max()), dev_time_over_r_max=float((dt_ / np.maximum(r_at if len(r_at) == len(dt_) else 1e-9, 1e-9)).max()), metric="spatial: |dxy| + rho |dpsi| at the planned pose nearest in sqrt(dxy^2 + (rho dpsi)^2), window drive.TUBE_WIN_BACK_S / TUBE_WIN_FWD_S (ASSUMED); dev_time_* = the time-synced deviation (recorded only)",
                    n_nearest_idx=int(len(jj)), rho_max_m=float(tb["rho"]), rho_geo_m=float(tb.get("rho_geo", float("nan"))), rho_plan_m=tb.get("rho_plan"), r_min_m=float(np.nanmin(tb["r"])), r_min_at_sample=int(np.nanargmin(tb["r"])), dev_max_m=float(dev.max()), dev_over_r_max=float(ratio.max()), dev_over_r_at_sample=i,
                    r_there_m=float(r_at[i]), slack_max_m=float(max(tb["slack"] or [0.0])), stop_run_ahead_max_m=float(tb.get("stop_dev_max", 0.0)), n_slack_steps=int(sum(1 for v in tb["slack"] if v > 1e-6)), n_fallback=int(tr["fol"].mpc.n_tube_fallback), exit=tb["exit"])

    def stop_track(self):
        """end tracking -> record dict(n, pos_err p50 / p95 / max [m], yaw_err ... [deg], start, end, end_ref)."""
        tr, self.trk = self.trk, None
        ep_, ey = np.asarray(tr["e_pos"] or [0.0]), np.degrees(np.asarray(tr["e_yaw"] or [0.0]))
        st = lambda a: dict(p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), max=float(a.max()))
        g = np.asarray(tr["gate"] or [1.0])
        every = max(1, int(round(0.1 / DT)))                           # the error series every 0.1 s (diagnosis)
        return dict(kind="wb_track", box=tr["box"], n=len(tr["e_pos"]), pos_err_m=st(ep_), yaw_err_deg=st(ey), start=tr["p0"], moves=tr["moves"],
                    gate_min=float(g.min()), gate_frac_below_1=float((g < 1.0 - 1e-9).mean()), gate_drop=tr.get("gate_drop"),
                    clock_r_min=float(min(tr.get("r_log") or [1.0])), tube=self._tube_record(tr),
                    series=dict(dt_s=every * DT, pos_err_m=ep_[::every].tolist(), yaw_err_deg=ey[::every].tolist(), gate=g[::every].tolist(),
                                r=list((tr.get("r_log") or [])[::every])),
                    end=self.sb.pose().tolist(), end_ref=tr["base"][-1].tolist(), slip_peak_mps=float(self.slip_peak), trace=self._trace_record(), stop_req=tr.get("stop_req"), clearance_query_every=tr.get("query_every"))

    def __call__(self, ep):
        if getattr(self, "trk", None) is not None:
            tw, tw_dir = self._track_twist()
            self.sb.apply(tw, DT, steer_tw=tw_dir)                    # the steers aim at the ungated twist (no hold deadlock below v_hold)
            self.slip_peak = max(self.slip_peak, float(self.sb.wheel_slip().max()))
            self._tube_stop(ep)
            self._clear_stop(ep)
            tr = self.trk
            x0 = tr["tau"] / DT if "tau" in tr else float(tr["k"] - 1)
            r0, f0 = self._ref_at(x0)
            self._trace_step(ep, (r0, f0), self.sb._v, tr["gate"][-1] if tr["gate"] else 1.0, tr.get("r", 1.0))
            return
        if self.active:
            self._advance()
            if self.pf is not None:
                tw = self.pf.step(DT)
            elif self.gap_left <= 0.0 and self.queue and self.queue[0][0] in PRE_STEER_KINDS and not self._pre_ok:
                self.pre_left -= DT
                tw = None
                self.sb.pre_steer(float(np.sign(self.queue[0][1])) * np.pi / 2 if self.queue[0][0] == "shift" else 0.0, DT)
            else:
                self.gap_left -= DT
                tw = self.last.hold_twist(DT) if self.last is not None else self.make_follower(self.sb, self.box).zero_twist(DT)      # rest gap: P on the last goal
            if tw is not None:
                self.sb.apply(tw, DT)
        else:
            self.sb.stop()
        self.slip_peak = max(self.slip_peak, float(self.sb.wheel_slip().max()))
        self._record_acc(ep)
        self._clear_stop(ep)
        if self.active:
            fol = self.pf if self.pf is not None else self.last          # the follower that produced this step's twist (a rest gap / pre-steer: the last segment's hold)
            g = float(getattr(fol, "last_gate", 1.0)) if fol is not None else 1.0
            ref = None
            if fol is not None and hasattr(fol, "ref_now"):              # route mode: the time reference of the running segment (rest gap: the last goal)
                ref = fol.ref_now(None if self.pf is not None else fol.T)
            self._trace_step(ep, ref, self.sb._v, g, 1.0)

    def _load_kg(self, ep):
        c = getattr(ep, "carried", None)
        if not c:
            return 0.0
        return float(sum(ep.m.body_mass[b] for b in c))

    def _trace_step(self, ep, ref=None, tw=None, gate=1.0, rate=1.0):
        """one TRACE_COLS row every TRACE_EVERY control steps (training data for a data-driven model of the tracker; see TRACE_DOC)."""
        if TRACE_EVERY <= 0 or not hasattr(self.sb, "steer_v"):
            return
        self._tr_n += 1
        if self._tr_n % TRACE_EVERY != 0 or len(self._trace) >= TRACE_MAX_ROWS:
            return
        sb, t = self.sb, ep.k * DT
        p = sb.pose()
        prev, self._tr_prev = self._tr_prev, (t, p.copy())
        if prev is None or t - prev[0] <= 0.0:
            v = np.zeros(3)
        else:
            v = np.array([p[0] - prev[1][0], p[1] - prev[1][1], float(SW._wrap(p[2] - prev[1][2]))]) / (t - prev[0])
        rp, rv = (ref if ref is not None else (np.full(3, np.nan), np.full(3, np.nan)))
        st_rate = [float(sb.d.qvel[i]) for i in sb.steer_v]
        w = [float(sb.d.qvel[i]) for i in sb.drive_v]
        c = np.full(3, np.nan) if tw is None else np.asarray(tw, float)
        self._trace.append([round(float(x), 6) for x in (t, *rp, *rv, *p, *v, *sb.steer(), *st_rate, *w, gate, *c, rate, self._load_kg(ep))])

    def _trace_record(self):
        rows = self._trace
        self._trace, self._tr_prev, self._tr_n = [], None, 0
        return dict(cols=list(TRACE_COLS), dt_s=TRACE_EVERY * DT, n=len(rows), rows=rows, capped=bool(len(rows) >= TRACE_MAX_ROWS), doc=TRACE_DOC) if TRACE_EVERY > 0 else None

    def _tube_stop(self, ep):
        """base_tube_exit (U flag): the tube-row slack stayed > 0 for STOP_SLACK_STEPS (ASSUMED 20 = 0.1 s), or the measured deviation |dxy| + RHO_MAX |dpsi| from the reference exceeds the tube radius there
        (measured pose and reference only: no truth)."""
        tb = self.trk.get("tube")
        if tb is None:
            return
        if getattr(ep, "bmon", None) is None:                  # review F7 2026-12-15: a run with a tube MUST have the base monitors (the stop and the U flag go through them); never silently run without the stop
            raise RuntimeError("drive._tube_stop: a tube run needs episode base monitors (ep.bmon is None): the tube stop would be silently disabled")
        if tb["exit"] is not None or not self.moving():
            return
        from world_model.v2.robots.yor_base import clearance_probe as CP
        run = int(self.trk["fol"].slack_run)
        dev, r0 = tb["dev"][-1], tb["r_at"][-1]
        why = f"tube-row slack > 0 for {CP.STOP_SLACK_STEPS} steps (ASSUMED)" if run >= CP.STOP_SLACK_STEPS else "measured deviation > tube radius" if dev > r0 else None
        if why is not None:
            tb["exit"] = dict(why=why, k=self.trk["k"], dev_m=float(dev), r_m=float(r0), slack_steps=run, dev_time_m=float(tb["dev_time"][-1]) if tb.get("dev_time") else None)
            ep.base_flag("base_tube_exit", ep.k * DT, why=why, dev_mm=1e3 * float(dev), r_mm=1e3 * float(r0), slack_steps=run)
            self.request_stop("base_tube_exit", why=why, dev_m=float(dev), r_m=float(r0))

    def _clear_stop(self, ep):
        """base_clearance_low (second, independent stop; monitors.BaseMonitors.check_clearance): the believed-scene hull clearance < C_STOP_M (ASSUMED 2 mm), 20 Hz."""
        bm = getattr(ep, "bmon", None)
        if bm is not None and getattr(bm, "probe", None) is not None and self.moving():
            bm.check_clearance(ep.k * DT, ep.base_flag)
            if "base_clearance_low" in bm.flagged and self.trk is not None:
                self.request_stop("base_clearance_low", clearance_m=float(bm.clear_min_m))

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
        """everything the route clock needs (the followers are copied by their __copy__: the solver state is per copy, the SwerveBase shared)."""
        sb = self.sb
        return dict(queue=list(self.queue), gap_left=self.gap_left, gap=self.gap, seg_err=list(self.seg_err), seg_idx=self.seg_idx, seg_kind=self.seg_kind,
                    pend=self._pend, box=self.box, pre=(self.pre_left, self._pre_ok), active=self.active, slip=self.slip_peak,
                    nom=(list(self.nom_t0), list(self.nom_t1), self._nom_end, self.T_nom, self.T_max), timeouts=list(self.timeouts), aborted_index=self.aborted_index,
                    acc_peak={k: list(v) for k, v in self.acc_peak.items()}, vh=[v.copy() for v in self._vh],
                    pf=None if self.pf is None else copy.copy(self.pf), last=None if self.last is None else copy.copy(self.last),
                    trk=_trk_copy(getattr(self, "trk", None)),
                    sb=dict(th_cmd=sb.th_cmd.copy(), have_cmd=sb._have_cmd, sgn=sb._sgn.copy(), n_rev=sb.n_reversal, wi=sb._wi.copy(), yaw_off=sb.yaw_off,
                            v=sb._v.copy(), yaw_nom=sb.yaw_nom, xy_nom=None if sb.xy_nom is None else sb.xy_nom.copy(), lim=sb.lim))

    def set_state(self, s):
        self.queue, self.gap_left, self.gap, self.seg_err = list(s["queue"]), s["gap_left"], s["gap"], list(s["seg_err"])
        self.pre_left, self._pre_ok = s.get("pre", (None, False))
        self.box = s.get("box")
        self.seg_idx, self.seg_kind, self._pend, self.active, self.slip_peak = s["seg_idx"], s["seg_kind"], s["pend"], s["active"], s["slip"]
        self.acc_peak, self._vh = {k: list(v) for k, v in s.get("acc_peak", {}).items()}, [v.copy() for v in s.get("vh", [])]
        if "nom" in s:
            (self.nom_t0, self.nom_t1, self._nom_end, self.T_nom, self.T_max), self.timeouts, self.aborted_index = (list(s["nom"][0]), list(s["nom"][1]), *s["nom"][2:]), list(s["timeouts"]), s["aborted_index"]
        self.pf = None if s["pf"] is None else copy.copy(s["pf"])
        self.trk = _trk_copy(s.get("trk"))
        self.last = None if s["last"] is None else copy.copy(s["last"])
        b, sb = s["sb"], self.sb
        sb.th_cmd, sb._have_cmd, sb._sgn, sb.n_reversal, sb._wi = b["th_cmd"].copy(), b["have_cmd"], b["sgn"].copy(), b["n_rev"], b["wi"].copy()
        sb.yaw_off, sb._v, sb.yaw_nom, sb.lim = b["yaw_off"], b["v"].copy(), b["yaw_nom"], b["lim"]
        sb.xy_nom = None if b.get("xy_nom") is None else np.array(b["xy_nom"], float)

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
        """run the route of `ref` inside its command box while the episode keeps the arms (steps the episode).  Raises ValueError on a missing box, a
        speed level (removed) or a bad segment."""
        ep, sb = self.ep, self.sb
        if "level" in ref:
            raise ValueError(f"speed levels are removed (USER 2026-12-03); ref has level={ref['level']!r}: pass ref['box']")
        if "box" not in ref:
            raise ValueError("ref['box'] (the admitted command box) is required")
        box = BX.from_dict(ref["box"])
        route = route_to_segments(ref["route"])
        p0 = sb.pose()
        nom = nominal_end(p0, ref["route"])
        T_max = self.start_route(route, box)
        self._trace, self._tr_prev, self._tr_n = [], None, 0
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
        return dict(pre_steer_s=list(self.pre_times), shift_aborted=bool(self.shift_aborted), box=BX.as_dict(box), T_s=float(self.T_run_s), T_nom_s=float(self.T_nom), T_max_s=float(self.T_max), settle_s=float(self.settle_s), timeouts=list(self.timeouts), start=p0.tolist(), end=pb.tolist(), nominal_end=nom.tolist(), err_mm=e_m, err_m=e_m, err_deg=e_deg,        # NOTE: `err_mm` holds METRES (legacy name, kept so recorded numbers do not change); `err_m` is the same value, correctly named
                    
                    seg_pos_err_mm=[1e3 * e[0] for e in self.seg_err], seg_yaw_err_deg=[float(np.degrees(e[1])) for e in self.seg_err],
                    slip_peak_mps=self.slip_peak, trace=self._trace_record(),
                    seg_acc_peak=[dict(seg=k, kind=route[k][0], a_peak_mps2=v[0], t_s=v[1], a_cmd_mps2=float(box.a if route[k][0] in ("line", "shift") else box.alpha))
                                  for k, v in sorted(self.acc_peak.items()) if 0 <= k < len(route)])      # BA4 recording: achieved |a_xy| (0.05 s window) vs the box's command (line: m/s^2, turn: a_cmd is rad/s^2)
