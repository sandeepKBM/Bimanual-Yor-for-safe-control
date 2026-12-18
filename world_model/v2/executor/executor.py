"""executor/executor.py -- LegacyCarryExecutor: runs a BimanualPlan on a backends/carry/carry.CarryEpisode.
SIMULATION ONLY.  Extracted 2026-11-03 from CarryEpisode.run_phases and carry.run_segments (step 1 of the stack plan); the loops below are the
ONLY copy of that logic; CarryEpisode.run_phases / carry.run_segments delegate here.  Stepping, controller, monitors, snapshot/restore stay
on the episode (CarryEpisode._step / _check / snapshot / restore / _add_path).

11-17 (USER rulings, executor phase):
  * ("program", spec)   a Rule 1 recovery program as plain JSON (backends/rule1_contents.Ctx.program_spec): fixed (the stored backup) or read_then_retrace (stop, hold + read the claw
                        load, pick the verified bin, retrace / advance at the bin's acceleration, the stored backup's tail).
  * ("transfer", rec)   a Rule 4 transfer (stop, hold, retrace, set-down tail) from an accepted rule4 admission record.
  * Rule 3 at run time  cover(theta_new, admission, t_branch): continue / switch (re-arm) / fallback (run now); a contradiction with no certified recovery goes to Rule 4 (injected
                        handles["rule4"], offline mock proposer) and then to the UNCERTIFIED cascade (retrace at A_MIN, the stored backup at A_BACKUP, hold) -- every such run is
                        certified False and counted (rec["rule3"]["n_uncertified"]).
  * certificates        run_segments(certs={step index: Rule 1 record}) binds each step's program to the plan (plan_key) and arms it as the family / interrupt recovery.
  * path stop           a stop during a planned-path piece follows the planned path (arc speed falls linearly to 0 over T), not the Hermite curve in joint space.
Layering: this module imports no adapters and no new nero.contents module; physics reads go through episode methods (read_claw_load, landed_safe), Rule 4 through handles["rule4"].
"""
from __future__ import annotations

import copy
import math
import os
import time
from types import SimpleNamespace

import numpy as np

from world_model.v2.backends.carry import carry as CR
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.checks import theta as TH
from world_model.v2.controllers.path_clock import clock_step
from world_model.v2.core import base_box as BX
from world_model.v2.core.types import SIDES, BimanualPlan


# ---- 11-20 series B4: the grasp as an executed step
PRE_GRASP_MODES = ("approach", "grasp")   # plan segments of the pre-grasp base move and the grasp (planners/hpp_plan.segments)
GRASP_TOL_MM = 1.0        # ASSUMED (user-accepted 11-20; replaces GRASP_Q_TOL_RAD): the grasp counts as reached when each claw TCP is within this distance of its hold pose ...
GRASP_TOL_DEG = 1.0       # ASSUMED (user-accepted 11-20): ... and this angle
CLAW_CLOSE_T_S = 1.0      # ASSUMED (user-accepted 11-20) [s]: claw close time (default of a ("claw", frac, None) phase; the planner writes the same value, approach.CLOSE_T_S)
GRASP_SETTLE_MAX_S = 15.0  # ASSUMED [s] (11-21 sweep: held-out 100-199, n = 55 executed grasps, first entry into 1 mm / 1 deg p50 9.9 p95 12.3 max 12.9 s; 10 s reached 25/55, 15 s 48/55; scratchpad arm_track_run2) (was 2.0; 11-20 world 2: the joint servo creeps in at about 0.7 mm/s after the 0.7 s final leg, friction stall + slow integral action, so 2 s ended at 5 mm): longest wait at the end of the approach for the servo to enter the tolerance (polled every GRASP_POLL_S); a miss refuses, never welds
GRASP_POLL_S = 0.05       # ASSUMED [s]: polling period of that wait


def _tup(ph):
    """one JSON phase (lists) -> the tuple form run_phases dispatches on (nested lists -> tuples)."""
    return tuple(tuple(x) if isinstance(x, list) else x for x in ph)


def _tups(phs):
    return [_tup(p) for p in phs]


# ------------------------------------------------------------------------------------------------------------------------------ path stop (11-17, R8)
def _path_stop(ep, t, dur):
    """a stop while a planned-path piece (track / retrace / advance) is being tracked follows the PLANNED PATH: the object's arc speed falls linearly from v0 to 0 over dur
    (s = s0 + v0 tau - v0 tau^2 / 2 dur), the joint reference is the piece's own q at that arc (linear interpolation).  It ends at s0 + 0.5 v0 dur, which is inside Rule 1's checked span.
    v0 = Rule 1's formula (norm of np.gradient(pc.p, DT) at round(t / DT)).  -> True if handled (no active piece, a joint-only piece, or rest: False)."""
    ap = getattr(ep, "_active_piece", None)
    if ap is None:
        return False
    pc, t0 = ap
    n = pc.n
    kk = int(round((t - t0) / CR.DT))
    if kk <= 0 or kk >= n:
        return False
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pc.p, axis=0), axis=1))]
    if arc[-1] < 1e-9:
        return False                                              # joint-only piece (the object does not move): the Hermite stop
    v0 = float(np.linalg.norm(np.gradient(pc.p, CR.DT, axis=0), axis=1)[kk])
    if v0 <= 1e-9:
        return False
    s0 = float(arc[kk])
    tau = np.linspace(0.0, dur, 31)
    s = np.minimum(s0 + v0 * tau - v0 * tau * tau / (2.0 * dur), arc[-1])
    idx = np.interp(s, arc + np.arange(n + 1) * 1e-12, np.arange(n + 1, dtype=float))
    i0 = np.minimum(np.floor(idx).astype(int), n - 1)
    f = (idx - i0)[:, None]
    for sd in SIDES:
        q = (1.0 - f) * pc.q[sd][i0] + f * pc.q[sd][i0 + 1]
        ep._trim(sd, t)
        ep.paths[sd].append((t, t + dur, [q[i] for i in range(len(tau))]))
    ep._active_piece = None
    return True


# ------------------------------------------------------------------------------------------------------------------------------ phases
DT = CR.DT                                            # control period (run_phases keeps its local alias)
BRANCH_S = 0.25                                       # the snapshot / branch grid [s] of the path (= checks/rule1.BRANCH_DT, ASSUMED there)
_clock_step = clock_step                            # moved to controllers/path_clock.py (one implementation; tests and the planner call that)


def _run_wb(ep, refs, dur, branch, r_goal_fn, t0, tau=0.0, r=1.0, until_rest=False, clear=True):
    """the wb_track step loop, one copy (hpp_recovery_plan_2026-11-30 build step 1).  The joint paths over [t0, t0 + dur] and the base tracker are already
    registered; this steps the episode while the path clock runs.  Path clock (USER 2026-11-29 "yes to ... 8"): tau runs at rate r <= 1 that follows
    r_goal_fn() (the base's alignment gate), so arms and base slow together while a wheel module swings; the path shape is unchanged.  Without y_d / lim_a in
    refs, r stays 1 (plain time).  Start from (tau, r); until_rest=True also ends the loop when r reaches 0 (a path stop: call it with r_goal_fn = lambda: 0.0).
    branch(ep, t) fires when tau (before the step) reaches a multiple of 0.25 s of the path (> 0) and gets that grid time, so with r < 1 the snapshot times
    equal the Rule 1 branch-table times (checks/rule1.branch_times); with r = 1 this is i * DT, as before.  The active refs ride in ep._clock["refs"] (a snapshot copies the
    clock, so a restored snapshot can continue it: _wb_stop).  clear=False leaves the clock on (the caller trims the paths at the clock's command first).  -> (tau, r, steps, capped)."""
    n_ = int(round(dur / DT))
    clocked = "lim_a" in refs
    cap = int(np.ceil(n_ / max(float(ep.driver.sb.lim.gate_min), 1e-3))) + n_       # r follows the gate, which never falls below gate_min
    i, m_next = 0, int(math.floor(tau / BRANCH_S + 1e-9)) + 1
    ep.wb_clock(t0, dur, tau, r)
    ep._clock["refs"] = refs
    while tau < dur - 1e-12 and i < cap:
        stopping = ep.driver.stop_requested() is not None            # a base stop monitor fired (drive.BaseDriver.request_stop): track_gate() is 0 from then on, the clock rests, the loop ends
        if (until_rest or stopping) and clocked and r <= 0.0:
            break
        if stopping and not clocked:
            break                                                    # no path clock (no lim_a in the refs): nothing to brake on, the piece ends here and the driver aborts
        tau_b = tau
        if clocked:
            tau, r = clock_step(refs, tau, r, r_goal_fn(), dur)
        else:
            tau = min(tau + DT, dur)
        if not ep.wb_clock(t0, dur, tau, r, update=True):       # a stop / backup trimmed the plan: the clock is gone
            break
        ep._clock["refs"] = refs
        if branch is not None and tau_b > 1e-12 and tau_b >= m_next * BRANCH_S - 1e-9:
            branch(ep, m_next * BRANCH_S)
            m_next += 1
        ep._step()
        i += 1
    if clear:
        ep.wb_clock(None, None, None, None)
    return tau, r, i, bool(i >= cap)


def _wb_piece(ep, refs, dur, branch=None):
    """register one whole-body reference (both arms' joint paths + the base tracker) at now and run it on the path clock (the gate).  -> the base_track_stop record
    (+ clock_T_s, wall_T_s, clock_capped).  wb_track and the recovery pieces both run through here."""
    t = ep.k * DT
    for s in SIDES:
        ep._add_joint_path(s, t, t + dur, refs[s])
    ep.driver.clock_step = clock_step                        # the tube factor of the clock previews the clock's own stop with this one implementation (drive.BaseDriver._stop_run_ahead)
    ep.base_track_start(refs, BX.from_dict(refs["box"]))     # the admitted command box rides in the refs (planners/hpp_plan.segments)
    tau, r, i, capped = _run_wb(ep, refs, dur, branch, lambda: ep.driver.track_gate(), t, clear=False)
    sreq = ep.driver.stop_requested()
    if sreq is not None and tau < dur - 1e-9:                    # the drive ENDS ALONG ITS PATH on a stop monitor (base_tube_exit / base_clearance_low, review 12-15 #3): same end as _wb_stop
        k_rest = ep.k
        _settle_base(ep, refs, tau, dur)                         # the clock has rested; the base (follower lag, its own accel limit) comes to rest on the reference before the tracker ends
        sreq = dict(sreq, settle_s=(ep.k - k_rest) * DT)
        return _finish_stop(ep, refs, tau, r, i, capped, t, dur, ep.k - i, sreq)
    ep.wb_clock(None, None, None, None)
    rec = ep.base_track_stop()
    rec.update(clock_T_s=dur, wall_T_s=i * DT, clock_capped=bool(capped))
    return rec


def _wb_stop(ep):
    """a stop on the path clock (hpp_recovery_plan_2026-11-30 build step 4): continue the ACTIVE clock with r_goal = 0 until r = 0 or tau = T, so the reference stays on the planned
    curve (rdot * y_d + r^2 * y_dd within the plan's lim_a, controllers/path_clock), then freeze the arm commands there and end the base tracker (the base error series is its record).
    Sets ep._wb_rest = dict(part, tau_end, s_end, r_end, t, base) and logs stop_log mode "wb_path".  Raises RuntimeError when no wb clock is active."""
    c = getattr(ep, "_clock", None)
    if c is None or "refs" not in c:
        raise RuntimeError("wb_stop: no active wb_track clock")
    refs, t0, dur = c["refs"], c["t0"], c["T"]
    if "lim_a" not in refs:
        raise RuntimeError("wb_stop: the reference has no lim_a (no path clock to stop on)")
    k0 = ep.k
    tau, r, i, capped = _run_wb(ep, refs, dur, None, lambda: 0.0, t0, tau=c["tau"], r=c["r"], until_rest=True, clear=False)
    return _finish_stop(ep, refs, tau, r, i, capped, t0, dur, k0)


def _settle_base(ep, refs, tau, dur):
    """after a base stop monitor: keep the clock at rest (r_goal = 0, tau frozen) and step until the measured base speed and yaw rate are below carry.BASE_STOP_TOL_MPS / _RADPS (ASSUMED there) or BASE_STOP_MAX_S
    (ASSUMED there) ran out.  The tracker is still on: the base follows the resting reference."""
    dof = ep.m.jnt_dofadr[ep.m.joint("floating_base").id]
    t0 = ep._clock["t0"]
    for _ in range(int(round(float(CR.CarryEpisode.BASE_STOP_MAX_S) / DT))):
        v, w = float(np.hypot(*ep.d.qvel[dof:dof + 2])), abs(float(ep.d.qvel[dof + 5]))
        if v < CR.CarryEpisode.BASE_STOP_TOL_MPS and w < CR.CarryEpisode.BASE_STOP_TOL_RADPS:
            break
        if not ep.wb_clock(t0, dur, tau, 0.0, update=True):
            break
        ep._clock["refs"] = refs
        ep._step()


def _finish_stop(ep, refs, tau, r, i, capped, t0, dur, k0, sreq=None):
    """the end of a path-clock stop (the clock rests at tau): freeze the arm commands at the clock's command, end the base tracker, record ep._wb_rest (+ stop_log mode "wb_path").  sreq = the driver's stop
    request (base_tube_exit / base_clearance_low): recorded in ep._wb_rest["u_stop"] and in the returned base record; the caller ends the drive (run_phases returns)."""
    t = ep.k * DT
    for s in SIDES:
        ep._trim(s, t)                                           # the command at the clock's tau (the clock is still on here); _trim clears the clock
    ep.wb_clock(None, None, None, None)
    base = ep.base_track_stop()
    s_t = refs.get("s_t")
    s_end = None if s_t is None else float(np.interp(tau / DT, np.arange(len(s_t)), s_t))
    ep._wb_rest = dict(part=refs.get("part"), tau_end=float(tau), s_end=s_end, r_end=float(r), t=t, T=float(dur), finish=bool(tau >= dur - 1e-9), capped=bool(capped),
                       stop_s=(ep.k - k0) * DT, base=base, u_stop=sreq)
    if getattr(ep, "stop_log", None) is None:
        ep.stop_log = []
    ep.stop_log.append(dict(t=k0 * DT, mode="wb_path", tau_end=float(tau), s_end=s_end, dur=(ep.k - k0) * DT, u_stop=None if sreq is None else sreq.get("kind")))
    if sreq is not None:
        base.update(clock_T_s=dur, wall_T_s=i * DT, clock_capped=bool(capped), u_stop=sreq, tau_end=float(tau), s_end=s_end)
        return base
    return ep._wb_rest


def _wb_recover(ep, goal_spec, branch=None):
    """("wb_recover", goal): stop on the path clock (_wb_stop; skipped when the stop already ended: ep._wb_rest set and no clock), ask the HPP plan for the recovery
    path to `goal` (ep.hpp.plan_recovery(BranchState, RecoveryGoal), planners/hpp_recovery) and follow it piece by piece (each a rest-to-rest whole-body reference).
    PlanRefused from the planner propagates (a target off the path is not covered).  Logged in ep.program_log: dict(program="wb_recover", goal, stop, path, k0)."""
    hp = getattr(ep, "hpp", None)
    if hp is None:
        raise RuntimeError("wb_recover: the episode has no HPP plan (run_segments sets ep.hpp from meta['hpp'])")
    from world_model.v2.planners import hpp_recovery as HR                     # the planner's own types (executor and planners are the same layer)
    goal = HR.RecoveryGoal.from_json(goal_spec)
    k0 = ep.k
    rest = _wb_stop(ep) if getattr(ep, "_clock", None) is not None else getattr(ep, "_wb_rest", None)
    if rest is None or rest.get("s_end") is None:
        raise RuntimeError("wb_recover: no stop point (no active clock and no ep._wb_rest)")
    path = hp.plan_recovery(HR.BranchState(rest["part"], rest["s_end"]), goal)
    lg = dict(program="wb_recover", goal=goal.to_json(), stop={k: rest[k] for k in ("part", "tau_end", "s_end", "r_end", "stop_s", "finish")},
              path=path.summary(), base_err_stop=rest["base"].get("pos_err_m"), pieces=[], k0=k0)
    _log(ep).append(lg)
    for pc in path.pieces:
        rec = _wb_piece(ep, pc.refs, pc.T, branch)
        lg["pieces"].append(dict(part=pc.part, s0=pc.s0, s1=pc.s1, T=pc.T, base_err=rec.get("pos_err_m"), clock_capped=rec.get("clock_capped")))
    ep._wb_rest = None
    return path


def run_phases(ep, phases, branch=None):
    """phases: ("move", delta, T) both claws | ("to", key, T) both claws back to stored pose `key` | ("hold", T) | ("stop", T)
    | ("weld", on) | ("retreat", r, T) | ("track", seg) | ("retrace", segs[, a]) | ("advance", segs[, a]) | ("jretreat", where) | ("base_move", ref) | ("base_stop", max_s)
    | ("program", spec) | ("transfer", rec) | ("jpath", {side: (n+1, 7) joint waypoints at the control period}, T) | ("claw", frac, T)
    | ("wb_stop",) (stop on the path clock) | ("wb_recover", goal) (that stop, then the HPP plan's recovery path to the goal, JSON goal of planners/hpp_recovery.RecoveryGoal) | ("wb_track", refs, T) (H5: refs = planners/hpp_plan.wb_refs + "box": base (n+1, 3) SE2 + base_d, left / right (n+1, 7), at the control period; box = the base command box dict).  branch(ep, t_rel) -> called every 0.25 s inside a move (snapshot hooks)."""
    DT = CR.DT
    for ph in phases:
        t = ep.k * DT
        if ph[0] in ("move", "to", "retreat", "jretreat", "base_move", "base_stop", "jpath"):
            ep._active_piece = None                                # a stop during these is the Hermite stop
        if ph[0] == "weld":
            for s in SIDES:
                ep.weld(s, ph[1])
            ep.ctl.on = bool(ph[1])                        # payload model off once the object is let go
            continue
        if ph[0] == "wb_stop":                                  # build step 4: stop on the path clock, the reference stays on the planned curve (_wb_stop)
            _wb_stop(ep)
            continue
        if ph[0] == "wb_recover":                               # stop on the path clock, then follow the HPP plan's recovery path to the goal (_wb_recover)
            _wb_recover(ep, ph[1], branch)
            continue
        if ph[0] == "program":
            _run_program(ep, ph[1], branch)
            continue
        if ph[0] == "transfer":
            _run_transfer(ep, ph[1], branch)
            continue
        if ph[0] == "claw":                                     # 11-20 B4: the claw command ramps to opening fraction ph[1] over ph[2] s (None = CLAW_CLOSE_T_S); the arms keep their references
            ep.set_claws(float(ph[1]), CLAW_CLOSE_T_S if (len(ph) < 3 or ph[2] is None) else float(ph[2]))
            continue
        if ph[0] == "jpath":                                    # 11-20 B4: a planned joint path of both arms (approach.JPiece q, rest to rest), no IK
            dur = float(ph[2])
            for s in SIDES:
                ep._add_joint_path(s, t, t + dur, [np.asarray(q, float) for q in ph[1][s]])
        elif ph[0] == "move":
            dur = ph[2]
            for s in SIDES:
                ep._add_path(s, t, t + dur, np.asarray(ph[1], float))
        elif ph[0] == "to":
            tgt = ep.stored[ph[1]]
            dist = max(float(np.linalg.norm(tgt[s] - ep.tcp(s))) for s in SIDES)
            dur = CR.move_time(dist, CR.A_BACKUP) if ph[2] is None else ph[2]
            for s in SIDES:
                ep._trim(s, t)
                ep._add_path(s, t, t + dur, to=tgt[s])
        elif ph[0] == "base_move":                              # table-behind (11-09): a swerve base route; the episode method owns it (stack core imports no nero)
            ep.base_move(ph[1], branch)
            continue
        elif ph[0] == "base_stop":                              # 11-13 F2: abort the base route, step until the base is at rest (ph[1] = max seconds); the episode method owns it
            ep.base_stop(ph[1])
            continue
        elif ph[0] == "retreat":
            dur = ph[2]
            for s in SIDES:
                d_ = np.array([0, ph[1] if s == "left" else -ph[1], 0])
                if getattr(ep, "base", "") == "swerve":         # retreat is outward in the ROBOT frame (a turned base: not world y); fixed base unchanged
                    d_ = ep.body_delta(d_)
                ep._add_path(s, t, t + dur, d_)
        elif ph[0] == "wb_track":                               # H5 (HPP planner): both arms' planned joint refs and the base's SE2 ref at once (planners/hpp_plan.wb_refs)
            refs, dur = ph[1], float(ph[2])
            if int(round(dur / DT)) >= 1:
                rec_ = _wb_piece(ep, refs, dur, branch)
                if isinstance(rec_, dict) and rec_.get("u_stop") is not None:
                    return                                       # a base stop monitor ended the drive along its path (the U flag is raised): the rest of the phases is dropped
            continue
        elif ph[0] == "track":                                  # the planned joint trajectory of segment ph[1] (no continuation IK)
            pc = ep.cc.segment(ph[1])
            dur = pc.n * DT
            for s in SIDES:
                ep._add_joint_path(s, t, t + dur, pc.q[s], margin=ep.cc.seg_margin_min(ph[1]), err=ep.cc.seg_fk_max(ph[1]))
            ep._active_piece = (pc, t)
        elif ph[0] in ("retrace", "advance"):                   # backup: the planned joint path reversed (retrace) / forward (advance), rest to rest per segment
            a_ = float(ph[2]) if len(ph) > 2 and ph[2] is not None else CR.A_BACKUP      # 11-17: optional 3rd element = the piece acceleration (default A_BACKUP: identical to before)
            q_now = {s: ep._cmd(s, t) for s in SIDES}
            pieces = (ep.cc.retrace if ph[0] == "retrace" else ep.cc.advance)(q_now, ph[1], a_)
            for pc in pieces:
                t = ep.k * DT
                dur = pc.n * DT
                for s in SIDES:
                    ep._trim(s, t)
                    ep._add_joint_path(s, t, t + dur, pc.q[s])
                ep._active_piece = (pc, t)
                for i in range(pc.n):
                    ep._step()
            continue
        elif ph[0] == "jretreat":                               # release retreat: planned claw translation (weld already off)
            rt_ = ep.cc.retreat(ph[1])
            dur = rt_["T"]
            for s in SIDES:
                ep._add_joint_path(s, t, t + dur, rt_["q"][s])
        elif ph[0] == "stop":
            dur = ph[1]
            if getattr(ep, "_clock", None) is not None and "refs" in ep._clock:     # a wb_track clock is active: the path stop is the clock stop (not the Hermite stop)
                _wb_stop(ep)
                continue
            # 11-16: a stop in the LAST T seconds of a move lets the move finish.  ASSUMPTION (rest-to-rest): every reference entry in ep.paths ends at rest (TOPP-RA pieces,
            # smoothstep moves, retreats, Hermite stops), so the reference itself decelerates to rest at its end knot (_cmd holds the last waypoint after t1).  The fixed-T Hermite
            # stop below ran PAST the end of every move by up to a * T^2 / 8 when started within T of the end.  Rule 1 / Rule 4 model the identical rule.
            rem = {}
            for s in SIDES:
                ent = None
                for e in ep.paths[s]:                     # the entry _cmd uses at t: the LAST (t0, t1, wp) with t0 <= t (later entries override earlier ones)
                    if e[0] <= t:
                        ent = e
                    else:
                        break
                rem[s] = None if ent is None else float(ent[1] - t)
            finish = all(r is not None and 1e-9 < r <= dur + 1e-9 for r in rem.values())
            if getattr(ep, "stop_log", None) is None:
                ep.stop_log = []
            mode = "finish" if finish else "hermite"
            if not finish and _path_stop(ep, t, dur):
                mode = "path"
            ep.stop_log.append(dict(t=t, mode=mode, t_rem=rem, dur=dur))
            if mode == "hermite":
                for s in SIDES:                           # decelerate the COMMANDED reference (11-02: starting from the measured
                    q = ep._cmd(s, t)                     # q baked the wrist sag into the reference; repeated -> 10 deg box tilt)
                    v = (ep._cmd(s, t + 1e-3) - q) / 1e-3 * dur
                    ep._trim(s, t)
                    q1 = q + 0.5 * v
                    wp = [(2 * a ** 3 - 3 * a ** 2 + 1) * q + (a ** 3 - 2 * a ** 2 + a) * v + (-2 * a ** 3 + 3 * a ** 2) * q1
                          for a in np.linspace(0, 1, 31)]
                    ep.paths[s].append((t, t + dur, wp))
        else:
            dur = ph[1]
        n = int(round(dur / DT))
        br = getattr(ep, "_bread", None)
        if ph[0] == "hold" and br is not None and n >= 1:      # 11-17 boundary read: the claw load over the last steps of the segment-end hold (armed for the nominal run only)
            br["reads"].append(ep.read_claw_load(dur, br["n_read"]))
            continue
        for i in range(n):
            if branch is not None and ph[0] in ("move", "track") and i > 0 and i % int(0.25 / DT) == 0:
                branch(ep, i * DT)
            ep._step()


# ------------------------------------------------------------------------------------------------------------------------------ runtime context + Rule 3
def _rt(ep):
    return getattr(ep, "_rt", None) or {}


def _log(ep):
    if getattr(ep, "program_log", None) is None:
        ep.program_log = []
    return ep.program_log


# D2 labels (11-27, additive record fields; no logic): where a recovery starts and how densely the branch family covers a move.
RECOVERY_START = "commanded q (not measured)"       # retrace / advance / hermite stop start from ep._cmd (the reference), not from the measured joint state
BRANCH_COVERAGE = dict(kind="sampled", period_s=0.25,        # snapshot hooks every int(0.25 / DT) control steps inside "move" / "track" phases (see run_phases)
                       excluded=["instants between snapshots (a branch from t not on the 0.25 s grid is not run)", "phase 0 of a move (i = 0)", "phases other than move / track"])


def _event(rt, **kw):
    ev = dict(where=rt.get("where"), t_branch=rt.get("t_branch"), seg=rt.get("seg"), start_state=RECOVERY_START, **kw)
    if rt.get("events") is not None:
        rt["events"].append(ev)
    return ev


def _rest_index(ep, rt):
    """geometry sample index nearest the arms' commanded pose: where a stop + read hold ended (rest).  None if there is no plan to ask."""
    sg = rt.get("sg")
    if sg is not None and "hpp" in sg.meta:                               # HPP: the stop's (part, tau_end) from the path-clock stop; no nearest search
        w = getattr(ep, "_wb_rest", None)
        return None if w is None else (w["part"], w["tau_end"])
    cc = None if sg is None else sg.meta.get("cc")
    if cc is None:
        return None
    t = ep.k * CR.DT
    u, _d = cc._nearest(rt["seg"], {s: ep._cmd(s, t) for s in SIDES})
    return int(cc.geo.bounds[rt["seg"]][0] + int(round(u)))


def _spec_of(phases):
    """[("program", spec)] -> spec; anything else (a plain phase list) -> None."""
    if phases and len(phases) == 1 and phases[0][0] == "program":
        return phases[0][1]
    return None


def _suffix_at_rest(phases):
    """a recovery started from REST (after the stop + read hold): drop its leading stop.  [("program", fixed spec)] -> the same spec without it; a plain phase list likewise;
    a reading program cannot be run from rest (it starts with a stop and a read) -> None."""
    sp = _spec_of(phases)
    if sp is not None:
        if sp.get("kind") != "fixed":
            return None
        ph = list(sp.get("phases") or [])
        if ph and ph[0][0] == "stop":
            ph = ph[1:]
        return [("program", dict(sp, phases=ph))]
    ph = list(phases or [])
    if ph and ph[0][0] == "stop":
        ph = ph[1:]
    return ph


def _cascade_phases(step, fb_spec, at_rest):
    """USER Q2 cascade: (1) retrace_min = the stored backup's retrace / advance at A_MIN; (2) stored = the stored backup at A_BACKUP; (3) hold in place.  None = cannot be built."""
    if step == "hold":
        return [("hold", 1.0)]
    if fb_spec is None or fb_spec.get("kind") != "fixed" or not fb_spec.get("phases"):
        return None
    ph = [list(p) for p in fb_spec["phases"]]
    if at_rest and ph and ph[0][0] == "stop":
        ph = ph[1:]
    if step == "stored":
        return _tups(ph)
    if step == "retrace_min":
        i = next((i for i, p in enumerate(ph) if p[0] in ("retrace", "advance")), None)
        if i is None or fb_spec.get("a_min") is None:
            return None
        ph[i] = [ph[i][0], ph[i][1], float(fb_spec["a_min"])]
        return _tups(ph)
    raise ValueError(step)


def _safe_ok(ep, sg=None):
    """the SAFE-set test of a recovery landing.  Default: ep.landed_safe() (in_R AND both welds off); a BASE segment's family checks only 'paused' (the base at rest and no U; the full
    safe-set check happens at the end of an interrupt resume, USER Q8)."""
    if not hasattr(ep, "landed_safe"):
        return ep.in_R()
    if sg is not None and "base_ref" in sg.meta:
        bl = getattr(ep, "base_stop_log", None) or []
        why = []
        if not (bl and bl[-1].get("at_rest")):
            why.append("base not at rest")
        if ep.track["viol"]:
            why.append("U:" + ep.track["viol"]["kind"])
        return not why, why
    return ep.landed_safe()


def _decide(ep, rt, theta_new, t_b, rest_at=None):
    """Rule 3 + Rule 4 decision for a belief theta_new that arrived at branch time t_b.  No stepping.  -> dict(action, recovery, why, lookup_s, kind, certified, ...):
    kind 'continue' | 'switch' (spec) | 'fallback' (spec) | 'rule4' (record, r4) | 'uncert'.  Fail closed: anything that cannot be evaluated is 'uncert' (never a pass)."""
    from world_model.v2.checks import cover as COV
    sg = rt.get("sg")
    meta = {} if sg is None else sg.meta
    adm = rt.get("admission")
    out = dict(kind="uncert", certified=False, action="fallback", recovery=None, why="", lookup_s=None)
    if adm is None or theta_new is None:
        out["why"] = "no admission or no theta_new: nothing certified"
    else:
        try:
            dec = COV.cover(theta_new, adm, float(t_b))
            out.update(action=dec.action, recovery=dec.recovery, why=dec.why, lookup_s=dec.lookup_s, certified=bool(dec.certified))
        except Exception as e:
            out["why"] = f"cover raised {e!r}: nothing certified"
        if out["action"] == "continue":
            out.update(kind="continue", certified=True)
            return out
        if out["action"] == "switch":
            ph = (meta.get("recoveries") or {}).get(out["recovery"])
            if ph is not None:
                out.update(kind="switch", phases=ph, certified=True)
                return out
            out["why"] += f"; recovery {out['recovery']!r} has no phases in this segment's meta"
        elif out["action"] == "fallback" and out["recovery"] is not None:
            ph = meta.get("fallback_phases")
            if ph is not None:
                out.update(kind="fallback", phases=ph, certified=True)
                return out
            out["why"] += "; the fallback has no phases in this segment's meta"
        out["certified"] = False
    out.update(kind="uncert", certified=False)
    # --- Rule 4 (injected; offline mock proposer): a certified transfer on theta_new, else the uncertified cascade ---
    r4 = (rt.get("handles") or {}).get("rule4")
    if r4 is not None and theta_new is not None:
        t_call = float(t_b) if np.isfinite(t_b) else rt.get("t_end")
        out["rule4"] = dict(called=t_call is not None)
        if t_call is not None:
            try:
                res = r4(rt["seg"], t_call, theta_new, rest_at=rest_at)
                rec4 = res.get("record") if isinstance(res, dict) else None
                out["rule4"].update(accepted=bool(res.get("accepted")), target=res.get("target"), wall_s=res.get("wall_s"), n_rounds=res.get("n_rounds"), why=res.get("why"))
                if res.get("accepted") and rec4 and rec4.get("transfer_phases"):
                    out.update(kind="rule4", record=rec4, certified=True)
            except Exception as e:
                out["rule4"].update(accepted=False, error=repr(e))
    else:
        out["rule4"] = dict(called=False, why="no rule4 handle" if r4 is None else "disabled / no theta_new")
    return out


def _execute(ep, rt, plan, at_rest, ev):
    """runs the recovery of a _decide plan FOR REAL from the current state; the uncertified cascade when it is not certified or cannot be run.  Fills ev; -> ev."""
    sg = rt.get("sg")
    fb_spec = _spec_of((sg.meta.get("fallback_phases") if sg is not None else None) or [])
    k0 = ep.k
    ran, ok_run = None, False
    if plan["kind"] in ("switch", "fallback"):
        ph = _suffix_at_rest(plan["phases"]) if at_rest else plan["phases"]
        if ph is None:
            ev["note"] = "the recovery cannot be run from rest (a reading program): treated as not runnable"
        else:
            try:
                run_phases(ep, ph)
                ran, ok_run = plan["recovery"] if plan["kind"] == "switch" else "fallback", True
            except Exception as e:
                ev["run_error"] = repr(e)
    elif plan["kind"] == "rule4":
        try:
            run_phases(ep, [("transfer", plan["record"])])
            ran, ok_run = f"rule4:{plan['record'].get('target')}", True
        except Exception as e:
            ev["run_error"] = repr(e)
            plan["certified"] = False
    if not ok_run:
        plan["certified"] = False
        order = ["retrace_min", "stored", "hold"]
        ev["cascade_tried"] = []
        for step in order:
            try:
                ph = _cascade_phases(step, fb_spec, at_rest)
                if ph is None:
                    ev["cascade_tried"].append(dict(step=step, built=False))
                    continue
                run_phases(ep, ph)
                ran = f"uncertified:{step}"
                ev["cascade_tried"].append(dict(step=step, built=True, ran=True))
                break
            except Exception as e:
                ev["cascade_tried"].append(dict(step=step, error=repr(e)))
    ev.update(ran=ran, certified=bool(plan["certified"]), recovery_s=round((ep.k - k0) * CR.DT, 3))
    ev["landed_safe"], ev["safe_why"] = (lambda r: (bool(r[0]), list(r[1])))(_safe_ok(ep, sg))
    return ev


def _decision_json(plan):
    return dict(action=plan.get("action"), recovery=plan.get("recovery"), why=plan.get("why"), lookup_s=plan.get("lookup_s"), plan_kind=plan.get("kind"),
                rule4=plan.get("rule4"))


def _run_marked(ep, phases, log, branch=None):
    """run_phases one phase at a time; the step range [k0, k1) of the retrace / advance phase goes to log['k_motion'] (the window in which the object's acceleration is the bin's a)."""
    for ph in phases:
        k0 = ep.k
        run_phases(ep, [ph], branch)
        if ph[0] in ("retrace", "advance") and "k_motion" not in log:
            log["k_motion"] = (k0, ep.k)


def _run_transfer(ep, rec, branch=None):
    """("transfer", rec): a Rule 4 transfer from an accepted rule4 admission record (backends/rule4_contents.make_check: transfer_phases, plan_key, state).  Fail closed: a plan key, segment,
    branch time or rest-state mismatch raises ValueError (the caller falls to the uncertified cascade); nothing is run."""
    rt = _rt(ep)
    sg = rt.get("sg")
    cc = (None if sg is None else sg.meta.get("cc")) or getattr(ep, "cc", None)
    st = rec.get("state") or {}
    bad = []
    if not rec.get("transfer_phases"):
        bad.append("no transfer_phases")
    want = (None if sg is None else sg.meta.get("plan_key")) or _plan_key_of(cc)
    if want is None or rec.get("plan_key") != want:
        bad.append("plan_key does not match the episode's plan")
    if st.get("seg") != rt.get("seg"):
        bad.append(f"state seg {st.get('seg')!r} != running segment {rt.get('seg')!r}")
    tb = rt.get("t_branch")
    t_want = rt.get("t_end") if (tb is None or not np.isfinite(tb)) else tb
    if t_want is None or abs(float(st.get("t", -1.0)) - float(t_want)) > 1e-6:
        bad.append(f"state t {st.get('t')} != branch time {t_want}")
    if st.get("rest_at") != rt.get("rest_at"):
        bad.append(f"state rest_at {st.get('rest_at')} != {rt.get('rest_at')}")
    if bad:
        raise ValueError("transfer refused: " + "; ".join(bad))
    lg = dict(program="transfer", target=rec.get("target"), stop_T=float(rec["transfer"]["stop_T"]) if rec.get("transfer") else None,
              a=(rec.get("transfer") or {}).get("a"), phases=[p[0] for p in rec["transfer_phases"]], k0=ep.k)
    _log(ep).append(lg)
    _run_marked(ep, _tups(rec["transfer_phases"]), lg, branch)


def _run_program(ep, spec, branch=None):
    """("program", spec).  fixed: its phases.  read: stop (path stop) -> hold + read the claw load -> the first VERIFIED bin containing y (a tie at an edge: the lowest index) -> that bin's
    retrace / advance at its acceleration a_j -> the stored backup's tail.  An invalid read, a y outside every verified bin or a reader exception is a mid-step CONTRADICTION: cover
    (Rule 3) on Theta_0 ∩ slab(y), then Rule 4, then the uncertified cascade."""
    log = dict(program=spec["name"], kind=spec["kind"], k0=ep.k, stop_T=spec.get("stop_T"))
    _log(ep).append(log)
    if spec["kind"] == "fixed":
        log["phases"] = [p[0] for p in spec["phases"]]
        run_phases(ep, _tups(spec["phases"]), branch)
        return
    run_phases(ep, [("stop", float(spec["stop_T"]))], branch)
    rd_spec = spec["read"]
    try:
        rd = ep.read_claw_load(rd_spec["hold_s"], rd_spec["n_read"])
    except Exception as e:
        rd = dict(y=float("nan"), nb=float("nan"), n=0, v_max=float("nan"), valid=False, why=f"reader exception: {e!r}")
    log.update(y=rd["y"], nb=rd["nb"], v_max=rd["v_max"], valid=bool(rd["valid"]), read_why=rd["why"])
    j = None
    if rd["valid"]:
        for b in spec["bins"]:                      # edges: lo <= y <= hi; ties -> the lowest index (first in the list)
            if b["lo"] <= rd["y"] <= b["hi"] and b["verified"] and b["motion"] in ("retrace", "advance") and b["segs"] is not None and b["a"] is not None:
                j = b["j"]
                break
    if j is not None:
        b = spec["bins"][j]
        log.update(bin=j, lo=b["lo"], hi=b["hi"], motion=b["motion"], segs=list(b["segs"]), a=b["a"], tail=[p[0] for p in spec.get("tail_phases", [])])
        _run_marked(ep, [(b["motion"], tuple(b["segs"]), float(b["a"]))] + _tups(spec.get("tail_phases", [])), log, branch)
        return
    _contradiction(ep, spec, rd, log)


def _contradiction(ep, spec, rd, log):
    rt = _rt(ep)
    sg = rt.get("sg")
    log.update(bin=None, contradiction=True)
    theta_new, terr = None, None
    th0 = rt.get("theta_0")
    try:
        if th0 is not None:
            theta_new = TH.theta_from_reading(TH.ReadingSpec.from_json(spec["read"]["spec"]), th0, rd["y"], theta_t=(rt.get("admission").theta_cert if rt.get("admission") is not None else None)) if rd["valid"] else th0     # invalid read: no information, Theta_0
    except Exception as e:
        terr = repr(e)
    ev = _event(rt, kind="read_contradiction", y=rd["y"], valid=bool(rd["valid"]), read_why=rd["why"], theta_new_cells=(None if theta_new is None else len(theta_new.cells)),
                **({"theta_error": terr} if terr else {}))
    rest_at = _rest_index(ep, rt) if sg is not None else None
    rt["rest_at"] = rest_at
    t_b = rt.get("t_branch")
    plan = _decide(ep, dict(rt), theta_new, float("inf") if t_b is None else float(t_b), rest_at=rest_at)
    ev.update(_decision_json(plan))
    if plan["kind"] == "continue":                  # fail closed: a contradiction that cover calls 'continue' means no verified bin held it -> not a pass
        plan = dict(plan, kind="uncert", certified=False, why=plan["why"] + "; no verified bin contains the reading")
    _execute(ep, rt, plan, True, ev)
    log.update(cover_action=ev.get("action"), ran=ev.get("ran"), certified=ev.get("certified"))
    rt["rest_at"] = None


# ------------------------------------------------------------------------------------------------------------------------------ certificates
def _plan_key_of(cc):
    return None if cc is None else dict(geo_key=cc.inp.key(), a_plan=round(float(cc.a_plan), 6))


def _check_certs(plan, certs, lo=0, hi=None):
    """-> [problems].  Every plan step with a stored recovery needs a certificate of its step index that is admitted, executable and bound (plan_key) to the plan being run.
    lo / hi (11-20 B4): only the plan segments lo <= index < hi are checked (a run of the carry part after the grasp)."""
    bad = []
    for pix, sg in enumerate(plan.segments):
        if pix < lo or (hi is not None and pix >= hi):
            continue
        if sg.mode == "release" or sg.meta.get("backup_phases") is None:
            continue
        rc = certs.get(pix)
        if rc is None:
            bad.append(f"step {pix} ({sg.mode}): no certificate")
            continue
        if not rc.get("admitted"):
            bad.append(f"step {pix} ({sg.mode}): the certificate is a refusal")
            continue
        if "base_ref" in sg.meta:
            continue                                                  # the base step runs its own base_stop program (no program_spec)
        spec = rc.get("program_spec")
        if spec is None:
            bad.append(f"step {pix} ({sg.mode}): the certificate has no program_spec")
            continue
        if not spec.get("executable", True) or not rc.get("executable", True):
            bad.append(f"step {pix} ({sg.mode}): program {spec.get('name')!r} is not executable")
            continue
        cc = sg.meta.get("cc")
        pk = rc.get("plan_key")
        want = sg.meta.get("plan_key")                                 # an HPP segment carries its plan key itself (planners/hpp_recovery)
        if want is None:
            want = _plan_key_of(cc)
        if want is None:
            if spec["kind"] != "fixed" or pk is not None:
                bad.append(f"step {pix} ({sg.mode}): a reading program / a plan_key needs a plan key (an HPP plan)")
        elif pk != want:
            bad.append(f"step {pix} ({sg.mode}): plan_key {pk} != the episode's plan {want}")
    return bad


def _attach(sg, rc):
    """a copy of the segment whose meta carries the certificate (rule1 / program_phases / recoveries / fallback_phases / admission / theta_0 / read_spec)."""
    if rc is None or not rc.get("admitted") or rc.get("program_spec") is None:
        return sg
    from world_model.v2.checks.theta import Admission
    meta = dict(sg.meta)
    meta["rule1"] = {k: rc.get(k) for k in ("step", "seg", "program", "guarantee", "executable", "plan_key", "cell")}
    meta["program_phases"] = [("program", rc["program_spec"])]
    meta["recoveries"] = {n: [("program", sp)] for n, sp in (rc.get("programs_spec") or {}).items()}
    meta["fallback_phases"] = None if rc.get("fallback_spec") is None else [("program", rc["fallback_spec"])]
    meta["admission"] = Admission.from_json(rc["admission"])
    meta["theta_0"] = None if rc.get("theta_0") is None else TH.ThetaSet.from_json(rc["theta_0"])
    meta["read_spec"] = None if rc.get("read_spec") is None else TH.ReadingSpec.from_json(rc["read_spec"])
    sg2 = copy.copy(sg)
    sg2.meta = meta
    return sg2


# ------------------------------------------------------------------------------------------------------------------------------ the segment loop
def _run_family(ep, sg, rt, branch_list, bk, fam, label_end=True):
    """the counterfactual family of one segment: restore each snapshot, run the armed recovery, test the landing (SAFE set).  An exception counts as a bad branch (never a pass)."""
    runs = []
    for tr, sn in branch_list:
        ep.restore(sn)
        ep.reset_track()
        ep.program_log = []
        rt["where"], rt["t_branch"] = "family", (float("inf") if tr is None else float(tr))
        err = None
        try:
            runner = getattr(ep, "backup_runner", None)     # diag_place_backup.py: a logging runner(ep, seg, tr, phases); default = run the phases
            if runner is None:
                ep.run_phases(bk)
            else:
                runner(ep, sg.mode, tr, bk)
        except Exception as e:                              # 11-17: a family run that raises is a BAD branch, never a pass
            err = repr(e)
        ok, why = _safe_ok(ep, sg)
        if err is not None:
            ok, why = False, list(why) + [f"error:{err}"]
        fam["n"] += 1
        if not ok:
            fam["n_bad"] += 1
            if fam["first_bad"] is None:
                fam["first_bad"] = dict(t=tr, viol=ep.track["viol"], R_fail=why)
        if ep.program_log:
            runs.append(dict(t=tr, ok=bool(ok), **{"runs": [dict(x) for x in ep.program_log]}))
    if runs:
        fam["runs"] = runs
    return fam


def _lookahead_record(ep, rt, plan, certs, pix, th_new, rec, handles):
    """D1 look-ahead (11-20), RECORD ONLY: after Theta is recomputed at a boundary, check every later non-release step's admission on th_new (cover.lookahead).
    Appends to rec["lookahead"]; logs _event(kind="future_uncovered", step=j) for the first uncovered step; with handles["escalate"] and rt["where"] != "family" calls
    handles["escalate"].notify("future_uncovered", t_sim, ctx).  Never changes the run: an error is recorded (rec n_lookahead_errors) and the next non-release step is treated as uncovered.  -> the lookahead list."""
    from world_model.v2.checks import cover as COV
    from world_model.v2.checks.theta import Admission
    t_sim = float(ep.k) * CR.DT
    try:
        adms = {}
        for j in range(pix + 1, len(plan.segments)):
            if plan.segments[j].mode == "release":
                continue
            c = (certs or {}).get(j)
            adms[j] = Admission.from_json(c["admission"]) if (c is not None and c.get("admitted") and c.get("admission") is not None) else None
        la = COV.lookahead(th_new, adms, pix + 1)
    except Exception as e:                                     # a crashed look-ahead is not "nothing uncovered": the next non-release step counts as uncovered (the same path as a checked uncovered step)
        nxt = next((j for j in range(pix + 1, len(plan.segments)) if plan.segments[j].mode != "release"), None)
        if nxt is None:
            rec.setdefault("lookahead", []).append(dict(from_step=pix, t_sim=t_sim, error=repr(e), steps=[]))
            return []
        la = [dict(step=int(nxt), t=None, status="uncovered", recovery=None, why=f"look-ahead raised {e!r}: treated as uncovered")]
        rec.setdefault("lookahead", []).append(dict(from_step=pix, t_sim=t_sim, error=repr(e), steps=la))
        rec["n_lookahead_errors"] = int(rec.get("n_lookahead_errors", 0)) + 1
    else:
        rec.setdefault("lookahead", []).append(dict(from_step=pix, t_sim=t_sim, steps=la))
    bad = next((x for x in la if x["status"] == "uncovered"), None)
    if bad is None:
        return la
    _event(rt, kind="future_uncovered", step=bad["step"], t_table=bad["t"], why=bad["why"], t_sim=t_sim)
    esc = (handles or {}).get("escalate")
    if esc is not None and rt.get("where") != "family":
        esc.notify("future_uncovered", t_sim, dict(step=bad["step"], theta=th_new, why=bad["why"], lookahead=la, where=rt.get("where")))
    return la


def _escalate_rest(ep, rt, rec, esc, trigger, ctx=None):
    """D4 (11-20): the robot is at REST after a recovery.  Safe landing required (landed_safe), else nothing is adopted.  Loop: esc.at_rest(t_sim, ep) -> an adoption dict(segments, certs,
    handles, pre_phases) | None; a "wait" state advances the sim at rest (ep.run_phases hold, no motion) until the reply is ready or CALLBACK_TIMEOUT_S after the send; any other None = the run
    stays at rest (esc.state has the reason).  A reply whose certificates do not match its segments is refused here (fail closed).  -> dict(plan, certs, queue, handles) | None."""
    DT = CR.DT
    sg = rt.get("sg")
    t_sim = float(ep.k) * DT
    if trigger == "contradiction":
        esc.notify("contradiction", t_sim, dict(ctx or {}, where="nominal"))
    ok, why = _safe_ok(ep, sg)
    if not ok:
        _event(rt, kind="at_rest_unsafe", why=list(why), t_sim=t_sim)
        esc.unsafe(t_sim, list(why))
        return None
    for _ in range(4):
        t_sim = float(ep.k) * DT
        res = esc.at_rest(t_sim, ep)
        if res is not None:
            segs = list(res["segments"])
            bad = _check_certs(SimpleNamespace(segments=segs), res["certs"])
            if bad:
                _event(rt, kind="replan_refused", why=bad, t_sim=t_sim)
                esc.reject(res, "certificate mismatch: " + "; ".join(bad))
                return None
            if res.get("pre_phases"):
                ep.reset_track()
                ep.run_phases(list(res["pre_phases"]))
            _event(rt, kind="replan_from_rest", t_sim=t_sim, callback_id=res.get("callback_id"), plan_id=res.get("plan_id"), n_segments=len(segs))
            return dict(plan=SimpleNamespace(segments=segs), certs=res["certs"], queue=list(segs), handles=res.get("handles") or {})
        st = esc.state
        if st.get("action") != "wait":
            if st.get("status") in ("timeout", "late"):
                _event(rt, kind="callback_timeout", status=st.get("status"), t_sim=t_sim)
            return None
        n = max(1, int(math.ceil((float(st["until"]) - t_sim) / DT - 1e-9)))
        _event(rt, kind="at_rest_wait", t_sim=t_sim, until=float(st["until"]), wait_s=round(n * DT, 3))
        ep.run_phases([("hold", n * DT)])
    return None


def run_segments(ep, plan: BimanualPlan, rec, branch_backups=True, t0=None, interrupt=None, certs=None, handles=None, step0=0, step1=None, family=True):
    """the segment loop of world_trial on an existing episode (11-02: probe.py runs it after the probe, same episode).
    interrupt (11-13 F2, default None): dict(seg=<index into plan.segments | mode name>, t=<s from that segment's start>, resume=False, base_cmd=None, [theta_new, admission, stop]).
    After that segment's nominal run + counterfactual family, the stored backup of the latest branch point <= t (11-17; was the nearest) is run FOR REAL from the branch snapshot;
    rec["interrupt"] records the landing.  resume=False stops there; resume=True (base segment + base_stop landing at rest only) drives a continuation route from the landed
    base pose to the nominal end pose and runs the remaining plan segments.
    certs (11-17, default None = the planner's stored backups, no Rule 3 / 4): {step index: the Rule 1 step record of backends/rule1_contents.run_cell}.  Each step's admitted program
    (stored backup or read_then_retrace) is armed as the family / interrupt recovery; a missing / mismatched certificate refuses the run before it starts (rec['refused']).
    family (default True): False keeps the branch snapshots (the interrupt needs them) and skips the counterfactual families (HPP: P2 alone has 59 branch points, each recovery 15-30 s of sim).
    handles: dict(rule4=callable(seg, t_branch, theta_new, rest_at=None) -> dict(accepted, record, target, wall_s)) for Rule 4 at run time (None = Rule 4 missing).
    handles["escalate"] (D4, 11-20, default None = nothing below happens and the record is unchanged): the run-time call-back hook (runs/carry/runtime_rules.escalation_hook).
      go_safe_due(pix): a call-back was sent for the future-uncovered step pix -> at THAT boundary the step's certified recovery runs to a safe landing even if the boundary decision is
      `continue` (event go_safe, rec["go_safe"]).  Any safe landing of the carry (go_safe, or a boundary contradiction's recovery) is a REST: esc.at_rest(t_sim, ep) adopts a ready reply
      (new segments + certs from the landed state, the queue is replaced, the step index restarts), waits at rest (event at_rest_wait) up to CALLBACK_TIMEOUT_S after the send, or the run
      stays at rest (rec["escalation"]).  The hook is never called from a family run; U events do not call it."""
    t0 = time.time() if t0 is None else t0
    handles = handles or {}
    esc = handles.get("escalate")
    epoch = 0
    hold_viol = ep.track["viol"]
    certs_on = certs is not None
    events = []
    ep._rt = None
    ep._bread = None
    queue = list(plan.segments[step0:step1])
    if certs_on:
        bad = _check_certs(plan, certs) if (step0 == 0 and step1 is None) else _check_certs(plan, certs, step0, step1)
        rec["rule3"] = dict(certs=True, n_uncertified=0, n_uncertified_family=0, events=[])
        if bad:
            rec["refused"] = "refuse (cert mismatch): " + "; ".join(bad)
            rec["cert_problems"] = bad
            queue = []
    ix, pix = step0 - 1, step0 - 1
    boundary = None                                                  # the previous segment's boundary read (11-17, USER Q7)
    while queue:
        sg = queue.pop(0)
        ix += 1
        resumed = bool(sg.meta.get("_resumed"))
        if not resumed:
            pix += 1
            if certs_on:
                sg = _attach(sg, certs.get(pix))
        seg = sg.mode
        ep.store(seg)
        ep.reset_track()
        has_cert = certs_on and not resumed and "admission" in sg.meta
        rt = dict(sg=sg, seg=seg, ix=pix, admission=sg.meta.get("admission"), theta_0=sg.meta.get("theta_0"), handles=handles, events=events, where="nominal", t_branch=0.0,
                  t_end=(float(sg.meta["piece"].n * CR.DT) if "piece" in sg.meta else sg.meta.get("t_end")), rest_at=None) if has_cert else None
        ep._rt = rt
        bk = sg.meta["backup_phases"]
        if has_cert and sg.meta.get("program_phases") is not None:
            bk = sg.meta["program_phases"]
        # ---- boundary read -> Rule 3 at this step's t = 0 (11-17, USER Q7) ----
        if has_cert and boundary is not None and boundary.get("reads") and sg.meta.get("read_spec") is not None and sg.meta.get("theta_0") is not None:
            rd = boundary["reads"][-1]
            bev = dict(step=pix, seg=seg, y=rd["y"], nb=rd["nb"], valid=bool(rd["valid"]), v_max=rd["v_max"])
            rec.setdefault("boundary_reads", []).append(bev)
            if rd["valid"]:
                th_new = TH.theta_from_reading(sg.meta["read_spec"], sg.meta["theta_0"], rd["y"], theta_t=sg.meta["admission"].theta_cert)
                _lookahead_record(ep, rt, plan, certs, pix, th_new, rec, handles)      # D1 (11-20): record only; the run continues exactly as before
                rt["where"], rt["t_branch"] = "boundary", 0.0
                plan_b = _decide(ep, rt, th_new, 0.0)
                bev.update(_decision_json(plan_b))
                if plan_b["kind"] == "switch":
                    bk = plan_b["phases"]
                    bev["armed"] = plan_b["recovery"]
                elif plan_b["kind"] != "continue":                    # fallback / Rule 4 / uncertified: the recovery runs FOR REAL here and the run ends
                    ev = _event(rt, kind="boundary_contradiction", step=pix, y=rd["y"])
                    ep.reset_track()
                    ep.program_log = []
                    kb = ep.k
                    _execute(ep, rt, plan_b, True, ev)
                    bev["ran"], bev["certified"] = ev.get("ran"), ev.get("certified")
                    rec["boundary"] = dict(bev, landing=_landing(ep, kb), event=ev)
                    rt["where"] = "nominal"
                    if esc is not None:
                        new = _escalate_rest(ep, rt, rec, esc, "contradiction", dict(step=pix, seg=seg, why="boundary contradiction", theta=th_new))
                        if new is not None:
                            plan, certs, queue, boundary, ix, pix, epoch = new["plan"], new["certs"], new["queue"], None, -1, -1, epoch + 1
                            handles.update(new["handles"])
                            continue
                    break
                rt["where"] = "nominal"
        if esc is not None and has_cert and not resumed:
            gs = esc.go_safe_due(pix)
            if gs is not None:                                              # D4b: a call-back is out for THIS step (look-ahead said uncovered): go safe first, even on `continue`
                rt["where"], rt["t_branch"] = "boundary", 0.0
                ev = _event(rt, kind="go_safe", step=pix, why=gs.get("why"), callback_id=gs.get("callback_id"))
                ep.reset_track()
                ep.program_log = []
                kb = ep.k
                _execute(ep, rt, dict(kind="fallback" if bk is not None else "uncert", phases=bk, recovery="go_safe", action="go_safe", certified=bk is not None, why="go safe"), True, ev)
                lg = _landing(ep, kb)
                rec.setdefault("go_safe", []).append(dict(step=pix, seg=seg, landing=lg, event=ev))
                rt["where"] = "nominal"
                esc.mark_safe(pix, bool(lg.get("landed_safe", lg["in_R"])))
                new = _escalate_rest(ep, rt, rec, esc, "go_safe")
                if new is not None:
                    plan, certs, queue, boundary, ix, pix, epoch = new["plan"], new["certs"], new["queue"], None, -1, -1, epoch + 1
                    handles.update(new["handles"])
                    continue
                break
        boundary = None
        sn0 = ep.snapshot()
        branches = [(0.0, sn0)]
        bfun = (lambda e, tr: branches.append((tr, e.snapshot()))) if branch_backups and seg != "release" else None
        if "cc" in sg.meta:
            ep.cc = sg.meta["cc"]                              # the planned joint references
        if "hpp" in sg.meta:
            ep.hpp = sg.meta["hpp"]                            # build step 4: the HPP plan (planners/hpp_recovery.HppPlan) the wb_recover phase asks
        if seg != "release":
            ep.last_accel = sg.meta["accel"]                   # 11-03 item 10 (was set inside CarryEpisode.segment_phases)
        if has_cert and seg != "release" and seg not in PRE_GRASP_MODES and ("cc" in sg.meta or "hpp" in sg.meta) and pix + 1 < len(plan.segments):
            nxt = certs.get(pix + 1)
            if nxt is not None and nxt.get("admitted") and nxt.get("read_spec") is not None:
                ep._bread = dict(n_read=40, reads=[])           # the hold at the end of this move is read (n_read = rule1_contents.N_READ_RT, ASSUMED)
        co = sg.meta.get("claw_open")
        if co is None and seg == "approach" and sg.gripper:                # 11-20 B4: the pre-grasp drive runs with the claws at the planned opening (fully open)
            co = float(np.mean(list(sg.gripper.values())))
        if co is not None and abs(ep.claw_frac() - float(co)) > 1e-6:
            ep.set_claws(float(co), CLAW_CLOSE_T_S)
        if seg == "approach":
            ep._pre_end_pose = sg.meta.get("end_pose")
        grasp_ok = True
        if seg == "grasp":
            grasp_ok = _run_grasp(ep, sg, rec)
        else:
            ep.run_phases(sg.meta["phases"], branch=bfun)
        boundary, ep._bread = ep._bread, None
        nominal = dict(viol=ep.track["viol"], **{k: round(float(v), 4) for k, v in ep.track.items() if k not in ("viol", "viol_all")})
        nominal["viol_all"] = copy.deepcopy(ep.track["viol_all"])      # 11-12 B1 (additive)
        fl_nom = ep.ctl.rec.summary()          # 11-03 F2: nominal run of this segment (incl. the per-joint torque ratios); backups: nominal-run keys only
        okR, whyR = ep.in_R()
        nominal["end_in_R"], nominal["R_fail"] = okR, whyR
        fam = dict(n_bad=0, first_bad=None, n=0)
        end_sn = None
        if bk is not None and branch_backups:
            end_sn = ep.snapshot()
            if family:
                fbr = list(branches) if (pix > 0 and not resumed) else list(branches[1:])      # 11-17: t = 0 too after the first step (Rule 1 checks it)
                _run_family(ep, sg, rt if rt is not None else {}, fbr + [(None, end_sn)], bk, fam)
                ep.restore(end_sn)
                ep.program_log = []
                if rt is not None:
                    rt["where"], rt["t_branch"] = "nominal", 0.0
        rec["segments"].append(dict(seg=seg, nominal=nominal, family={0.0: fam}, fl=fl_nom, recovery_start=RECOVERY_START, branch_coverage=copy.deepcopy(BRANCH_COVERAGE),
                                    accel=(dict(ep.last_accel) if seg != "release" and getattr(ep, "last_accel", None) else None),
                                    **(dict(resumed=True) if resumed else {}), **(dict(epoch=epoch) if epoch else {})))
        if not grasp_ok:                                                  # the grasp tolerance was missed: stopped safe, nothing welded, the run ends (rec["grasp"]["refused"])
            break
        if interrupt is not None and not resumed and "interrupt" not in rec and (interrupt["seg"] == pix or interrupt["seg"] == seg):
            cont = _interrupt(ep, plan, sg, pix, branches, bk, interrupt, rec, rt, end_sn, dict(handles=handles, events=events, family=family))
            if cont is None:
                break
            queue = cont + queue
            continue
        if nominal["viol"]:
            break
    ep._rt = None
    ep._bread = None
    if events and "rule3" not in rec:
        rec["rule3"] = dict(certs=False, n_uncertified=0, n_uncertified_family=0, events=[])
    if "rule3" in rec:
        rec["rule3"]["events"] = [dict(e) for e in events]
        rec["rule3"]["n_uncertified"] = sum(1 for e in events if not e.get("certified", True) and e.get("where") != "family")
        rec["rule3"]["n_uncertified_family"] = sum(1 for e in events if not e.get("certified", True) and e.get("where") == "family")
    rec["pre_hold_viol"] = hold_viol
    if esc is not None:
        esc.finish(rec)
    rec["truth_end"] = CR._jsonable(SC.object_truth(ep.m, ep.d))
    rec["end_in_R"] = ep.in_R()
    if hasattr(ep, "landed_safe"):
        rec["end_landed_safe"] = ep.landed_safe()
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def wait_for_grasp(ep, q_hold):
    """the SERVO CHECK before a weld (USER 11-20): hold until each claw TCP is within GRASP_TOL_MM / GRASP_TOL_DEG of the TCP pose of q_hold at the same base pose, for at most GRASP_SETTLE_MAX_S.
    It measures the arms against their own target; the base's parking error and the object's pose are not in it.  -> (reached, ep.tcp_error(q_hold) at the end, waited [s])."""
    reached = lambda e_: e_["tcp_err_mm"] <= GRASP_TOL_MM and e_["tcp_err_deg"] <= GRASP_TOL_DEG
    waited, e = 0.0, ep.tcp_error(q_hold)
    while not reached(e) and waited < GRASP_SETTLE_MAX_S - 1e-9:
        ep.run_phases([("hold", GRASP_POLL_S)])
        waited += GRASP_POLL_S
        e = ep.tcp_error(q_hold)
    return bool(reached(e)), e, waited


def grasp_missed(e, waited):
    """the refusal text of a grasp that wait_for_grasp did not reach."""
    return (f"grasp not reached: TCP error {e['tcp_err_mm']:.2f} mm / {e['tcp_err_deg']:.2f} deg after {waited:.2f} s "
            f"(tolerance {GRASP_TOL_MM} mm / {GRASP_TOL_DEG} deg, ASSUMED); stopped safe, nothing welded")


def _run_grasp(ep, sg, rec):
    """11-20 B4 / USER 11-20: run a grasp segment.  Phases up to the claw close (the approach legs), then the SERVO CHECK: each claw TCP must be within GRASP_TOL_MM / GRASP_TOL_DEG of the TCP pose of
    the nominal hold q at the same base pose (polled up to GRASP_SETTLE_MAX_S).  Reached -> claws close, ep.set_hold(nominal hold) welds at the current pose, sets ep.q0 to the NOMINAL hold (the
    certified plan key binds), then the rest of the phases (the hold).  Missed -> stop safe (the arms keep their command, the claws stay open), NO weld, rec["grasp"]["refused"], returns False.
    rec["grasp"] = dict(spec, tcp_err_mm, tcp_err_deg, q_residual_inf, tol, base_pose_nominal, base_pose_measured, obj_shift_mm, settle_s)."""
    ph = list(sg.meta["phases"])
    k = next((i for i, p in enumerate(ph) if p[0] == "claw"), None)
    q_hold = sg.meta["q_hold"]
    spec = None
    if getattr(ep, "wp", None) is not None and getattr(ep.wp, "grasp", ()):
        g = ep.wp.grasp[0]
        spec = dict(side=g[0], roll_deg=g[1], pitch_deg=g[2])
    if k is None:
        ep.run_phases(ph)
        return True
    ep.run_phases(ph[:k])
    reached, e, waited = wait_for_grasp(ep, q_hold)
    p0 = getattr(ep, "_obj_p0", None)
    info = dict(spec=spec, tcp_err_mm=float(e["tcp_err_mm"]), tcp_err_deg=float(e["tcp_err_deg"]), q_residual_inf=float(e["q_residual_inf"]), per_side=e["per_side"],
                tol=dict(mm=GRASP_TOL_MM, deg=GRASP_TOL_DEG, tag="ASSUMED (user-accepted 11-20)"), settle_s=round(waited, 4), settle_max_s=GRASP_SETTLE_MAX_S,
                base_pose_nominal=(None if getattr(ep, "_pre_end_pose", None) is None else [float(v) for v in ep._pre_end_pose]),
                base_pose_measured=(ep.sb.pose().tolist() if getattr(ep, "base", "") == "swerve" else None),
                obj_shift_mm=(None if p0 is None else 1e3 * float(np.linalg.norm(ep.d.xpos[ep.obj] - p0))), claw_close_s=None)
    rec["grasp"] = info
    if not reached:
        info["refused"] = grasp_missed(e, waited)
        rec["refused"] = "refuse (grasp): " + info["refused"]
        return False
    info["claw_close_s"] = float(ph[k][2]) if len(ph[k]) > 2 and ph[k][2] is not None else CLAW_CLOSE_T_S
    ep.run_phases([ph[k]])
    ep.set_hold(q_hold)
    ep.run_phases([p for p in ph[k + 1:] if p[0] != "weld"])
    return True


def _landing(ep, k0):
    ok, why = ep.in_R()
    d = dict(in_R=ok, R_fail=why, base_pose=(ep.sb.pose().tolist() if getattr(ep, "base", "") == "swerve" else None),
             obj_truth=CR._jsonable(SC.object_truth(ep.m, ep.d)), viol=ep.track["viol"], viol_all=copy.deepcopy(ep.track["viol_all"]),
             recovery_s=round((ep.k - k0) * CR.DT, 3), t_abs=round(ep.k * CR.DT, 3))
    if hasattr(ep, "landed_safe"):
        ok_s, why_s = ep.landed_safe()
        d.update(landed_safe=bool(ok_s), safe_fail=list(why_s))
    return d


def _interrupt(ep, plan, sg, ix, branches, bk, spec, rec, rt=None, end_sn=None, ctx=None):
    """execute-and-continue: restore the latest branch snapshot <= spec["t"] (11-17), run the armed recovery for real, record the landing.
    spec may carry a belief that arrived at t: theta_new (+ admission; default the segment's certificate) -> Rule 3:
      continue  keep the armed recovery (nothing runs unless spec["stop"]);   switch  re-arm that recovery (the family branches >= t_branch re-run with it: family_after_switch);
      fallback certified on theta_new  run the fallback now (certified);   anything else  Rule 4 (handles["rule4"]) then the uncertified cascade (certified False, counted).
    spec["stop"] (default: True without theta_new, False with it) runs the armed recovery from t_branch.  -> None (stop the run) | list of continuation Segments (resume)."""
    out = rec["interrupt"] = dict(seg_index=ix, seg=sg.mode, t_req=float(spec["t"]), resume_req=bool(spec.get("resume", False)))
    if bk is None or len(branches) == 0:
        out["error"] = "no stored backup (or no branch points) for this segment"
        return None
    t_req = float(spec["t"])
    le = [b for b in branches if b[0] <= t_req + 1e-9]                    # the latest snapshot <= t: a certified state
    tr, sn = max(le, key=lambda b: b[0]) if le else branches[0]
    out["t_branch"] = float(tr)
    theta_new = spec.get("theta_new")
    stop = bool(spec.get("stop", theta_new is None))
    rt_i = dict(rt or {})
    ctx = ctx or {}
    rt_i.update(sg=sg, seg=sg.mode, where="interrupt", t_branch=float(tr), events=ctx.get("events", (rt or {}).get("events", [])), handles=ctx.get("handles", (rt or {}).get("handles", {})),
                t_end=(float(sg.meta["piece"].n * CR.DT) if "piece" in sg.meta else sg.meta.get("t_end")), rest_at=None)
    if spec.get("admission") is not None:
        rt_i["admission"] = spec["admission"]
    if theta_new is not None:
        ep._rt = rt_i
        plan_i = _decide(ep, rt_i, theta_new, float(tr))
        cv = out["cover"] = dict(t=t_req, t_b=float(tr), **_decision_json(plan_i), certified=bool(plan_i["certified"]))
        if plan_i["kind"] == "continue":
            cv["ran"] = "nothing (admitted recovery kept; nominal run stands)" if not stop else "the armed recovery (stop requested)"
            if not stop:
                ep._rt = rt
                return []
        elif plan_i["kind"] == "switch":
            bk = plan_i["phases"]                                              # re-arm: the later stops use it
            cv["armed"] = plan_i["recovery"]
            fam = dict(n_bad=0, first_bad=None, n=0)
            if end_sn is not None and ctx.get("family", True):
                _run_family(ep, sg, rt_i, [b for b in branches if b[0] >= tr - 1e-9] + [(None, end_sn)], bk, fam)
            out["family_after_switch"] = fam
            cv["ran"] = "nothing yet (re-armed)" if not stop else f"re-armed {plan_i['recovery']!r}, then run (stop requested)"
            if not stop:
                if end_sn is not None:
                    ep.restore(end_sn)
                ep._rt = rt
                return []
        else:                                                                   # fallback (certified) / Rule 4 / uncertified: runs now
            ep.restore(sn)
            ep.reset_track()
            ep.program_log = []
            k0 = ep.k
            ep.base_stop_log = []
            rt_i["where"] = "interrupt"
            ev = _event(rt_i, kind="interrupt_cover", t_req=t_req)
            _execute(ep, rt_i, plan_i, False, ev)
            cv.update(ran=ev.get("ran"), certified=ev.get("certified"), cascade_tried=ev.get("cascade_tried"))
            out["landing"] = _landing(ep, k0)
            out["backup"] = [ev.get("ran")]
            ep._rt = rt
            return _after_landing(ep, plan, sg, ix, tr, spec, out)
    ep.restore(sn)
    ep.reset_track()
    k0 = ep.k
    ep.base_stop_log = []
    ep.program_log = []
    rt_i["where"] = "interrupt"
    ep._rt = rt_i if (rt is not None or rt_i.get("admission") is not None) else None
    ep.run_phases(bk)
    ep._rt = rt
    out["landing"] = _landing(ep, k0)
    out["backup"] = [ph[0] for ph in bk]
    if ep.program_log:
        out["program"] = [dict(x) for x in ep.program_log]
    return _after_landing(ep, plan, sg, ix, tr, spec, out)


def _after_landing(ep, plan, sg, ix, tr, spec, out):
    """the resume part of an interrupt (unchanged 11-13 F2 logic): a base segment landed at rest drives the PLANNED remaining route and runs the later plan segments."""
    if not out["resume_req"]:
        return None
    if sg.mode in PRE_GRASP_MODES:                                    # 11-20 B4: not built -> fails closed (the robot stays at the landing, nothing is driven)
        out["resume"] = dict(done=False, why="resume of the pre-grasp base segment is not built (fails closed: the robot stays at the landing)")
        return None
    if "base_ref" not in sg.meta or sg.meta.get("end_pose") is None:
        out["resume"] = dict(done=False, why="resume is built for a base segment only (this segment has no base_ref / nominal end pose)")
        return None
    if not any(b["at_rest"] for b in getattr(ep, "base_stop_log", [])[-1:]):
        out["resume"] = dict(done=False, why="the landing is not a base_stop at rest")
        return None
    from world_model.v2.backends import base_route as BR
    p_now, p_end = ep.sb.pose(), sg.meta["end_pose"]
    try:
        # USER 11-17: resume = finish the PLANNED route from the landed pose
        from world_model.v2.checks import base_stop as BS
        planned = BR.normalize_route(sg.meta["base_ref"]["route"])
        box = BX.from_dict(sg.meta["base_ref"]["box"])
        segs = BS.segment_table(planned, box, BR.GAP_S)
        i_seg = getattr(getattr(ep, "driver", None), "aborted_index", None)       # USER 11-22: the ACTUAL segment the base was in (the driver's clock can lag the nominal timeline)
        if i_seg is None:
            i_seg = BS.interrupted_index(segs, float(tr))
        route = BR.remaining_route(BR.route_start(p_end, planned), planned, i_seg, p_now)
        rinfo = dict(route=[list(r) for r in route], from_pose=[float(a) for a in p_now], to_pose=[float(a) for a in p_end])
        if not route:
            raise ValueError("already at the nominal end pose")
        cc = sg.meta.get("cc")
        if cc is not None and getattr(ep, "world", None) is not None and ix > 0:
            rinfo["sweep"] = BR.check_continuation(ep.world, cc.geo, plan.segments[ix - 1].mode, p_now, route)
            if not rinfo["sweep"]["ok"]:
                raise ValueError(f"continuation sweep collides ({rinfo['sweep']['min_dist_m'] * 1e3:.1f} mm)")
        else:
            rinfo["sweep"] = "not run (no cc / world)"
    except ValueError as e:
        out["resume"] = dict(done=False, why=str(e))
        return None
    out["resume"] = dict(done=True, **rinfo)
    if spec.get("base_cmd") is None:
        cmd, box_d = sg.meta["base_ref"]["base_cmd"], sg.meta["base_ref"]["box"]
    else:
        cmd = float(spec["base_cmd"])
        box_d = BX.as_dict(BX.box_of(cmd))
    ref = dict(route=[[k, float(v)] for k, v in route], base_cmd=cmd, box=box_d)
    csg = copy.copy(sg)
    csg.meta = dict(sg.meta, phases=[("base_move", ref)], base_ref=ref, backup_phases=None, _resumed=True)
    return [csg]


class LegacyCarryExecutor:
    """types.Executor.  sim.episode = a CarryEpisode; sim.handles: rec (record dict, default {"segments": []}), branch_backups (True), t0, interrupt, certs, rule4 (11-17)."""

    def run(self, plan, sim, monitors=()):
        h = sim.handles
        rec = h.get("rec")
        if rec is None:
            rec = dict(segments=[])
        return run_segments(sim.episode, plan, rec, h.get("branch_backups", True), h.get("t0"), interrupt=h.get("interrupt"), certs=h.get("certs"), handles=h)
