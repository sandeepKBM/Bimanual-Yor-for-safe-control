"""backends/carry/probe.py -- soft-to-strong lift probe ("probe ladder"), user 11-02/03.  SIMULATION ONLY.

USER 11-02: "given any bound it should start conservatively ... poke softly and see and then learn and keep strengthening the bound".

Setting: object grasped (rigid weld, ASSUMED 11-01) and still resting on the counter; the arm reference stays at the rest pose (no
commanded motion).  Rung k ramps the payload feedforward (LeverCtl lever split, total mass m_ff,k) over T_RAMP, holds T_HOLD, and
reads the vertical load the two claws carry from joint torques (robot-observable: encoders, commanded torque, the arm's own model):

    L = sum_s  e_z . (J_s^T)^+ (tau_cmd,s - bias_s(q)) / g        J_s = 6x7 TCP Jacobian, bias_s = own-arm gravity + Coriolis (MODEL)
    (+ uniform joint-torque noise +-TAU_NOISE per joint and sample, ASSUMED; its worst case is propagated into the bound, MODEL)

What a rung teaches (belief Theta_t = interval of the total carried mass M; the object's empty mass is known):
  still on the counter: the arms carry L and the counter the rest (>= 0)      =>  M >= L - EPS_LO      (lower bound rises)
  hanging free:  L stops growing while m_ff grows (dL < FREE_RATIO dm)         =>  M in [L - EPS_FREE, L + EPS_FREE]
  EPS_LO, EPS_FREE: MEASURED by `calibrate` (max over n worlds of the read residual) + the propagated noise bound (MODEL).

Rung admission on Theta_t (checked BEFORE the rung runs; the soft-first part):
  torque     static u at the rest pose with the full feedforward m_ff,k <= U_ADMIT          proof under MODEL (quasi-static; in steady
             state the arms carry min(M, ~m_ff) so the feedforward bounds the load)
  overshoot  m_ff,k - M_lo(Theta_t) <= O_MAX                                                 ASSUMED; bounds how far and how fast a
             lighter-than-pushed object rises (rise / tilt / spill measured per rung in `calibrate`, sampled)
The first rung pushes no more than the LIGHTEST object in Theta_0 (overshoot <= 0 by construction).
Stop: free -> interval; M_lo > the heaviest carry admissible (verdict decided: refuse, never lifted); next rung not admissible ->
refuse; the static verdict is already the same for all of Theta_0 -> no probe at all.
After the probe: refuse = ramp the push down, let go in place (weld off, retreat); admit = set the belief, ramp to the new nominal
feedforward and run the carry segments (carry.run_segments, stored backups) in the SAME episode.

A2 (2026-12-14, ClawGuardProbe only): config().weigh_com != "prior" adds, after a ladder that ended FREE, a measurement of where the contents' weight sits (backends/carry/probe_com.py holds the
MODEL: wrench statics of the claw reads, noise propagation, tilt / acceleration height formulas): xy = the last free rung's wrench; xy_rungs = + N_EXTRA_FREE more free holds; xy_tilt / xy_accel = + a
tilt about the world x and y axes (<= 2.5 deg) / a horizontal acceleration along x and y (<= 0.3 m/s^2) with the claws back at the hanging pose afterwards.  Each motion is admitted first
(_motion_ok: the claw payload row on the measured load x (1 + a / g) and the joint-torque rows on the acceleration box at the heaviest mass of the interval), and the tilt only as far as the
lowest crate corner stays above the support (probe_com.tilt_limit).  Result: self.com (the record, summary["com"]) and self.measured() (objects.Measured for the admission).  prior = nothing of this runs.
The runs (calibrate, end-to-end, one-poke ablation) are runs/probe_run.py (calibrate also writes CALIB "COM": the wrench-COM residuals).
"""
from __future__ import annotations

import contextlib
import functools
import json
import os
import pathlib
import re

import mujoco
import numpy as np

from world_model.v2.core import results as RS
from world_model.v2.core import tasks as TK

from world_model.v2.backends.carry import carry as CR
from world_model.v2.backends.carry import carry_cert as CC
from world_model.v2.backends.carry import envelope as E
from world_model.v2.backends.carry import probe_com as PC
from world_model.v2.core.worlds import objects as OB
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.backends.carry import thresholds as TH
from world_model.v2.core.config import config, env_snapshot
from world_model.v2.core import registry as RG

G = OB.G
DM = 0.25            # ASSUMED: push step between rungs [kg of feedforward]
O_MAX = 1.0          # ASSUMED: largest push above the current lower bound [kg]
T_RAMP = 0.3         # design: ramp time per rung [s]
T_HOLD = 0.4         # design: hold before reading [s]
N_READ = 40          # design: readings averaged over the last N_READ control steps of the hold (0.2 s)
FREE_RATIO = 0.2     # ASSUMED: "free" when the read grows by less than FREE_RATIO x the push step (one rung; calibrated)
TAU_NOISE = 0.05     # ASSUMED: joint-torque reading noise, uniform +-TAU_NOISE per joint [Nm] (real NERO value unknown)
PROBE_METHOD = config().probe   # default "claw_guard" (USER 11-13); "poslift" | "poslift_ff"; make_probe(method=) overrides
METHODS = ("poslift", "poslift_ff", "claw_guard")               # selectable probe methods (env BIMANUAL_PROBE / CLI); claw_guard is the default since 11-13 (USER).  The push ladder (class Probe) is no longer selectable by env / CLI
_PROGRAMMATIC = ("ladder",)                                     # make_probe(method="ladder") only: probe_al (AL = push ladder) and the probe_liftoff variants subclass / patch Probe
if PROBE_METHOD not in METHODS:
    raise ValueError(f"BIMANUAL_PROBE={PROBE_METHOD!r} not in {METHODS}")
# poslift constants (option A, "lift by position, read while holding"; env PL_* kept from the 11-09 prototype runs)
DZ = float(os.environ.get("PL_DZ", 0.001))               # ASSUMED, USER-approved 11-09 (poslift): height step between rungs [m]
Z_MAX = float(os.environ.get("PL_Z_MAX", 0.020))         # ASSUMED, USER-approved 11-09 (poslift): hard cap on the commanded claw rise [m]
FREE_TOL = float(os.environ.get("PL_FREE_TOL", 0.05))    # ASSUMED, USER-approved 11-09 (poslift): "free" when N_FREE_CONFIRM consecutive |dL| < FREE_TOL [kg]
T_MOVE = 0.3                                             # design (= T_RAMP): time for one height step / feed-forward ramp [s]
T_HOLD_POSLIFT = float(os.environ.get("PL_T_HOLD", 1.2))  # ASSUMED, USER-approved 11-09 (poslift): hold per height rung [s]
N_FREE_CONFIRM = 2                                       # ASSUMED, USER-approved 11-09 (poslift): consecutive flat dL needed
DZ_MIN = float(os.environ.get("PL_DZ_MIN", 0.0001))      # ASSUMED, USER-approved 11-09: smallest adaptive height step [m]; below it the probe stops (rung_not_admissible)
POSLIFT_CALIB = pathlib.Path(__file__).resolve().parents[2] / "nero" / "results" / "probe_calib_poslift_adaptive_2026-11-09" / "CALIB.json"   # MEASURED n=20/task, tracker flmpc_basic, adaptive step K_STEP (README next to it; the 11-09 fixed-step FL-MPC file is probe_calib_poslift_2026-11-09)
LADDER_CALIB = "/data/local/ss5772/contents/probe_calib_2026-11-03/CALIB.json"                                              # MEASURED 11-03 (ladder only)
# Stage 0b (11-12): two opt-in methods next to poslift (bug B6: the adaptive height step stops at headroom < K_STEP x DZ_MIN = 0.71 kg, so the
# probe cannot resolve loads above ~2.4 kg box / ~2.6 kg tray6).  New numbers below need user approval before any claim rests on them.
DM_FINE = float(os.environ.get("PL_DM_FINE", 0.1))                 # ASSUMED (proposal, needs approval): poslift_ff finish-phase feed-forward step [kg]
FF_FREE_RATIO = float(os.environ.get("PL_FF_FREE_RATIO", FREE_RATIO))   # ASSUMED (needs approval): finish-phase free test dL < FF_FREE_RATIO x DM_FINE (the 11-03 ladder rule, FREE_RATIO reused)
FF_T_HOLD = float(os.environ.get("PL_FF_T_HOLD", T_HOLD_POSLIFT))   # ASSUMED (needs approval): hold per finish rung [s] = the poslift height-rung hold (USER-approved 11-09 for height rungs), reused
_RESULTS = pathlib.Path(__file__).resolve().parents[2] / "nero" / "results"
JUMP_FILE = _RESULTS / "probe_jump_2026-11-12" / "JUMP.json"       # MEASURED per-task max per-rung load jump of the height ladder (kstep_calib_2026-11-09, n=20/task); not a bound
NEW_CALIB = {"poslift_ff": _RESULTS / "probe_calib_poslift_ff_2026-11-12" / "CALIB.json",          # poslift_ff: not copied into the repo (run copy under bimanual_data/contents/probe_fix_2026-11-12/)
             "claw_guard": pathlib.Path(RS.PROBE_CALIB_CLAW_GUARD)}   # MEASURED n=20/task: box_stand, pot; README next to it
T_TILT = 0.6         # ASSUMED (A2): duration of one tilt (and of the tilt back) [s]; smoothstep, peak angular acceleration 6 theta / T^2 = 0.73 rad/s^2 at 2.5 deg
RETURN_TOL_MM = 2.0      # ASSUMED (A2 review 4): a probe motion must bring the claw midpoint back within this [mm] ...
RETURN_TOL_DEG = 0.5     # ASSUMED (A2 review 4): ... and the TCP frames within this [deg] of where they were, else the height is dropped (the box falls back to the xy set)
PITCH_BOUND_DEG = 1.0    # ASSUMED (A2 review 4): bound on the pitch / roll the hanging box already has about a horizontal axis [deg]; added to every corner-clearance check
ACC_OVERSHOOT = 0.25     # ASSUMED (A2 review 3): tracking overshoot of the commanded acceleration; the commanded peaks are ACC_MAX / (1 + ACC_OVERSHOOT), the rows admit the full ACC_MAX, and a measured peak above ACC_MAX voids the read
T_SETTLE = 0.5      # ASSUMED (A2): settle after the tilt back [s]
T_ACC = 1.0          # ASSUMED (A2): duration of the acceleration move [s]; smoothstep, peak acceleration 6 D / T^2 = A_CMD (D = A_CMD T^2 / 6 = 0.04 m)
A_CMD = PC.ACC_MAX / (1.0 + ACC_OVERSHOOT)       # [m/s^2] commanded peak linear acceleration of any probe motion (by construction <= ACC_MAX when the tracking overshoot stays <= ACC_OVERSHOOT)
N_EXTRA_FREE = 2     # ASSUMED (A2, xy_rungs): extra free holds after the ladder's free rung; each is read like a rung (same pose, same load: already admitted), the intervals are intersected
T_EXTRA_HOLD = 0.5   # ASSUMED (A2): hold before the reads of an extra free rung [s] (>= the N_READ window)
PL_ENV = ("PL_DZ", "PL_Z_MAX", "PL_FREE_TOL", "PL_T_HOLD", "PL_DZ_MIN", "PL_DM_FINE", "PL_FF_FREE_RATIO", "PL_FF_T_HOLD", "PL_CLAW_CALIB", "PL_JUMP_FILE")   # every env override the probe reads


def pl_overrides():
    """{PL_* name: value} of the env overrides set in this process (ASSUMED values replaced by hand, or a read-only file override); {} when none."""
    return {k: os.environ[k] for k in PL_ENV if os.environ.get(k)}


# ------------------------------------------------------------------------------------------------- specs and static verdicts
def n_cups(task):
    """number of mugs of a tray task key: "tray6" -> 6; a table-behind key ("tray6_behind") parses the same way (11-12 fix, B11: int('6_behind') raised).
    Keys that parsed before give the same value."""
    if not task.startswith("tray"):
        return 0
    m = re.match(r"tray(\d+)", task)
    return int(m.group(1)) if m else int(task[4:])


def _taskdef(task):
    try:
        return TK.task(task)
    except KeyError as e:
        raise ValueError(f"probe: unknown task {task!r} (core/tasks.py TASKS has no such row)") from e


def empty_mass(task):
    """empty-object mass [kg]: core/tasks.py TaskDef.empty_mass (the one copy); the pot's (MODEL: pot + lid, geom volume x PLA density) comes from the scene.
    An unknown task raises."""
    t = _taskdef(task)
    if t.empty_mass is None:
        if task == "pot":
            return SC.pot_empty_props()[0]
        raise ValueError(f"probe.empty_mass: task {task!r} has no empty mass in core/tasks.py and no scene source")
    return float(t.empty_mass)


def prior_contents(task):
    """contents mass interval (lo, hi) [kg] of the full prior: core/tasks.py TaskDef.prior (the one copy).  Tray with mugs: n_cups x (empty mug + fill per mug);
    other tasks: the TaskDef prior as is.  An unknown task raises."""
    t = _taskdef(task)
    if t.prior is None:
        raise ValueError(f"probe.prior_contents: task {task!r} has no prior in core/tasks.py")
    lo, hi = TK.prior_box(task)
    if t.n_cups:
        return t.n_cups * (OB.CUP["empty"] + lo), t.n_cups * (OB.CUP["empty"] + hi)
    return lo, hi


def interval_spec(task, c_lo, c_hi, com=None, world=None, meas=None):
    """ObjectSpec for contents mass in [c_lo, c_hi].  meas (A2, objects.Measured or None): the weighing's measured COM box / claw loads (box tasks only: the COM set is the measured box clipped to
    the interior, NOT the single-point `com` oracle); None = the whole interior, as before.  Tray: the total fill is known only as a total, so one mug may hold all of
    it: per-mug fill <= min(fill_max, total fill hi) sets the spill limit (MODEL, conservative).
    A set world (GeomWorld) has no single crate: RAISES (G2; it used to build the NOMINAL crate silently) -- use contents_specs.vertex_specs / vertex_corner_specs."""
    if world is not None:
        from world_model.v2.backends import contents_specs as _CS
        if _CS.is_set_world(world):
            raise ValueError("interval_spec: set world; use contents_specs.vertex_specs")
    kind = _taskdef(task).kind
    if com is not None and kind != "box":                                       # the boxed tasks (TaskDef.kind "box") take a point COM
        raise NotImplementedError(f"a point COM (oracle_theta) is built for the boxed tasks only, not {task!r}")
    if task == "pot":
        if meas is not None:
            raise NotImplementedError(f"a measured COM box (weigh_com) is built for the box only, not {task!r}")
        return SC.pot_spec(c_lo, c_hi)                       # solid puck: no spill row; the loose-lid slide limit (mu_lid_min g) is the open-content row
    if not task.startswith("tray"):
        if world is not None and getattr(world, "box_outer", None) is None:
            raise ValueError(f"interval_spec({task!r}): world {type(world).__name__} has no box_outer (no nominal stand-in for a drawn world)")
        return OB.boxed(c_lo, c_hi, com=com, outer=None if world is None else world.box_outer, meas=meas)      # world: the run world's drawn crate; None = nominal
    if meas is not None:
        raise NotImplementedError(f"a measured COM box (weigh_com) is built for the box only, not {task!r}")
    n = n_cups(task)
    sp = OB.coffee_tray(n)
    sp.contents = OB.Contents(c_lo, c_hi, sp.contents.P, dict(sp.contents.labels, m=f"probe interval {c_lo:.3f}..{c_hi:.3f} kg"))
    f_hi = float(np.clip(c_hi - n * OB.CUP["empty"], 0.0, OB.CUP["fill_max_kg"]))
    h_fill = SC.CUP_BOT + f_hi / (SC.WATER * np.pi * SC.CUP_RIN ** 2)
    sp.open_limits = [OB.OpenLimit("cup_spill", OB.cup_spill_limit(OB.CUP["D"], OB.CUP["H"], h_fill),
                                   "a_max = g 2 (H - h) / D, one mug holding the whole fill hi")]
    return sp


_REST_OVERRIDE = []        # stack of (tag, Envelope): rest_pose()


@contextlib.contextmanager
def rest_pose(env, tag):
    """inside: the probe's rest-pose rows (rung_torque_u, rung_tau_u, claw_cap_kg, l_admit_max, l_tau_admit_max) use `env` (an Envelope with path key "p0"), e.g. the HPP grasp arms (backends/hpp_static.rest_envelope).  `tag` keys the load caches."""
    _REST_OVERRIDE.append((str(tag), env))
    try:
        yield env
    finally:
        _REST_OVERRIDE.pop()


def _rest_envelope(task, world=None):
    """rest-pose envelope of the probe: the one given with rest_pose(), e.g. the planned HPP grasp arms (backends/hpp_static.rest_envelope).  No default rest pose: without one it raises."""
    if _REST_OVERRIDE:
        return _REST_OVERRIDE[-1][1]
    raise ValueError("the probe's rest pose must be given with probe.rest_pose(backends/hpp_static.rest_envelope(...)); no default rest pose is built")


def rung_torque_u(task, m_ff, world=None):
    """static u at the rest pose (path key p0, a = 0) carrying total mass m_ff (contents m_ff - empty, COM anywhere in P): MODEL."""
    c = max(m_ff - empty_mass(task), 0.0)
    P = interval_spec(task, *prior_contents(task)).contents.P
    u, _ = _rest_envelope(task, world=world).worst(OB.Contents(c, c, P), ["p0"], 0.0, "two_lever")
    return float(u)


# ------------------------------------------------------------------------------------------------- the probe itself
def true_mass(ep):
    return float(sum(ep.m.body_subtreemass[b] for b in ep.carried))


class Probe:
    def __init__(self, ep, task, eps_lo, eps_free, rng=None, noise=True):
        self.ep, self.task = ep, task
        self.eps_lo, self.eps_free = float(eps_lo), float(eps_free)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.noise = bool(noise)
        self.tau = {s: np.zeros(7) for s in CR.SIDES}

        def keep_tau(_ep):                            # keep the torque the robot commanded this step (robot-side quantity)
            self.tau["left"] = ep.d.qfrc_applied[ep.ctl.ld].copy()
            self.tau["right"] = ep.d.qfrc_applied[ep.ctl.rd].copy()
        ep.step_hooks.append(keep_tau)
        m_e = empty_mass(task)
        c_lo, c_hi = prior_contents(task)
        self.M_lo, self.M_hi = m_e + c_lo, m_e + c_hi           # Theta_0 (total carried mass)
        self.m_ff = 0.0
        self.rungs = []
        self.track = dict(rise_mm=0.0, tilt=0.0, spill=0.0)

    def read(self):
        """(load L [kg], worst-case noise bound [kg]) from one control step."""
        ep, m, d = self.ep, self.ep.m, self.ep.d
        mujoco.mj_forward(m, d)
        Fz, nb = 0.0, 0.0
        for s in CR.SIDES:
            dofs = ep.dofs[s]
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, ep.site[s])
            Pz = np.linalg.pinv(np.vstack([jp[:, dofs], jr[:, dofs]]).T)[2]       # row of (J^T)^+ giving F_z
            r = self.tau[s] - d.qfrc_bias[dofs]
            if self.noise:
                r = r + self.rng.uniform(-TAU_NOISE, TAU_NOISE, size=7)
            Fz += float(Pz @ r)
            nb += float(np.abs(Pz).sum()) * TAU_NOISE
        return Fz / G, nb / G

    def _ramp(self, m_to, T):
        ep = self.ep
        n = max(int(round(T / CR.DT)), 1)
        m0 = self.m_ff
        for i in range(n):
            ep.ctl.mass = m0 + (m_to - m0) * (i + 1) / n
            ep._step()
        self.m_ff = m_to

    def rung(self, m_to, t_hold=None):
        """t_hold None -> T_HOLD (the 11-03 ladder; unchanged).  poslift_ff's finish phase passes FF_T_HOLD."""
        ep = self.ep
        self._ramp(m_to, T_RAMP)
        reads, nbs = [], []
        nh = int(round((T_HOLD if t_hold is None else t_hold) / CR.DT))
        for i in range(nh):
            ep._step()
            if i >= nh - N_READ:
                L, nb = self.read()
                reads.append(L)
                nbs.append(nb)
        rise = 1e3 * (float(ep.d.xpos[ep.obj][2]) - ep.z0)
        self.track["rise_mm"] = max(self.track["rise_mm"], rise)
        self.track["tilt"] = max(self.track["tilt"], ep.track["obj_tilt_max"])
        self.track["spill"] = max(self.track["spill"], ep.track["spill_ratio"])
        return float(np.mean(reads)), float(max(nbs)), rise

    def admissible(self, m_to):
        u = rung_torque_u(self.task, m_to, getattr(getattr(self, "ep", None), "world", None))
        over = m_to - self.M_lo
        return (u <= E.U_ADMIT and over <= O_MAX + 1e-9), dict(u=round(u, 4), overshoot=round(over, 4))

    def run(self, M_stop=None):
        """ladder until free / decided / not admissible.  M_stop: refuse once M_lo > M_stop (the heaviest admissible total)."""
        self.ep.ctl.mass = 0.0
        self.ep.run_phases([("hold", 0.3)])
        prev_L, n_flat, why = None, 0, None
        m_next = self.M_lo                                   # first rung: the lightest object Theta_0 allows (overshoot 0)
        while True:
            if M_stop is not None and self.M_lo > M_stop:
                why = "decided_refuse"
                break
            ok, rows = self.admissible(m_next)
            if not ok:
                why = "rung_not_admissible"
                break
            L, nb, rise = self.rung(m_next)
            dm = m_next - (self.rungs[-1]["m_ff"] if self.rungs else 0.0)
            flat = prev_L is not None and (L - prev_L) < FREE_RATIO * dm
            n_flat = n_flat + 1 if flat else 0
            rec = dict(m_ff=round(m_next, 4), L=round(L, 4), noise_bound=round(nb, 4), rise_mm=round(rise, 3), **rows,
                       free=n_flat >= 1)
            if n_flat >= 1:                                 # hanging free: interval read
                e = self.eps_free + nb
                self.M_lo, self.M_hi = max(self.M_lo, L - e), min(self.M_hi, L + e)
            else:                                           # still (partly) on the counter: lower bound only
                self.M_lo = max(self.M_lo, L - self.eps_lo - nb)
            rec["Theta"] = [round(self.M_lo, 4), round(self.M_hi, 4)]
            self.rungs.append(rec)
            prev_L = L
            if n_flat >= 1:
                why = "free"
                break
            m_next = self.m_ff + DM
        return why


class PosLiftProbe(Probe):
    """option A (user 11-09), "lift by position, read while holding": feed-forward ctl.mass = M_lo (current lower bound of the total mass); height ladder:
    both claws move up DZ over T_MOVE, hold T_HOLD_POSLIFT, read L (mean of the last N_READ steps).  Each rung: M_lo <- max(M_lo, L - EPS_LO - nb).  FREE when
    the last N_FREE_CONFIRM dL = L_k - L_{k-1} are all < FREE_TOL in magnitude -> interval [L - EPS_FREE - nb, L + EPS_FREE + nb].  Stops: decided_refuse
    (M_lo > M_stop), rung_not_admissible (static u(M_lo) > U_ADMIT, or the adaptive step below DZ_MIN), z_cap
    (Z_MAX; lower bound only), load_guard (u(read L) > U_ADMIT after a hold; lower bound only).  Decisions use robot-side numbers only; the sim-truth claw
    payload row (ep.track["viol"]) is recorded as `sim_abort` (diagnostic, no stop).  u_read_max = max u(read L).  The claws
    are always moved back to the start height before returning.  Same Probe interface (M_lo, M_hi, m_ff, rungs, track, _ramp, admissible)."""
    method = "poslift"

    def __init__(self, *a, adaptive=True, k_step=None, dz_min=None, **k):
        """step dz_k = min(DZ, H / K_STEP), H = L_admit_max - (L_last + eps_lo + nb); stop when dz_k < dz_min.  The fixed-step probe (adaptive=False) was removed 11-19."""
        if not adaptive:
            raise ValueError("the fixed-step poslift probe (adaptive=False) was removed 11-19")
        super().__init__(*a, **k)
        self.peak_u, self.probe_time_s = 0.0, None
        self.adaptive = True
        self.k_step = poslift_k_step()[0] if k_step is None else float(k_step)       # MEASURED [kg/mm] (CALIB K_STEP)
        self.dz_min = DZ_MIN if dz_min is None else float(dz_min)
        self.summary = None
        self.guard_events, self.sim_abort, self.u_read_max = [], None, 0.0

    def _claw_z(self):
        mujoco.mj_forward(self.ep.m, self.ep.d)
        return float(np.mean([self.ep.d.site_xpos[self.ep.site[s]][2] for s in CR.SIDES]))

    def _ramp_during(self, m_to, T):
        ep = self.ep
        n = max(int(round(T / CR.DT)), 1)
        m0 = ep.ctl.mass
        m_to = m0 if m_to is None else m_to
        for i in range(n):
            ep.ctl.mass = m0 + (m_to - m0) * (i + 1) / n
            ep._step()
        self.m_ff = ep.ctl.mass

    def _move(self, dz, ramp_to=None):
        ep = self.ep
        t = ep.k * CR.DT
        if abs(dz) > 0:
            for s in CR.SIDES:
                ep._add_path(s, t, t + T_MOVE, np.array([0.0, 0.0, dz]))
        self._ramp_during(ramp_to, T_MOVE)

    def run(self, M_stop=None):
        ep = self.ep
        ep.ctl.mass = 0.0
        ep.run_phases([("hold", 0.3)])
        z_rest, k0 = self._claw_z(), ep.k
        self._z_rest = z_rest                               # read by the Stage 0b finish phase (poslift_ff); no effect on poslift
        self.m_ff = 0.0
        zc, idx, prev_L, flat_mm, why, last_nb = 0.0, 0, None, 0.0, None, 0.0
        try:
            while True:
                if M_stop is not None and self.M_lo > M_stop:
                    why = "decided_refuse"
                    break
                ok, rows = self.admissible(self.M_lo)
                if not ok:
                    why = "rung_not_admissible"
                    break
                dz_k, headroom = DZ, None
                if prev_L is not None:    # adaptive step: largest dz whose predicted load stays admissible (robot-side numbers only)
                    headroom = self._headroom(prev_L, last_nb)
                    dz_k = adaptive_dz(headroom, self.k_step)
                    if dz_k < self.dz_min - 1e-12 or self._switch(headroom):
                        self.guard_events.append(dict(kind="pre_check", headroom=round(headroom, 4), dz_k=round(dz_k, 6)))
                        why = self._after_height(prev_L, last_nb, M_stop)     # poslift: "rung_not_admissible" (unchanged); poslift_ff: the force-step finish
                        break
                if zc + dz_k > Z_MAX + 1e-9:
                    why = "z_cap"
                    break
                fz0, ep.track["Fz_max"] = ep.track["Fz_max"], 0.0
                dz_k = dz_k if idx > 0 else 0.0
                self._move(dz_k, ramp_to=self.M_lo)
                zc += dz_k
                reads, nbs, nh = [], [], int(round(T_HOLD_POSLIFT / CR.DT))
                for i in range(nh):
                    ep._step()
                    if i >= nh - N_READ:
                        L, nb = self.read()
                        reads.append(L)
                        nbs.append(nb)
                L, nb = float(np.mean(reads)), float(max(nbs))
                peak_u = ep.track["Fz_max"] / ep.F_cap
                ep.track["Fz_max"] = max(fz0, ep.track["Fz_max"])
                dL = None if prev_L is None else L - prev_L
                rate = None if dL is None else dL / (dz_k * 1e3)               # [kg/mm]
                flat_mm, free = flat_update(flat_mm, dL, dz_k)
                u_read = self._u_read(L)                                      # static u at the READ load (robot-side); claw_guard: per-claw reads
                self.u_read_max = max(self.u_read_max, u_read)
                guard = u_read > E.U_ADMIT
                if guard:                                                     # lower bound only: the claws carry more than the payload row admits
                    free = False
                last_nb = nb
                rise_obj = 1e3 * (float(ep.d.xpos[ep.obj][2]) - ep.z0)
                self.track["rise_mm"] = max(self.track["rise_mm"], rise_obj)
                self.track["tilt"] = max(self.track["tilt"], ep.track["obj_tilt_max"])
                self.track["spill"] = max(self.track["spill"], ep.track["spill_ratio"])
                rec = dict(m_ff=round(self.m_ff, 4), z_cmd_mm=round(1e3 * zc, 3), claw_rise_mm=round(1e3 * (self._claw_z() - z_rest), 3),
                           rise_mm=round(rise_obj, 3), L=round(L, 4), dL=None if dL is None else round(dL, 4), noise_bound=round(nb, 4),
                           peak_u=round(peak_u, 4), u_read=round(u_read, 4), **rows, free=free,
                           dz_mm=round(1e3 * dz_k, 5), rate_kg_per_mm=None if rate is None else round(rate, 4),
                           headroom=None if headroom is None else round(headroom, 4))
                self._rec_extra(rec)
                self.peak_u = max(self.peak_u, peak_u)
                if free:
                    e = self.eps_free + nb
                    self.M_lo, self.M_hi = max(self.M_lo, L - e), min(self.M_hi, L + e)
                else:
                    self.M_lo = max(self.M_lo, L - self.eps_lo - nb)
                rec["Theta"] = [round(self.M_lo, 4), round(self.M_hi, 4)]
                self.rungs.append(rec)
                prev_L = L
                if ep.track["viol"]:                                          # sim-truth DIAGNOSTIC only (never a decision)
                    rec["sim_abort"] = ep.track["viol"]
                    if self.sim_abort is None:
                        self.sim_abort = dict(rung=len(self.rungs) - 1, **ep.track["viol"])
                if guard:
                    self.guard_events.append(dict(kind="load_guard", rung=len(self.rungs) - 1, L=round(L, 4), u_read=round(u_read, 4)))
                    why = "load_guard"
                    break
                if free:
                    why = "free"
                    break
                idx += 1
            self._after_free(why, zc)                                              # A2: the hook of the COM options (no-op here and for weigh_com = prior)
        finally:
            if zc > 0:                                      # back to the start height (ff stays at M_lo <= M in expectation)
                t = ep.k * CR.DT
                for s in CR.SIDES:
                    ep._add_path(s, t, t + T_MOVE, np.array([0.0, 0.0, -zc]))
                self._ramp_during(None, T_MOVE)
                ep.run_phases([("hold", 0.3)])
            self.probe_time_s = round((ep.k - k0) * CR.DT, 3)
            dzs = [r["dz_mm"] for r in self.rungs[1:]]
            self.summary = dict(adaptive=self.adaptive, n_rungs=len(self.rungs), min_dz_mm=min(dzs) if dzs else None, z_used_mm=round(1e3 * zc, 4),
                                probe_time_s=self.probe_time_s, k_step=self.k_step, dz_min_mm=1e3 * self.dz_min)
            self.summary.update(self._summary_extra())
            if pl_overrides():
                self.summary["pl_overrides"] = pl_overrides()          # ASSUMED values / files replaced by env in this process
        return why

    # ---- hooks (Stage 0b, 11-12).  The poslift versions below are the expressions the loop used before (bit-identical).
    def _headroom(self, prev_L, last_nb):
        """load [kg] the next height step may add before the guard row: total load at the worst COM (MODEL l_admit_max) minus read + eps + noise bound."""
        lm = l_admit_max(self.task, world=getattr(getattr(self, "ep", None), "world", None))
        if lm is None:                                       # no admitted load limit: no headroom (the probe stops, rung_not_admissible)
            return _NO_HEADROOM
        return lm - (prev_L + self.eps_lo + last_nb)

    def _switch(self, headroom):
        """poslift: never (the dz < DZ_MIN rule alone stops the height ladder)."""
        return False

    def _after_height(self, prev_L, last_nb, M_stop):
        """what happens when the height ladder stops for headroom.  poslift: stop, lower bound only."""
        return "rung_not_admissible"

    def _u_read(self, L):
        return rung_torque_u(self.task, L, getattr(getattr(self, "ep", None), "world", None))

    def _rec_extra(self, rec):
        pass

    def _after_free(self, why, zc):
        """called once after the height ladder ended with `why`, before the claws go back to the start height (zc = the commanded rise [m]).  poslift: nothing."""
        return None

    def _summary_extra(self):
        return {}


_NO_HEADROOM = -1.0     # kg: headroom reported when l_admit_max / l_tau_admit_max is None (not admitted); any negative value stops the ladder


def _round_or_none(x):
    return None if x is None else round(x, 4)


def adaptive_dz(headroom, k_step, dz_max=None):
    """step [m] whose predicted load rise k_step [kg/mm] * dz stays within `headroom` [kg]: min(DZ, headroom / K_STEP).  May be negative / below DZ_MIN (caller stops)."""
    return min(DZ if dz_max is None else dz_max, headroom / (k_step * 1e3))


def rate_flat(dL, dz):
    """FREE test on the load RATE: |dL| / dz < FREE_TOL / DZ  (identical to |dL| < FREE_TOL at dz = DZ; a smaller step needs a proportionally smaller dL)."""
    return abs(dL) * (DZ / dz) < FREE_TOL


def flat_update(flat_mm, dL, dz):
    """(consecutive flat travel [m], free).  A rung is flat when rate_flat; free needs N_FREE_CONFIRM x DZ of consecutive flat travel (= N_FREE_CONFIRM flat rungs
    at dz = DZ; tiny steps inside the contact slack cannot confirm free -- the false free of the first mixed-step calibration, pot i=0)."""
    flat_mm = flat_mm + dz if (dL is not None and rate_flat(dL, dz)) else 0.0
    return flat_mm, flat_mm >= N_FREE_CONFIRM * DZ - 1e-12


_L_ADMIT = {}


def _settings_key():
    """the settings a cached probe answer depends on: every BIMANUAL_* variable (torque limit, planner, probe method, ...) and the geometry backend."""
    from world_model.v2.backends import base_route as BR
    be = BR.default_backend()
    return (tuple(env_snapshot()), getattr(be, "__name__", repr(be)))


def _wk(world):
    """cache key of the world's hold geometry (None = nominal; inside rest_pose(): its tag) and the settings in force (fallback audit 2026-12-03 F17)."""
    if _REST_OVERRIDE:
        return ("rest_pose", _REST_OVERRIDE[-1][0], _settings_key())
    from world_model.v2.backends.carry import nyu_hold as NH
    return (None if world is None else NH._hold_key(world), _settings_key())


L_ADMIT_WHY = {}          # (fn name, task, world key) -> reason string when l_admit_max / l_tau_admit_max returned None
L_ADMIT_CAP = {}          # same key -> the search cap hi when the None was "u(hi) <= U_ADMIT" (the row PASSES up to hi; it is not a limit); absent when the empty object fails


def _bisect_admit(fn, name, task, lo, hi, world):
    """largest load in [lo, hi] with fn(L) <= U_ADMIT (fn nondecreasing in L).  None, with the reason in L_ADMIT_WHY, when the empty object already fails
    or the search top passes (no limit found below the cap: not admitted)."""
    k = (name, task, _wk(world))
    if fn(lo) > E.U_ADMIT:
        L_ADMIT_WHY[k] = f"{name}: u(empty mass {lo:.4g} kg) > U_ADMIT {E.U_ADMIT}: the empty object is not admitted"
        L_ADMIT_CAP.pop(k, None)
        return None
    if fn(hi) <= E.U_ADMIT:
        L_ADMIT_WHY[k] = f"{name}: u({hi:g} kg, the search cap) <= U_ADMIT {E.U_ADMIT}: no load limit found below the cap, not admitted"
        L_ADMIT_CAP[k] = hi
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if fn(mid) <= E.U_ADMIT else (lo, mid)
    L_ADMIT_WHY.pop(k, None)
    L_ADMIT_CAP.pop(k, None)
    return lo


def l_admit_max(task, hi=30.0, world=None):
    """largest total load L [kg] with rung_torque_u(task, L) <= U_ADMIT (worst COM; bisection, u is nondecreasing in L): MODEL.  Cached per task.
    None (reason in L_ADMIT_WHY[("l_admit_max", task, key)]) when the empty object fails or the cap `hi` passes: the caller treats None as not admitted."""
    k = (task, CR.carry_planner(), _wk(world), _settings_key())      # a value never crosses a setting
    if k not in _L_ADMIT:
        _L_ADMIT[k] = _bisect_admit(lambda L: rung_torque_u(task, L, world), "l_admit_max", task, empty_mass(task), hi, world)
    return _L_ADMIT[k]


def _calib_path():
    return POSLIFT_CALIB


def poslift_k_step():
    """(K_STEP [kg/mm], source).  MEASURED max over still-on-counter rungs of dL/dz (CALIB.json K_STEP).  """
    c = json.loads(pathlib.Path(_calib_path()).read_text())
    if "K_STEP" in c:
        return float(c["K_STEP"]["value"]), "CALIB K_STEP"
    # no silent fallback: the adaptive probe needs a MEASURED K_STEP.
    raise ValueError(f"adaptive poslift probe needs K_STEP in {_calib_path()} (run probe_liftoff calibrate --variant poslift_mixed)")


# ------------------------------------------------------------------------------------------------- Stage 0b (11-12): poslift_ff and claw_guard
def _base_key(task):
    """calibration files are keyed by the probe's base task ("box_behind" -> "box")."""
    from world_model.v2.core import tasks as TK
    return TK.fixed_task(task)


def jump_max(task):
    """(per-task max per-rung load jump of the height ladder [kg], label).  MEASURED, JUMP_FILE (kstep_calib_2026-11-09: n = 20 worlds/task, any dz, noise-free
    reads); max over n, NOT a bound.  A task without an entry uses the pooled max (transfer ASSUMED).  Env PL_JUMP_FILE: read-only override."""
    f = pathlib.Path(os.environ.get("PL_JUMP_FILE") or JUMP_FILE)
    c = json.loads(f.read_text())
    k = _base_key(task)
    if k in c["per_task"]:
        v = c["per_task"][k]
        return float(v["value"]), f"MEASURED {k}: max over n={v['n']} height rungs, {v['n_worlds']} worlds ({f})"
    return float(c["pooled"]["value"]), f"MEASURED pooled max over n={c['pooled']['n']} rungs ({f}); transfer to {task!r} ASSUMED"


def ff_switch(headroom, jump):
    """poslift_ff: leave the height ladder when the next height step's worst-case jump (the MEASURED per-task max, any dz) would breach the guard."""
    return headroom < jump


def ff_precheck(task, L_prev, nb_prev, eps_lo, dm):
    """finish-phase pre-check: (ok, L_pred, u_pred), L_pred = L_prev + dm + eps_lo + nb, ok = u(L_pred) <= U_ADMIT (worst COM, rest pose).
    MODEL behind it (quasi-static, rigid counter contact): while the object rests on the counter its height and so the position loop's force are fixed by the
    contact, so a feed-forward step dm raises the arms' load by dm; once it hangs, the load settles at M whatever the feed-forward.  The ramp transient is
    not covered by the model; the calibration MEASURES it (finish-phase dL - dm)."""
    L_pred = L_prev + dm + eps_lo + nb_prev
    u = rung_torque_u(task, L_pred)
    return u <= E.U_ADMIT, L_pred, u


def ff_flat(dL, dm, ratio=None):
    """finish-phase free test = the 11-03 ladder rule on the commanded step (one rung): the read grows by less than ratio x dm (ratio FF_FREE_RATIO, ASSUMED)."""
    return dL < (FF_FREE_RATIO if ratio is None else ratio) * dm


class PosLiftFFProbe(PosLiftProbe):
    """poslift_ff (Stage 0b, 11-12): hybrid finish.  SIMULATION ONLY.
    Height ladder = poslift (adaptive) unchanged, except that it also leaves the ladder when the headroom is below JUMP (MEASURED per-task max per-rung jump,
    any dz; jump_max) -- the K_STEP x dz model does not describe the per-rung jump (B6).  Then the finish phase: the claws hold their height, the feed-forward
    ramps DM_FINE above its current value (Probe.rung, the 11-03 ladder mechanism; hold FF_T_HOLD) and the load is read.  Per finish rung, in this order:
      decided_refuse      M_lo > M_stop
      rung_not_admissible ff_precheck fails (u(L_prev + DM_FINE + eps_lo + nb) > U_ADMIT), or Probe.admissible(m_ff + DM_FINE) fails (u of the ff itself, O_MAX)
      read                L; flat = L - L_prev < FF_FREE_RATIO x DM_FINE (ff_flat)
      load_guard          u(read L) > U_ADMIT -> lower bound only (as poslift)
      free                interval [L - eps_free - nb, L + eps_free + nb]; otherwise M_lo <- max(M_lo, L - eps_lo - nb) and the next rung
    On leaving, the feed-forward is ramped back to M_lo if above it (poslift's invariant ff = M_lo), then run()'s finally moves the claws down as for poslift.
    The eps must come from this method's own calibration (load_calib(.., "poslift_ff"))."""
    method = "poslift_ff"

    def __init__(self, *a, dm_fine=None, ff_free_ratio=None, ff_t_hold=None, jump=None, **k):
        super().__init__(*a, **k)
        self.dm_fine = DM_FINE if dm_fine is None else float(dm_fine)
        self.ff_free_ratio = FF_FREE_RATIO if ff_free_ratio is None else float(ff_free_ratio)
        self.ff_t_hold = FF_T_HOLD if ff_t_hold is None else float(ff_t_hold)
        self.jump, self.jump_src = jump_max(self.task) if jump is None else (float(jump), "argument")
        self.ff = None                                   # finish-phase record once it started

    def _switch(self, headroom):
        return ff_switch(headroom, self.jump)

    def _after_height(self, prev_L, last_nb, M_stop):
        ep = self.ep
        self.ff = dict(start_rung=len(self.rungs), L0=round(prev_L, 4), m_ff0=round(self.m_ff, 4), M_lo0=round(self.M_lo, 4), n=0, why=None)
        L_prev, nb_prev, why = prev_L, last_nb, None
        while True:
            if M_stop is not None and self.M_lo > M_stop:
                why = "decided_refuse"
                break
            m_next = self.m_ff + self.dm_fine
            ok_u, L_pred, u_pred = ff_precheck(self.task, L_prev, nb_prev, self.eps_lo, self.dm_fine)
            ok_a, rows = self.admissible(m_next)
            if not (ok_u and ok_a):
                self.guard_events.append(dict(kind="ff_pre_check", L_pred=round(L_pred, 4), u_pred=round(u_pred, 4), **rows))
                why = "rung_not_admissible"
                break
            fz0, ep.track["Fz_max"] = ep.track["Fz_max"], 0.0
            L, nb, _ = self.rung(m_next, t_hold=self.ff_t_hold)          # Probe.rung: ramp T_RAMP, hold, mean of the last N_READ reads; tracks rise/tilt/spill
            peak_u = ep.track["Fz_max"] / ep.F_cap
            ep.track["Fz_max"] = max(fz0, ep.track["Fz_max"])
            dL = L - L_prev
            free = ff_flat(dL, self.dm_fine, self.ff_free_ratio)
            u_read = self._u_read(L)
            self.u_read_max = max(self.u_read_max, u_read)
            guard = u_read > E.U_ADMIT
            if guard:
                free = False
            rise_obj = 1e3 * (float(ep.d.xpos[ep.obj][2]) - ep.z0)
            rec = dict(phase="ff", m_ff=round(self.m_ff, 4), dm_cmd=round(self.dm_fine, 4), z_cmd_mm=self.rungs[-1]["z_cmd_mm"] if self.rungs else 0.0,
                       claw_rise_mm=round(1e3 * (self._claw_z() - self._z_rest), 3), rise_mm=round(rise_obj, 3), L=round(L, 4), dL=round(dL, 4),
                       noise_bound=round(nb, 4), peak_u=round(peak_u, 4), u_read=round(u_read, 4), **rows, L_pred=round(L_pred, 4), u_pred=round(u_pred, 4),
                       free=free, dz_mm=0.0)
            self._rec_extra(rec)
            self.peak_u = max(self.peak_u, peak_u)
            if free:
                e = self.eps_free + nb
                self.M_lo, self.M_hi = max(self.M_lo, L - e), min(self.M_hi, L + e)
            else:
                self.M_lo = max(self.M_lo, L - self.eps_lo - nb)
            rec["Theta"] = [round(self.M_lo, 4), round(self.M_hi, 4)]
            self.rungs.append(rec)
            self.ff["n"] += 1
            if ep.track["viol"]:                                          # sim-truth DIAGNOSTIC only (never a decision)
                rec["sim_abort"] = ep.track["viol"]
                if self.sim_abort is None:
                    self.sim_abort = dict(rung=len(self.rungs) - 1, **ep.track["viol"])
            if guard:
                self.guard_events.append(dict(kind="load_guard", rung=len(self.rungs) - 1, L=round(L, 4), u_read=round(u_read, 4)))
                why = "load_guard"
                break
            if free:
                why = "free"
                break
            L_prev, nb_prev = L, nb
        if self.m_ff > self.M_lo:                                         # back to poslift's invariant ff = M_lo before the claws go down
            self._ramp_during(self.M_lo, T_RAMP)
        self.ff["why"] = why
        return why

    def _summary_extra(self):
        return dict(ff=self.ff, dm_fine=self.dm_fine, ff_free_ratio=self.ff_free_ratio, ff_t_hold=self.ff_t_hold, jump=self.jump, jump_src=self.jump_src)


def claw_cap_kg(task, world=None):
    """per-claw vertical load limit [kg] = the static rows' F_cap / g (envelope: NERO payload rating 3 kg MEASURED-spec minus the gripper mass, per arm; MODEL)."""
    return float(_rest_envelope(_base_key(task), world=world).F_cap / G)


def rung_tau_u(task, L, world=None, a=0.0):
    """joint-torque part only of rung_torque_u: worst over the COM set P of max_j |tau_j| / tau_lim_j at the rest pose, total mass L, lever split (MODEL;
    the envelope's tau detail is rounded to 1e-3 Nm).  a (A2, the COM probe motions): the acceleration box [m/s^2] the load is judged at (every corner of +-a per axis, Envelope.accel_corners); 0 = the rung's static row."""
    tk = _base_key(task)
    c = max(L - empty_mass(tk), 0.0)
    env = _rest_envelope(tk, world=world)
    best = 0.0
    for pi in OB.Contents(c, c, interval_spec(tk, *prior_contents(tk)).contents.P).pi_vertices():
        for acc in env.accel_corners(a):
            _, det = env.u("p0", pi, acc, "two_lever")
            best = max(best, max(float(np.max(np.abs(np.asarray(v, float)) / env.tau_lim)) for v in det["tau"].values()))
    return best


_L_TAU = {}


def tau_row_passes_to(task, world=None, hi=30.0):
    """total load [kg] up to which the joint-torque row rung_tau_u passes, for the claw_guard headroom: l_tau_admit_max when it found a limit, the search cap `hi`
    when u(hi) <= U_ADMIT (MODEL: u is nondecreasing in L, so the row passes at every load up to hi; the claw payload row binds first), None when the empty
    object fails the row (not admitted)."""
    lt = l_tau_admit_max(task, hi=hi, world=world)
    if lt is not None:
        return lt
    return L_ADMIT_CAP.get(("l_tau_admit_max", _base_key(task), _wk(world)))


def l_tau_admit_max(task, hi=30.0, world=None):
    """largest total load with rung_tau_u <= U_ADMIT (bisection; MODEL).  Cached.  None (reason in L_ADMIT_WHY) when the empty object fails or the cap
    `hi` passes: the caller treats None as not admitted."""
    tk = _base_key(task)
    k = (tk, _wk(world))
    if k not in _L_TAU:
        _L_TAU[k] = _bisect_admit(lambda L: rung_tau_u(tk, L, world), "l_tau_admit_max", tk, empty_mass(tk), hi, world)
    return _L_TAU[k]


def claw_u(L_sides, cap_kg):
    """per-claw payload utilisation of a read: max over claws of read load / limit (the static payload row applied to the reads, not to a model split)."""
    return max(float(v) for v in L_sides.values()) / cap_kg


def claw_headroom(L_sides, nb_sides, eps_claw, cap_kg):
    """load [kg] the next step may add to the most loaded claw: min over claws of cap - (read + eps_claw + noise bound)."""
    return min(cap_kg - (float(L_sides[s]) + eps_claw + float(nb_sides[s])) for s in L_sides)


def split_position(L_l, L_r, e_l, e_r, width):
    """where the arms' vertical load sits along the claw axis, by the lever rule (MODEL): fraction f = L_l / (L_l + L_r) on the left claw, offset
    (f - 1/2) width [m] from the claw midpoint, + toward the left claw.  Interval from the per-claw error bounds e (exact interval arithmetic; f is
    increasing in L_l and decreasing in L_r).  None where a denominator is not positive.  It is the arms' load split, not the contents COM: equal only when
    hanging free with no internal moment between the claws (the closed chain's split is set by the controller)."""
    tot = L_l + L_r
    if tot <= 0:
        return None
    f = L_l / tot
    d_lo = (L_l - e_l) + (L_r + e_r)
    d_hi = (L_l + e_l) + (L_r - e_r)
    f_lo = (L_l - e_l) / d_lo if d_lo > 0 else None
    f_hi = (L_l + e_l) / d_hi if d_hi > 0 else None
    off = lambda x: None if x is None else round((min(max(x, 0.0), 1.0) - 0.5) * width, 5)
    return dict(frac_left=round(f, 4), offset_m=off(f), offset_lo_m=off(f_lo), offset_hi_m=off(f_hi), width_m=round(width, 5))


def claw_load_truth(ep, s):
    """SIM TRUTH (diagnostic, never a decision input): vertical load [kg] arm s carries = its weld force on the object + every contact force between a geom
    of arm s (any body named "<s>_arm...") and a geom of any carried body (object, lid, contents, cups).
    Call it ONLY on the efc_force of a physics substep (a step hook, as carry._check does): after an mj_forward at the control DT (Probe.read) the soft weld's
    force is recomputed with the larger timestep and comes out too low (11-12 pot check, calibration world 0, hanging free: welds 1.25 kg of M = 1.686 kg,
    object z-acceleration -1.9 m/s^2 in that forward pass)."""
    m, d = ep.m, ep.d
    i = ep.weld_id[s]
    fz = 0.0
    if d.eq_active[i]:
        sel = (d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == i)
        if sel.any():
            f = np.zeros(d.nefc)
            f[sel] = d.efc_force[sel]
            res = np.zeros(m.nv)
            mujoco.mj_mulJacTVec(m, d, res, f)
            da = m.jnt_dofadr[m.body_jntadr[ep.obj]]
            fz += float(res[da + 2])
    side_g = {g for g in ep.arm_g if (m.body(m.geom_bodyid[g]).name or "").startswith(s)}
    cf = np.zeros(6)
    for k, c in enumerate(d.contact[:d.ncon]):
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in side_g and int(m.geom_bodyid[g2]) in ep.carried:
            sg = 1.0
        elif g2 in side_g and int(m.geom_bodyid[g1]) in ep.carried:
            sg = -1.0
        else:
            continue
        mujoco.mj_contactForce(m, d, k, cf)
        fz += sg * float((c.frame.reshape(3, 3).T @ cf[:3])[2])
    return fz / G


def claw_calib_file(task=None):
    """the claw_guard CALIB.json read for `task`: env PL_CLAW_CALIB (read-only override, reported by pl_overrides), else the first file of RS.PROBE_CALIB_CLAW_GUARD_EXTRA whose own
    top-level `per_task` names `task`, else the 2026-12-14 file.  A task is never mapped onto another task's calibration: a file serves only the tasks it measured."""
    if os.environ.get("PL_CLAW_CALIB"):
        return pathlib.Path(os.environ["PL_CLAW_CALIB"])
    if task is not None:
        for f in RS.PROBE_CALIB_CLAW_GUARD_EXTRA:
            if str(task) in _calib_tasks(f):
                return pathlib.Path(f)
    return NEW_CALIB["claw_guard"]


_CALIB_TASKS: dict = {}


class CalibFileError(ValueError):
    """a claw_guard calibration file exists but cannot be read or parsed (corrupt JSON, permission, per_task not an object).  A named refusal: it never reads as "this file serves no task"
    (which would silently route the task to another file's calibration)."""


def _calib_tasks(f):
    """the task names a calibration file measured (its top-level per_task keys).  A file that does not exist serves no task (documented in core/results.py: its tasks are then refused by claw_guard's
    fail-closed lookup); a file that exists but is unreadable or corrupt raises CalibFileError naming it.  Cached by (path, mtime_ns, size): a rewritten file is read again."""
    f = str(f)
    try:
        st = os.stat(f)
    except FileNotFoundError:
        return frozenset()
    except OSError as e:
        raise CalibFileError(f"claw_guard calibration file {f} cannot be read ({e!r}); refused, not treated as serving no task") from e
    key = (f, st.st_mtime_ns, st.st_size)
    if key not in _CALIB_TASKS:
        try:
            pt = json.loads(pathlib.Path(f).read_text()).get("per_task") or {}
            if not isinstance(pt, dict):
                raise ValueError(f"per_task is a {type(pt).__name__}, not an object")
            _CALIB_TASKS[key] = frozenset(pt)
        except (OSError, ValueError, AttributeError) as e:
            raise CalibFileError(f"claw_guard calibration file {f} is unreadable or corrupt ({e!r}); refused, not treated as serving no task") from e
    return _CALIB_TASKS[key]


def _claw_calib_file(task=None):
    return claw_calib_file(task)


def _claw_entry(c, task, f):
    """{EPS_CLAW, K_STEP_CLAW: (value, source)} of `task` in the loaded claw_guard CALIB dict `c`, or None.  A per-task entry (CLAW.per_task[task]) is used as is.
    A file written before per-task values (CLAW has only pooled values) counts for the tasks it was calibrated on (its top-level per_task keys, n > 0):
    the pooled max over those tasks includes `task`.  Nothing else counts: no transfer to a task that was not calibrated."""
    cl = c.get("CLAW") or {}
    pt = (cl.get("per_task") or {}).get(task)
    if pt is not None:
        src, ent = f"MEASURED {f} per_task[{task}]", pt
    elif "per_task" not in cl and (c.get("per_task") or {}).get(task, {}).get("n", 0) > 0:
        src, ent = f"MEASURED {f} pooled max over the calibrated tasks {sorted(c['per_task'])} (includes {task})", cl
    else:
        return None
    if not all(k in ent and ent[k] for k in ("EPS_CLAW", "K_STEP_CLAW")):
        return None
    return {k: (float(ent[k]["value"]), f"{src} n={ent[k].get('n')}") for k in ("EPS_CLAW", "K_STEP_CLAW")}


def _claw_calib(task):
    """MEASURED per-claw values {EPS_CLAW, K_STEP_CLAW: (value, source)} of the claw_guard calibration for `task`.  Fails closed: no file, or no entry for
    the task, raises ValueError naming the task and the file (no pooled / eps_lo / total-K_STEP stand-in).  Env PL_CLAW_CALIB: read-only file override."""
    tk = _base_key(task)                                     # a base task is probed on its fixed-base task's world ("box_behind" -> "box"): same object, same hidden parameters
    f = claw_calib_file(tk)
    if not f.exists():
        raise ValueError(f"claw_guard: calibration file {f} is missing; task {task!r} is refused (run probe_run calibrate --method claw_guard)")
    ent = _claw_entry(json.loads(f.read_text()), tk, f)
    if ent is None:
        raise ValueError(f"claw_guard: task {task!r} (calibrated as {tk!r}) has no EPS_CLAW / K_STEP_CLAW in the calibration file {f}; refused "
                         f"(calibrate it: probe_run calibrate --method claw_guard --tasks {tk})")
    return ent


COM_EPS_LEVER = "EPS_LEVER_N"                                     # [N] MEASURED (probe_run calibrate): max |lever model at the true COM - true claw load| at the probe pose; the claw rows add it to the lever model
COM_EPS_KEYS = ("EPS_COM_LAT", "EPS_COM_FORE")                    # the horizontal COM residuals every non-prior option needs (m, MEASURED, probe_run calibrate)
COM_EPS_Z = dict(xy_tilt="EPS_COM_Z_TILT", xy_accel="EPS_COM_Z_ACCEL")


def com_calib_need(opt):
    """the CALIB "COM" keys a weigh_com option reads (prior: none)."""
    if opt == "prior":
        return ()
    return COM_EPS_KEYS + (COM_EPS_LEVER,) + tuple(COM_EPS_Z[o] for o in ("xy_tilt", "xy_accel") if o == opt or opt == "all")


def com_calib_missing(task, opt):
    """None when the calibration holds every key the option reads; else the NAMED reason (string) why the option cannot be used.  Checked BEFORE the ladder runs (the caller falls back to `prior` and records it)."""
    need = com_calib_need(opt)
    if not need:
        return None
    try:
        _com_calib(task, need)
    except ValueError as e:
        return f"weigh_com {opt!r} not usable: {e}"
    return None


def _com_calib(task, need=COM_EPS_KEYS):
    """MEASURED model residuals {key: (value [m], source)} of the wrench COM estimate for `task` (CALIB "COM".per_task[task]: max over the calibration worlds of |noise-free estimate - sim truth|, probe_com module doc 2).
    Fails closed: no file, no COM entry or a missing key raises ValueError naming the file and the key (no stand-in value)."""
    tk = _base_key(task)
    f = claw_calib_file(tk)                                  # merge 2026-12-17: the task's own calibration file (claw_calib_file, as _claw_calib), never another task's
    if not f.exists():
        raise ValueError(f"weigh_com: calibration file {f} is missing")
    ent = (((json.loads(f.read_text()).get("COM") or {}).get("per_task")) or {}).get(tk)
    miss = [k for k in need if not ent or not ent.get(k)]
    if miss:
        raise ValueError(f"weigh_com: task {task!r} (calibrated as {tk!r}) has no {miss} in the COM section of {f}; refused (calibrate it: probe_run calibrate --method claw_guard --tasks {tk})")
    return {k: (float(ent[k]["value"]), f"MEASURED {f} COM.per_task[{tk}] n={ent[k].get('n')}") for k in need}


def calib_step_k_claw():
    """K_STEP_CLAW [kg/mm] that sizes the height step of a CALIBRATION run only (the run measures the real value; a probe of a task never uses this).
    The pooled value of the calibration file (MEASURED, max over every calibrated task) - set PL_CLAW_CALIB to use another file."""
    c = json.loads(_claw_calib_file().read_text())
    return float(c["CLAW"]["K_STEP_CLAW"]["value"])


class ClawGuardProbe(PosLiftProbe):
    """claw_guard (Stage 0b, 11-12): the poslift height ladder, with the guard and headroom on each claw's own read load against that claw's limit
    (claw_cap_kg, the static rows' F_cap) instead of the total load at the worst COM (rung_torque_u over the whole COM set).  SIMULATION ONLY.
      read      per claw s: L_s = e_z . (J_s^T)^+ (tau_cmd,s - bias_s) / g (the two terms Probe.read sums; same noise draws), noise bound nb_s (MODEL of ASSUMED TAU_NOISE)
      guard     u_read = max(max_s L_s / cap, u_tau(L)) > U_ADMIT -> load_guard (u_tau = joint-torque rows at the worst COM, kept from today's row)
      headroom  min(min_s cap - (L_s + EPS_CLAW + nb_s), l_tau_admit_max - (L + eps_lo + nb)); step dz = min(DZ, headroom / K_STEP_CLAW); stop when dz < DZ_MIN
      admissible (top of each rung) after the first read: max_s (L_s + EPS_CLAW + nb_s) / cap and u_tau(M_lo) <= U_ADMIT, overshoot <= O_MAX; before it: today's row
    EPS_CLAW: the claw_guard CALIB's MEASURED per-claw read residual of this task; 0 when eps_lo = 0 (calibration).
    K_STEP_CLAW: MEASURED per-claw max dL_s/dz of this task (claw_guard CALIB).  A task without an entry raises ValueError (no stand-in).
    Per rung (rec["claw"]) and in the summary: the per-claw reads, noise bounds, sim-truth per-claw loads (claw_wrench; DIAGNOSTIC, never a decision input)
    and split_position (the arms' load position along the claw axis + its interval).  The checker does not use the split yet."""
    method = "claw_guard"

    def __init__(self, *a, eps_claw=None, k_step_claw=None, weigh_com=None, frame=None, **k):
        """weigh_com (A2): the contents-COM option (core/config.WEIGH_COM_OPTIONS); None = config().weigh_com.  "prior" changes nothing in the probe (the reads of the wrench are kept, no motion, no
        extra hold).  frame = dict(yaw_c, yaw_hw, e_hw, o_z, c_e_z) of probe_com (module doc 3): the crate yaw the wrench axes are rotated by (the PLANNED crate yaw; 0 = world axes), its half-width,
        the crate-pose half-widths (x, y; object axes), the claw midpoint height above the box bottom, the empty crate's COM height and the crate's outer size (lx, ly, lz; the tilt clearance); defaults:
        0, 0, (0, 0), the world's grasp_z, the nominal crate, the world's box_outer."""
        super().__init__(*a, **k)
        self.weigh_com = config().weigh_com if weigh_com is None else str(weigh_com)
        if self.weigh_com not in PC.OPTIONS + ("all",) + (("calib",) if self.eps_lo == 0.0 else ()):       # "all" (runs/weigh_com_ab.py only, not a config value): every option's box from ONE probe run       # "calib": a calibration run (eps_lo = 0) measures every COM estimator (xy, tilt, accel) against the sim truth
            raise ValueError(f"probe weigh_com {self.weigh_com!r} not in {PC.OPTIONS}")
        self.frame_in = dict(frame or {})
        self.com, self._wbuf, self._last_wrench, self._rung_reads, self._free_sides, self._com_box, self._opt_boxes = None, [], None, [], None, None, {}
        if self.eps_lo != 0.0 and self.weigh_com != "prior":                 # a missing COM calibration refuses BEFORE the ladder (the run driver falls back to prior; a direct caller gets the named error)
            miss = com_calib_missing(self.task, self.weigh_com)
            if miss:
                raise ValueError(miss)
        calibrating = self.eps_lo == 0.0
        cal = None if (eps_claw is not None and k_step_claw is not None) or (calibrating and k_step_claw is not None) else _claw_calib(self.task)   # raises: no entry
        if eps_claw is not None:
            self.eps_claw, self.eps_claw_src = float(eps_claw), "argument"
        elif calibrating:
            self.eps_claw, self.eps_claw_src = 0.0, "0 (eps_lo = 0: calibration run)"
        else:
            self.eps_claw, self.eps_claw_src = cal["EPS_CLAW"]
        if k_step_claw is not None:
            self.k_step, self.k_step_src = float(k_step_claw), "argument"
        else:
            self.k_step, self.k_step_src = cal["K_STEP_CLAW"]
        self.cap_kg = claw_cap_kg(self.task, getattr(getattr(self, "ep", None), "world", None))
        self._buf, self._last_sides, self._last_u, self._last_h = [], None, None, None
        self._truth_now = {s: 0.0 for s in CR.SIDES}

        def keep_truth(_ep):                          # sim truth from the substep's own constraint forces (diagnostic; see claw_load_truth)
            self._truth_now = {s: claw_load_truth(_ep, s) for s in CR.SIDES}
        self.ep.step_hooks.append(keep_truth)

    def read(self):
        """Probe.read with the per-claw terms kept (same rng draws, same summation order -> the same total); + sim-truth per-claw loads (diagnostic)."""
        ep, m, d = self.ep, self.ep.m, self.ep.d
        mujoco.mj_forward(m, d)
        Fz, nb, parts, wr = 0.0, 0.0, {}, {}
        for s in CR.SIDES:
            dofs = ep.dofs[s]
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, ep.site[s])
            Pinv = np.linalg.pinv(np.vstack([jp[:, dofs], jr[:, dofs]]).T)       # (6, 7): wrench [F; M] at the TCP site from joint torques (A2: the whole matrix is kept; row 2 = the old Pz)
            Pz = Pinv[2]
            r = self.tau[s] - d.qfrc_bias[dofs]
            r = self._read_torque(s, dofs, r)
            if self.noise:
                r = r + self.rng.uniform(-TAU_NOISE, TAU_NOISE, size=7)
            f, b = float(Pz @ r), float(np.abs(Pz).sum()) * TAU_NOISE
            Fz += f
            nb += b
            parts[s] = (f / G, b / G)
            wr[s] = dict(w=Pinv @ r, b=np.abs(Pinv).sum(1) * TAU_NOISE, p=d.site_xpos[ep.site[s]].copy())
        self._buf.append((parts, dict(self._truth_now)))
        self._wbuf.append(wr)
        return Fz / G, nb / G

    def _read_torque(self, s, dofs, r):
        """the joint torque the wrench read uses: tau - bias as is, and inside an acceleration window (self._inertial) also minus the arm's own inertial torque M_aa(q) qdd (MODEL: the arm's own 7x7
        joint-space inertia block, qdd = the encoder velocity change of the step; coupling to the base, lift and the other arm left out)."""
        if not getattr(self, "_inertial", False):
            return r
        m, d = self.ep.m, self.ep.d
        Mf = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, Mf, d.qM)
        return r - Mf[np.ix_(dofs, dofs)] @ self._qacc[s]

    def _consume(self):
        buf, self._buf = self._buf, []
        wbuf, self._wbuf = self._wbuf, []
        if not buf:
            return self._last_sides
        self._last_wrench = [dict(w=np.mean([x[s]["w"] for x in wbuf], 0), b=np.max([x[s]["b"] for x in wbuf], 0), p=np.mean([x[s]["p"] for x in wbuf], 0)) for s in CR.SIDES]
        self._last_sides = dict(L={s: float(np.mean([p[s][0] for p, _ in buf])) for s in CR.SIDES},
                                nb={s: float(max(p[s][1] for p, _ in buf)) for s in CR.SIDES},
                                truth={s: float(np.mean([t[s] for _, t in buf])) for s in CR.SIDES})
        return self._last_sides

    def _u_read(self, L):
        sd = self._consume()
        u_c, u_t = claw_u(sd["L"], self.cap_kg), rung_tau_u(self.task, L, getattr(getattr(self, "ep", None), "world", None))
        self._last_u = (u_c, u_t)
        return max(u_c, u_t)

    def _headroom(self, prev_L, last_nb):
        sd = self._last_sides
        h_c = claw_headroom(sd["L"], sd["nb"], self.eps_claw, self.cap_kg)
        lt = tau_row_passes_to(self.task, getattr(getattr(self, "ep", None), "world", None))
        h_t = _NO_HEADROOM if lt is None else lt - (prev_L + self.eps_lo + last_nb)
        self._last_h = (h_c, h_t)
        return min(h_c, h_t)

    def admissible(self, m_to):
        if self._last_sides is None:
            return super().admissible(m_to)                  # before the first read: today's row (worst COM)
        sd = self._last_sides
        u_c = max((sd["L"][s] + self.eps_claw + sd["nb"][s]) / self.cap_kg for s in CR.SIDES)
        u_t = rung_tau_u(self.task, m_to, getattr(getattr(self, "ep", None), "world", None))
        over = m_to - self.M_lo
        u = max(u_c, u_t)
        return (u <= E.U_ADMIT and over <= O_MAX + 1e-9), dict(u=round(u, 4), overshoot=round(over, 4), u_claw=round(u_c, 4), u_tau=round(u_t, 4))

    def _width(self):
        mujoco.mj_forward(self.ep.m, self.ep.d)
        pl, pr = (self.ep.d.site_xpos[self.ep.site[s]].copy() for s in ("left", "right"))
        return pl, pr

    def _split(self, sd):
        pl, pr = self._width()
        e = {s: self.eps_claw + sd["nb"][s] for s in CR.SIDES}
        return split_position(sd["L"]["left"], sd["L"]["right"], e["left"], e["right"], float(np.linalg.norm(pl - pr)))

    def _rec_extra(self, rec):
        sd = self._last_sides
        if sd is None:
            return
        self._rung_reads.append(dict(claws=self._last_wrench, free=bool(rec.get("free")), sides={k: dict(v) for k, v in sd.items() if k in ("L", "nb", "truth")}, rung=len(self.rungs)))
        rec["claw"] = dict(L={s: round(v, 4) for s, v in sd["L"].items()}, nb={s: round(v, 4) for s, v in sd["nb"].items()},
                           truth={s: round(v, 4) for s, v in sd["truth"].items()},
                           u_claw=None if self._last_u is None else round(self._last_u[0], 4), u_tau=None if self._last_u is None else round(self._last_u[1], 4),
                           headroom_claw=None if self._last_h is None else round(self._last_h[0], 4),
                           headroom_tau=None if self._last_h is None else round(self._last_h[1], 4), split=self._split(sd))

    def _com_truth_offset(self):
        """sim-truth offset [m] of the carried bodies' COM from the claw midpoint along the claw axis (+ toward left).  DIAGNOSTIC only."""
        ep, d = self.ep, self.ep.d
        ms = np.array([ep.m.body_mass[b] for b in ep.carried])
        com = (ms[:, None] * np.array([d.xipos[b] for b in ep.carried])).sum(0) / ms.sum()
        pl, pr = self._width()
        ax = (pl - pr) / np.linalg.norm(pl - pr)
        return round(float(np.dot(com - 0.5 * (pl + pr), ax)), 5)

    # ---- A2: where the contents' weight sits (probe_com), from the reads of the free rung
    def _frame(self):
        """the frame of probe_com module doc 3: the caller's frame= (the PLAN and measured geometry: hpp_carry.com_frame) over zero defaults.  o_z (claw height above the box bottom), c_e_z (empty crate
        COM height) and box_outer have NO default from the sim world in a run (review 12-15: sim truth is no decision input): a missing one is NaN / None and the height step is skipped.  A calibration
        run (eps_lo = 0) takes them from its own sim world, which is the geometry it measures against."""
        fr = dict(yaw_c=0.0, yaw_hw=0.0, e_hw=(0.0, 0.0), e_hz=0.0, o_z=float("nan"), c_e_z=float("nan"), box_outer=None)
        if self.eps_lo == 0.0:
            w = getattr(self.ep, "world", None)
            try:
                fr["c_e_z"] = float(interval_spec(self.task, *prior_contents(self.task), world=w if getattr(w, "box_outer", None) is not None else None).empty_com[2])
            except (ValueError, NotImplementedError):
                pass
            fr["o_z"] = float(getattr(w, "grasp_z", float("nan")))
            fr["box_outer"] = None if getattr(w, "box_outer", None) is None else tuple(float(v) for v in w.box_outer)
        fr.update(self.frame_in)
        return fr

    def _com_eps(self, need=COM_EPS_KEYS):
        """{key: (value, source)}; a calibration run (eps_lo = 0) measures them: 0."""
        if self.eps_lo == 0.0:
            return {k: (0.0, "0 (eps_lo = 0: calibration run)") for k in need}
        return _com_calib(self.task, need)

    def _free_reads(self):
        return [r for r in self._rung_reads if r["free"] and r["claws"] is not None]

    def _hold_read(self, hold_s=T_EXTRA_HOLD):
        """hold `hold_s`, read the last N_READ steps: -> dict(claws=mean wrench per claw, sides=dict(L, nb) per claw [kg]).  Does not touch the ladder's rung records."""
        ep = self.ep
        nh = int(round(hold_s / CR.DT))
        self._buf, self._wbuf = [], []
        for i in range(nh):
            ep._step()
            if i >= nh - N_READ:
                self.read()
        sd = self._consume()
        return dict(claws=self._last_wrench, sides={k: dict(v) for k, v in sd.items() if k in ("L", "nb", "truth")})

    def _extra_free_reads(self):
        """xy_rungs: N_EXTRA_FREE more free holds at the free rung's pose (the load is the admitted one), each read as a rung; the claws do not move."""
        for _ in range(N_EXTRA_FREE):
            r = self._hold_read()
            self._rung_reads.append(dict(claws=r["claws"], free=True, sides=r["sides"], rung=len(self.rungs), extra=True))

    def _xy_option(self, reads, fr, eps, M_iv, m_e):
        """the xy estimate of the contents COM from the free reads `reads` (probe_com doc 1-4): -> dict(ok, tots, xi, yi, cxy, reason).  No state is changed."""
        tots = [PC.total_com(r["claws"], fr["yaw_c"], eps["EPS_COM_LAT"][0], eps["EPS_COM_FORE"][0], yaw_hw=fr["yaw_hw"]) for r in reads]
        if any(t is None for t in tots):
            return dict(ok=False, tots=tots, reason="a read has no positive vertical force (Fz - bound <= 0)")
        xi, yi = PC.intersect([t["x_iv"] for t in tots]), PC.intersect([t["y_iv"] for t in tots])
        if xi is None or yi is None:
            return dict(ok=False, tots=tots, reason="the intervals of the free reads do not intersect: the noise or residual model does not hold; no measurement is used")
        cxy = PC.contents_xy(dict(x_iv=xi, y_iv=yi), M_iv, m_e, tuple(fr["e_hw"]))
        if cxy is None:
            return dict(ok=False, tots=tots, xi=xi, yi=yi, reason=f"the lower mass bound {M_iv[0]:.4f} kg is not above the empty crate {m_e:.4f} kg: the contents mass may be 0, no COM box")
        return dict(ok=True, tots=tots, xi=xi, yi=yi, cxy=cxy)

    def _after_free(self, why, zc):
        """A2 (weigh_com != prior): after the ladder ended FREE, the COM set from the wrench statics of the free read(s) (xy: the last free rung; xy_rungs: it and N_EXTRA_FREE more free holds, intervals
        intersected).  xy_tilt / xy_accel add the height from a probe motion (run AFTER the xy estimate, with the claws back at the hanging pose when it ends).  Not free (the object rests on the counter:
        no statics) or the mass interval reaching the empty crate: no COM box (the admission keeps the whole interior).  self.com = the record, self.measured() the object for the admission.
        weigh_com "all" (runs/weigh_com_ab.py): ONE probe run records every option's box (xy, xy_rungs, xy_tilt, xy_accel: self._opt_boxes, measured_for(name)); the primary record / box is xy."""
        self.com, self._opt_boxes = None, {}
        opt = self.weigh_com
        if opt == "prior":
            return
        rec = dict(method=opt, box=None, tags=dict(
            statics="MODEL probe_com module doc 1 (object hanging free, vertical gravity); sampled over the reads of this run, not a proof",
            noise=f"MODEL of ASSUMED TAU_NOISE +-{TAU_NOISE} Nm per joint, worst case propagated",
            residual="MEASURED EPS_COM_* (calibration, max over n, not a bound)", empty="ASSUMED box empty mass and COM (core/tasks.py, objects.boxed), symmetric crate: empty COM xy = 0",
            no_slide="ASSUMED: the contents do not slide during the carry",
            motions=f"ASSUMED tilt <= {PC.TILT_MAX_DEG} deg, acceleration <= {PC.ACC_MAX} m/s^2 (user-listed 2026-12-14); T_TILT {T_TILT} s, T_ACC {T_ACC} s, clearance margin {PC.CLEAR_MARGIN_M} m, tilt >= {PC.TILT_MIN_DEG} deg"))
        self.com = rec
        if why != "free":
            rec["reason"] = f"the ladder ended with {why!r}, not free: the object rests (partly) on the counter, the arms' wrench is not the object's weight"
            return
        reads = self._free_reads()
        if not reads:
            rec["reason"] = "no free rung with a wrench read"
            return
        sides_last = reads[-1]["sides"]
        eps = self._com_eps()
        fr = self._frame()
        reads_pre = list(reads)
        if opt in ("xy_rungs", "all"):
            self._extra_free_reads()
        reads_post = self._free_reads()
        rec["eps"] = {k: dict(value=v[0], src=v[1]) for k, v in eps.items()}
        rec["frame"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in fr.items()}
        M_iv = (float(self.M_lo), float(self.M_hi))
        m_e = empty_mass(self.task)
        rec["M_iv"], rec["m_empty"] = list(M_iv), m_e
        primary = self._xy_option(reads_post if opt == "xy_rungs" else reads_pre, fr, eps, M_iv, m_e)       # the option's own xy estimate ("all": the xy option's)
        rec["n_reads"] = len(reads_post if opt == "xy_rungs" else reads_pre)
        tots = [t for t in primary["tots"] if t is not None]
        if tots:
            rec["point_world"] = [round(float(v), 6) for v in tots[-1]["point_world"]]
            rec["sim_truth_diag"] = self._com_truth_diag(reads[-1]["claws"], tots[-1]["point_world"])
            if self.eps_lo == 0.0:                                                                  # calibration only: the lever-model residual of the claw loads at the probe pose (sim truth, diagnostic)
                rec["lever"] = self._lever_residual(sides_last)
        if not primary["ok"]:
            rec["reason"] = primary["reason"]
            return
        xi, yi = primary["xi"], primary["yi"]
        rec["total_com_iv"] = dict(x=[round(v, 6) for v in xi], y=[round(v, 6) for v in yi])
        rec["noise_halfwidth_m"] = dict(x=round(float(np.mean([0.5 * (t["x_noise_iv"][1] - t["x_noise_iv"][0]) for t in tots])), 6), y=round(float(np.mean([0.5 * (t["y_noise_iv"][1] - t["y_noise_iv"][0]) for t in tots])), 6))
        self._free_sides = sides_last                              # the claw loads the motions are admitted on: set only now, after the COM step succeeded (review 6)
        z_by = {}
        if opt in ("xy_tilt", "xy_accel", "calib", "all"):
            try:
                h = rec["height"] = self._height(opt, zc, fr) if np.isfinite(fr["o_z"]) and np.isfinite(fr["c_e_z"]) else dict(status="skipped", z_total_iv=None, reason="no planned claw height o_z / empty-crate COM height c_e_z in the frame (no sim-truth default in a run)")
            except Exception as e:                                       # noqa: BLE001 -- the xy box stays valid (no height information); the failure is recorded, never hidden
                import traceback
                h = rec["height"] = dict(error=repr(e), tb=traceback.format_exc()[-800:], z_total_iv=None)
            for kind, key in (("tilt", "xy_tilt"), ("accel", "xy_accel")):
                zt = (h.get("z_by_kind") or {}).get(kind)
                z_by[key] = None if zt is None else PC.contents_z(tuple(zt), fr["o_z"], M_iv, m_e, fr["c_e_z"], float(fr.get("e_hz", 0.0)))
            if opt in ("xy_tilt", "xy_accel"):
                h["z_contents_iv"] = None if z_by.get(opt) is None else [round(v, 6) for v in z_by[opt]]
        box_of = lambda cxy, z_iv: PC.com_box(cxy[0], cxy[1], z_iv)
        xy_pre = primary if opt != "xy_rungs" else self._xy_option(reads_pre, fr, eps, M_iv, m_e)
        boxes = {}
        if opt == "all":
            xy_post = self._xy_option(reads_post, fr, eps, M_iv, m_e)
            boxes["xy"] = box_of(xy_pre["cxy"], None)
            boxes["xy_rungs"] = box_of(xy_post["cxy"], None) if xy_post["ok"] else None
            for key in ("xy_tilt", "xy_accel"):
                boxes[key] = box_of(xy_pre["cxy"], z_by.get(key))
            rec["options"] = {k: None if b is None else dict(box=[[None if not np.isfinite(v) else round(float(v), 6) for v in bb] for bb in b], widths_m=[None if not np.isfinite(v) else round(float(v), 6) for v in PC.widths(b)])
                              for k, b in boxes.items()}
            if not xy_post["ok"]:
                rec["options_reason"] = dict(xy_rungs=xy_post["reason"])
            box = boxes["xy"]
            cxy, z_iv = xy_pre["cxy"], None
        else:
            cxy = primary["cxy"]
            z_iv = z_by.get(opt)
            box = box_of(cxy, z_iv)
            boxes[opt if opt != "calib" else "xy"] = box
        rec["contents_iv"] = dict(x=[round(v, 6) for v in cxy[0]], y=[round(v, 6) for v in cxy[1]], z=None if z_iv is None else [round(v, 6) for v in z_iv])
        rec["box"] = [[None if not np.isfinite(v) else round(v, 6) for v in b] for b in box]
        rec["widths_m"] = [None if not np.isfinite(v) else round(v, 6) for v in PC.widths(box)]
        self._com_box = box
        self._opt_boxes = {k: b for k, b in boxes.items() if b is not None}

    def _lever_residual(self, sides):
        """SIM TRUTH, calibration only: the checker's lever model of the per-claw static load [N] at the TRUE contents COM (the rest envelope the rungs use, path p0, a = 0) minus the true claw load at the last
        free rung: dict(model_N, truth_N, resid_N = max over the claws of |model - truth|).  The claw rows add the max over the calibration worlds (EPS_LEVER_N) to the lever model on the measured COM set."""
        ep = self.ep
        bc = ep.m.body("contents").id
        R = ep.d.xmat[ep.obj].reshape(3, 3)
        c = R.T @ (ep.d.xipos[bc] - ep.d.xpos[ep.obj])
        mc = float(ep.m.body_mass[bc])
        env = _rest_envelope(self.task, world=getattr(ep, "world", None))
        _, det = env.u("p0", np.r_[mc, mc * c], np.zeros(3), "two_lever")
        model = {s: float(det["Fz"][s]) for s in CR.SIDES}
        truth = {s: float(sides["truth"][s]) * G for s in CR.SIDES}
        return dict(model_N=model, truth_N=truth, resid_N=round(max(abs(model[s] - truth[s]) for s in CR.SIDES), 4),
                    note="diagnostic: sim truth (the true contents COM and claw loads), never a decision input")

    def _com_truth_diag(self, claws, point_world):
        """SIM TRUTH (diagnostic, never a decision input): the total COM of the carried bodies minus the claw midpoint of the read, world axes, in the claw axes (lat = + toward the left claw, fore), and the
        error of the wrench point estimate (world x, y) in those axes.  Called at the end of the free hold (nothing has moved since the read)."""
        ep = self.ep
        mujoco.mj_forward(ep.m, ep.d)
        ms = np.array([ep.m.body_mass[b] for b in ep.carried])
        com = (ms[:, None] * np.array([ep.d.xipos[b] for b in ep.carried])).sum(0) / ms.sum()
        d = com - PC.midpoint(claws)
        a, f = PC.axes(claws[0]["p"], claws[1]["p"])
        err = np.array([point_world[0] - d[0], point_world[1] - d[1], 0.0])
        return dict(total_world=[round(float(v), 6) for v in d], lat=round(float(a @ d), 6), fore=round(float(f @ d), 6), err_lat=round(float(a @ err), 6), err_fore=round(float(f @ err), 6),
                    note="diagnostic: sim truth, never a decision input")

    # ---- the height probe motions (probe_com module doc 5, 6)
    def _q_cmd(self):
        """the commanded joint vectors of both arms now (the end of the last registered path, else the start pose)."""
        ep = self.ep
        return {s: np.asarray(ep.paths[s][-1][2][-1] if ep.paths[s] else ep.q0[s], float).copy() for s in CR.SIDES}

    def _pose_envelope(self, qs, R_w, fr):
        """Envelope of the rest envelope's object / arms at ANOTHER pose (key "m"): the arms at joint vectors `qs` (the end of a probe motion, from the registered path), the carried body rotated by the world
        rotation R_w about the claw midpoint (identity for a translation).  MODEL: the arm model frame = the world frame rotated about z by the base yaw psi (read off the claw axis of the rest envelope vs the
        sim's TCP sites, encoders); o = the midpoint of the model TCPs minus R_a (0, 0, o_z); R0 = R_a R0_rest.  Returns the Envelope (copy of the rest one: same limits, spec, sides)."""
        import copy
        from world_model.v2.backends import hpp_static as HS
        from world_model.v2.backends import payload_envelope as PE
        env0 = _rest_envelope(self.task, world=getattr(getattr(self, "ep", None), "world", None))
        cap = dict(PE.caps()["pot"], q={"m": {s: [float(v) for v in qs[s]] for s in CR.SIDES}}, sides=list(CR.SIDES), planner="hpp")
        arms = E.Arms(cap, model=HS._arm_model())
        va = env0.arms.terms[("p0", "left")]["p"] - env0.arms.terms[("p0", "right")]["p"]
        mujoco.mj_forward(self.ep.m, self.ep.d)
        vw = self.ep.d.site_xpos[self.ep.site["left"]] - self.ep.d.site_xpos[self.ep.site["right"]]
        psi = float(np.arctan2(vw[1], vw[0]) - np.arctan2(va[1], va[0]))
        Rz = lambda t: np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
        R_a = Rz(-psi) @ np.asarray(R_w, float) @ Rz(psi)
        mid = 0.5 * (arms.terms[("m", "left")]["p"] + arms.terms[("m", "right")]["p"])
        env = copy.copy(env0)
        env.arms = arms
        env.R0 = R_a @ env0.R0
        env.c0 = env.R0 @ env0.spec.empty_com
        env.o0 = mid - R_a @ np.array([0.0, 0.0, float(fr["o_z"])])
        env.offsets = {"m": np.zeros(3)}
        env.psi_arm_world = psi
        return env

    def _motion_ok(self, env, a_box, kind):
        """the motion's own admission, BEFORE it runs, at the pose it ends in (review 3): the joint-torque and claw rows of the lever model (Envelope.worst, mode two_lever, with the load shift between the
        claws and the MEASURED EPS_LEVER_N) at the heaviest mass of the CURRENT interval (M_hi) on the prior COM set, on the acceleration box a_box (every corner of +-a_box per axis), at the pose `env`
        (the end of the smoothstep path, where the displacement / tilt is largest; poses in between are not judged: sampled), AND the claws' measured static load (read + EPS_CLAW + noise bound)
        x (1 + a_box / g) against the per-claw limit; both <= U_ADMIT.  -> (ok, dict)."""
        sd = self._free_sides
        c = max(self.M_hi - empty_mass(self.task), 0.0)
        P = interval_spec(self.task, *prior_contents(self.task)).contents.P
        eps = self._com_eps((COM_EPS_LEVER,))[COM_EPS_LEVER][0]
        cont = OB.Contents(c, c, P, {}, OB.Measured(eps_lever_N=float(eps)))
        u_m, det = env.worst(cont, ["m"], a_box, "two_lever")
        u_c = max((sd["L"][s] + self.eps_claw + sd["nb"][s]) for s in CR.SIDES) * (1.0 + a_box / G) / self.cap_kg
        u = max(float(u_m), u_c)
        return bool(u <= E.U_ADMIT), dict(kind=kind, a_box=round(float(a_box), 4), u=round(u, 4), u_model_at_pose=round(float(u_m), 4), u_claw_read=round(u_c, 4), eps_lever_N=eps)

    def _drop_paths(self, n_path_log):
        """take back the path just registered on both arms (a motion that was not admitted / is not reachable)."""
        for s in CR.SIDES:
            self.ep.paths[s].pop()
        del self.ep.path_log[n_path_log:]

    def _com_z_truth(self, claws):
        """SIM TRUTH (diagnostic): total COM height minus the claw midpoint height [m] now."""
        ep = self.ep
        mujoco.mj_forward(ep.m, ep.d)
        ms = np.array([ep.m.body_mass[b] for b in ep.carried])
        z = float((ms * np.array([ep.d.xipos[b][2] for b in ep.carried])).sum() / ms.sum())
        return z - float(PC.midpoint(claws)[2])

    def _height(self, opt, zc, fr):
        """the probe motion(s) of the option (xy_tilt: tilts about the world x and y axes; xy_accel: accelerations along x and y; calib / all: both, each kind recorded alone), each admitted first (_motion_ok);
        the box hangs free at the ladder's pose and returns to it.  -> dict(tilt=..., accel=..., z_by_kind = {kind: the intersection of the kind's axes' intervals of the TOTAL COM height above the claw
        midpoint, or None}, z_total_iv = the selected option's (xy_tilt: tilt, xy_accel: accel; calib / all: None), gate_failed = the kinds whose motion did not return / overshot: that kind gives no height)."""
        self._zc_now, self._extra_lift = float(zc), 0.0
        out, ivs = {}, {}
        try:
            for kind, keys, fn in (("tilt", ("xy_tilt", "calib", "all"), self._tilt_height), ("accel", ("xy_accel", "calib", "all"), self._accel_height)):
                if opt not in keys:
                    continue
                ez = self._com_eps((COM_EPS_Z[{"tilt": "xy_tilt", "accel": "xy_accel"}[kind]],))
                eps_z = list(ez.values())[0]
                per = {ax: fn(ax, fr, eps_z[0]) for ax in ("x", "y")}
                errs = [m["err_z_m"] for m in per.values() if m.get("err_z_m") is not None]
                out[kind] = dict(per, eps_z=dict(value=eps_z[0], src=eps_z[1]), **({} if not errs else dict(err_z_m=max(errs, key=abs))))
                ivs[kind] = [m["z_total_iv"] for m in per.values() if m.get("z_total_iv") is not None]
        finally:
            if self._extra_lift > 0.0:                                              # the lift for the tilt clearance: back to the ladder's height (run() lowers by zc only)
                self._move(-self._extra_lift)
                self._extra_lift = 0.0
        bad = [f"{k}/{ax}: {m.get('status')}" for k, d in out.items() if isinstance(d, dict) for ax, m in d.items() if isinstance(m, dict) and m.get("status") in ("no_return", "overshoot")]
        bad_kinds = {b.split("/")[0] for b in bad}
        if bad:                                                                     # a motion that did not return / overshot: that kind gives no height, the box falls back to the xy set (review 4)
            out["gate_failed"] = bad
        z_by = {}
        for kind, iv in ivs.items():
            z = None if (kind in bad_kinds or not iv) else PC.intersect([tuple(v) for v in iv])
            if iv and z is None and kind not in bad_kinds:
                out["note"] = "the height intervals of the motions do not intersect: no height used"
            z_by[kind] = None if z is None else [round(float(v), 6) for v in z]
        out["z_by_kind"] = z_by
        sel = {"xy_tilt": "tilt", "xy_accel": "accel"}.get(opt)
        out["z_total_iv"] = None if sel is None else z_by.get(sel)
        return out

    def _add_motion(self, kind, T, delta=None, tilt=None):
        """register the motion's path on both arms from now (nothing steps yet) -> (ok, qs_end, n_log0): ok False when the IK left the path unreachable (track path_unreachable rose)."""
        ep = self.ep
        n_log0, unreach0 = len(ep.path_log), ep.track.get("path_unreachable", 0)
        t = ep.k * CR.DT
        for s in CR.SIDES:
            ep._add_path(s, t, t + T, delta, tilt=tilt)
        return ep.track.get("path_unreachable", 0) == unreach0, self._q_cmd(), n_log0

    def _tilt_height(self, axis, fr, eps_z):
        """tilt the carried body by theta about the world `axis` through the claw midpoint O (both claws rotate rigidly about O), read, tilt back.  theta = the largest of at most TILT_MAX_DEG that keeps the lowest
        box corner above the support (probe_com.tilt_limit: the UPPER crate size, the planned yaw +- its half-width, the crate-pose half-widths, the crate z half-width, an existing pitch of PITCH_BOUND_DEG;
        extra lift up to Z_MAX if that is needed); < TILT_MIN_DEG, no admission at the tilted pose, or an unreachable path: not run.  The duration T_TILT is stretched until the linear acceleration of the
        farthest box point (6 theta / T^2 + (1.5 theta / T)^2) r stays <= A_CMD.  After the tilt back the claw midpoint and TCP frames must be within RETURN_TOL_MM / RETURN_TOL_DEG of the start, else the
        read is not used (status no_return)."""
        ep = self.ep
        rec = dict(axis=axis, status="skipped")
        box = fr.get("box_outer")
        if box is None or not np.isfinite(fr["o_z"]):
            rec["reason"] = "no crate size / claw height for the clearance check (the plan's geometry)"
            return rec
        psi, yhw = float(fr["yaw_c"]), float(fr.get("yaw_hw", 0.0))
        hw = max(fr["e_hw"]) if fr["e_hw"] else 0.0
        e_hz = float(fr.get("e_hz", 0.0))
        lx, ly = 0.5 * float(box[0]), 0.5 * float(box[1])
        sn, cs = abs(np.sin(psi)) + yhw, abs(np.cos(psi)) + yhw                      # |sin|, |cos| of the yaw anywhere in +-yaw_hw (MODEL: |d sin| <= |d psi|)
        corner = (lx * sn + ly * cs) if axis == "x" else (lx * cs + ly * sn)
        corner += hw
        rise = self._claw_z() - self._z_rest - e_hz                                  # the crate-pose z half-width: the box bottom may be that much lower than the plan says
        th = PC.tilt_limit(rise, corner, PC.TILT_MAX_DEG, z_c=fr["o_z"], pitch_deg=PITCH_BOUND_DEG)
        if th < PC.TILT_MAX_DEG - 1e-9:                                              # lift further (within the probe's own hard cap Z_MAX) so that the full tilt fits
            th_full = np.radians(PC.TILT_MAX_DEG + PITCH_BOUND_DEG)
            need = fr["o_z"] * (1.0 - np.cos(th_full)) + corner * np.sin(th_full) + PC.CLEAR_MARGIN_M - rise
            extra = float(min(max(need, 0.0), Z_MAX - self._zc_now))
            if extra > 1e-6:
                self._move(extra)
                self._zc_now += extra
                self._extra_lift += extra
                rise = self._claw_z() - self._z_rest - e_hz
                th = PC.tilt_limit(rise, corner, PC.TILT_MAX_DEG, z_c=fr["o_z"], pitch_deg=PITCH_BOUND_DEG)
        rec.update(rise_mm=round(1e3 * rise, 3), corner_m=round(float(corner), 4), theta_deg=round(th, 4), pitch_bound_deg=PITCH_BOUND_DEG)
        if th < PC.TILT_MIN_DEG:
            rec["reason"] = f"the clearance leaves {th:.2f} deg < {PC.TILT_MIN_DEG} deg"
            return rec
        theta = np.radians(th)
        r_far = float(np.sqrt(lx ** 2 + ly ** 2 + max(fr["o_z"], float(box[2]) - fr["o_z"]) ** 2))             # farthest box point from the pivot (claw midpoint): half diagonal and the larger vertical extent
        T = T_TILT
        while (6.0 * theta / T ** 2 + (1.5 * theta / T) ** 2) * r_far > A_CMD:
            T *= 1.15
        a_lin = (6.0 * theta / T ** 2 + (1.5 * theta / T) ** 2) * r_far
        base = self._hold_read()
        O = PC.midpoint(base["claws"])
        truth_z = self._com_z_truth(base["claws"])
        ax = np.array([1.0, 0.0, 0.0]) if axis == "x" else np.array([0.0, 1.0, 0.0])
        R_base, mid0 = self._tcp_R(), self._mid()
        ok_path, qs, n0 = self._add_motion("tilt", T, tilt=(ax, theta, O))
        K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
        R_w = np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
        env = self._pose_envelope(qs, R_w, fr) if ok_path else None
        ok, row = (False, dict(reason="path unreachable")) if env is None else self._motion_ok(env, a_lin, "tilt")
        row.update(T_s=round(T, 3), a_lin_peak=round(float(a_lin), 4), r_far_m=round(r_far, 4))
        rec["admission"] = row
        if not ok:
            self._drop_paths(n0)
            rec["reason"] = "the tilted pose is unreachable" if not ok_path else "the motion's rows do not pass at the tilted pose on the current interval"
            return rec
        for sgn in (1.0, -1.0):
            if sgn < 0:
                t = ep.k * CR.DT
                for s in CR.SIDES:
                    ep._add_path(s, t, t + T, tilt=(ax, -theta, O))
            for _ in range(int(round((T + (0.0 if sgn > 0 else T_SETTLE)) / CR.DT))):          # the way back is followed by a settle
                ep._step()
            if sgn > 0:
                tilted = self._hold_read()
                th_meas = self._tilt_angle(R_base, self._tcp_R(), ax)                       # the tilt actually reached, from the encoders (forward kinematics of both TCP frames)
        rec["theta_cmd_deg"], rec["theta_meas_deg"] = round(float(th), 4), round(float(np.degrees(th_meas)), 4)
        iv = PC.height_tilt(base, tilted, th_meas, axis, eps_z)
        pt = PC.height_tilt(base, tilted, th_meas, axis, 0.0, point=True)                  # diagnostic only: the same reads, noise bound removed
        rec["return_mm"] = round(1e3 * float(np.linalg.norm(self._mid() - mid0)), 3)
        rec["return_deg"] = round(float(np.degrees(abs(self._tilt_angle(R_base, self._tcp_R(), ax)))), 3)
        rec.update(status="ok", z_total_iv=None if iv is None else [round(float(v), 6) for v in iv], sim_truth_z_m=round(truth_z, 6))
        if pt is not None:
            rec["err_z_m"] = round(float(0.5 * (pt[0] + pt[1]) - truth_z), 6)               # diagnostic: the noise-free estimate minus the sim truth (the model error the CALIB EPS_COM_Z_TILT measures)
        if rec["return_mm"] > RETURN_TOL_MM or rec["return_deg"] > RETURN_TOL_DEG:
            rec.update(status="no_return", z_total_iv=None, reason=f"the claws did not return: {rec['return_mm']} mm / {rec['return_deg']} deg > {RETURN_TOL_MM} mm / {RETURN_TOL_DEG} deg")
        return rec

    def _mid(self):
        """claw midpoint (world) from the encoders (forward kinematics)."""
        mujoco.mj_forward(self.ep.m, self.ep.d)
        return np.mean([self.ep.d.site_xpos[self.ep.site[s]] for s in CR.SIDES], axis=0)

    def _tcp_R(self):
        mujoco.mj_forward(self.ep.m, self.ep.d)
        return [self.ep.d.site_xmat[self.ep.site[s]].reshape(3, 3).copy() for s in CR.SIDES]

    @staticmethod
    def _tilt_angle(R0, R1, ax):
        """signed rotation [rad] about the unit world axis `ax` between two sets of TCP frames (mean over the claws; MODEL: a rigid tilt about `ax`, so each relative rotation is a rotation about it)."""
        th = []
        for a, b in zip(R0, R1):
            Rr = b @ a.T
            ang = float(np.arccos(np.clip(0.5 * (np.trace(Rr) - 1.0), -1.0, 1.0)))
            v = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
            th.append(ang * (1.0 if float(v @ ax) >= 0 else -1.0))
        return float(np.mean(th))

    def _accel_height(self, axis, fr, eps_z):
        """translate both claws along the world `axis` by D = A_CMD T_ACC^2 / 6 over T_ACC (smoothstep: commanded peak acceleration A_CMD = ACC_MAX / (1 + ACC_OVERSHOOT), + at the start, - at the end), read the
        first and the last N_READ steps (mean acceleration of the claw midpoint from the encoders, the arm's own inertial torque removed), return.  Not run when the crate would touch the support during the move
        (the corner drop of an existing pitch of PITCH_BOUND_DEG on the planned geometry), when the end pose is unreachable or its rows (judged AT the displaced pose) do not pass.  The read is voided
        when the measured peak acceleration of the midpoint exceeds ACC_MAX (overshoot), and the height is dropped when the claws do not return within RETURN_TOL_MM."""
        ep = self.ep
        rec = dict(axis=axis, status="skipped", a_peak_cmd=round(A_CMD, 4))
        box = fr.get("box_outer")
        if box is None or not np.isfinite(fr["o_z"]):
            rec["reason"] = "no crate size / claw height for the clearance check (the plan's geometry)"
            return rec
        lx, ly = 0.5 * float(box[0]), 0.5 * float(box[1])
        p = np.radians(PITCH_BOUND_DEG)
        drop = fr["o_z"] * (1.0 - np.cos(p)) + (float(np.hypot(lx, ly)) + (max(fr["e_hw"]) if fr["e_hw"] else 0.0) + 0.0) * np.sin(p)
        rise = self._claw_z() - self._z_rest - float(fr.get("e_hz", 0.0))
        rec.update(rise_mm=round(1e3 * rise, 3), pitch_drop_mm=round(1e3 * float(drop), 3))
        if rise - PC.CLEAR_MARGIN_M < drop:
            rec["reason"] = "the box may touch the support during the move (existing pitch bound)"
            return rec
        D = A_CMD * T_ACC ** 2 / 6.0
        e = np.array([1.0, 0.0, 0.0]) if axis == "x" else np.array([0.0, 1.0, 0.0])
        base = self._hold_read()
        truth_z = self._com_z_truth(base["claws"])
        mid0 = self._mid()
        ok_path, qs, n0 = self._add_motion("accel", T_ACC, delta=D * e)
        env = self._pose_envelope(qs, np.eye(3), fr) if ok_path else None
        ok, row = (False, dict(reason="path unreachable")) if env is None else self._motion_ok(env, PC.ACC_MAX, "accel")
        rec["admission"] = row
        if not ok:
            self._drop_paths(n0)
            rec["reason"] = "the displaced pose is unreachable" if not ok_path else "the motion's rows do not pass at the displaced pose on the current interval"
            return rec
        n = int(round(T_ACC / CR.DT))
        qv = lambda: {s: ep.d.qvel[ep.dofs[s]].copy() for s in CR.SIDES}
        prev, wins, ia = qv(), [], 0 if axis == "x" else 1
        mids_all = []
        self._buf, self._wbuf, self._inertial = [], [], True
        try:
            for i in range(n):
                ep._step()
                now = qv()
                self._qacc = {s: (now[s] - prev[s]) / CR.DT for s in CR.SIDES}
                prev = now
                mids_all.append(np.mean([ep.d.site_xpos[ep.site[s]][ia] for s in CR.SIDES]))
                if i < N_READ or i >= n - N_READ:
                    self.read()
                if i == N_READ - 1 or i == n - 1:
                    mids = np.array([np.mean([w[s]["p"] for s in CR.SIDES], axis=0) for w in self._wbuf])
                    a_win = float(np.mean((mids[2:, ia] - 2.0 * mids[1:-1, ia] + mids[:-2, ia]) / CR.DT ** 2))
                    self._consume()
                    wins.append(dict(claws=self._last_wrench, a=a_win))
        finally:
            self._inertial = False
        ma = np.asarray(mids_all)
        a_peak = float(np.max(np.abs(ma[2:] - 2.0 * ma[1:-1] + ma[:-2])) / CR.DT ** 2)               # measured peak acceleration of the claw midpoint along the axis (encoders)
        t = ep.k * CR.DT
        for s in CR.SIDES:
            ep._add_path(s, t, t + T_ACC, -D * e)
        for _ in range(n + int(round(T_SETTLE / CR.DT))):               # back, then the settle
            ep._step()
        iv = PC.height_accel(wins[0], wins[1], axis, eps_z)
        pt = PC.height_accel(wins[0], wins[1], axis, 0.0, point=True)                     # diagnostic only: the noise bound removed
        rec["return_mm"] = round(1e3 * float(np.linalg.norm(self._mid() - mid0)), 3)
        rec.update(status="ok", D_m=round(D, 4), a_plus=round(wins[0]["a"], 4), a_minus=round(wins[1]["a"], 4), a_peak_meas=round(a_peak, 4), z_total_iv=None if iv is None else [round(float(v), 6) for v in iv],
                   sim_truth_z_m=round(truth_z, 6))
        if pt is not None:
            rec["err_z_m"] = round(float(0.5 * (pt[0] + pt[1]) - truth_z), 6)
        if a_peak > PC.ACC_MAX:
            rec.update(status="overshoot", z_total_iv=None, reason=f"the measured peak acceleration {a_peak:.3f} m/s^2 exceeds ACC_MAX {PC.ACC_MAX}: the read is not used")
        elif rec["return_mm"] > RETURN_TOL_MM:
            rec.update(status="no_return", z_total_iv=None, reason=f"the claws did not return: {rec['return_mm']} mm > {RETURN_TOL_MM} mm")
        return rec

    def measured_for(self, name):
        """objects.Measured of ONE option's box from a weigh_com = "all" run (runs/weigh_com_ab.py); "prior" -> None; an option with no box (not free, no measurement, ...) -> None.  eps_lever_N as in measured()."""
        if name == "prior" or self.com is None or name not in getattr(self, "_opt_boxes", {}):
            return None
        eps, src = self._com_eps((COM_EPS_LEVER,))[COM_EPS_LEVER]
        return OB.Measured(com_box=self._opt_boxes[name], eps_lever_N=float(eps), record=dict(self.com, option=name, eps_lever_N=dict(value=eps, src=src)))

    def measured(self):
        """objects.Measured for the admission, or None (weigh_com = prior, the ladder did not end free, or the COM step gave no box).  eps_lever_N = MEASURED EPS_LEVER_N (CALIB "COM"): the claw rows
        use the lever model on the measured COM box plus this per-claw load; the probe's own per-claw read is NOT used by the rows (review 12-15: the carry's load split need not equal the probe's)."""
        if self.weigh_com == "prior" or self.com is None or self._com_box is None:
            return None
        eps, src = self._com_eps((COM_EPS_LEVER,))[COM_EPS_LEVER]
        self.com["eps_lever_N"] = dict(value=eps, src=src)
        return OB.Measured(com_box=self._com_box, eps_lever_N=float(eps), record=self.com)

    def _summary_extra(self):
        last = self.rungs[-1].get("claw") if self.rungs else None
        out = dict(claw=dict(cap_kg=round(self.cap_kg, 4), eps_claw=self.eps_claw, eps_claw_src=self.eps_claw_src, k_step=self.k_step,
                             k_step_src=getattr(self, "k_step_src", None), l_tau_admit_max=_round_or_none(tau_row_passes_to(self.task, getattr(getattr(self, "ep", None), "world", None))),
                             split_last=None if last is None else last["split"], split_last_free=bool(self.rungs and self.rungs[-1]["free"]),
                             com_truth_offset_m=self._com_truth_offset()))
        if self.com is not None:                                 # A2: only when weigh_com != prior (the prior summary is unchanged)
            out["com"] = self.com
        return out


def _new_method_assumptions(method):
    a = _method_assumptions("poslift")
    a["probe_method"] = method
    a["U_ADMIT"] = f"{E.U_ADMIT} MODEL (rated limits, USER 11-09)"
    if method == "poslift_ff":
        try:
            j = {t: jump_max(t)[0] for t in ("box", "tray6", "pot")}
        except Exception as e:                       # noqa: BLE001 -- report, do not invent
            j = f"unavailable ({e})"
        a.update(JUMP=f"MEASURED per-task max per-rung height-ladder jump {j} kg ({JUMP_FILE}); max over n=20 worlds/task, not a bound; switch to the finish when headroom < JUMP",
                 DM_FINE=f"{DM_FINE} kg ASSUMED (proposal 11-12, needs user approval): finish-phase feed-forward step",
                 FF_FREE_RATIO=f"{FF_FREE_RATIO} ASSUMED (needs approval): finish-phase free test dL < ratio x DM_FINE (11-03 ladder rule, FREE_RATIO reused)",
                 FF_T_HOLD=f"{FF_T_HOLD} s ASSUMED (needs approval): hold per finish rung (= poslift hold, reused)",
                 T_RAMP=f"{T_RAMP} s design (Probe.rung)", O_MAX=f"{O_MAX} kg ASSUMED (11-03 ladder, Probe.admissible)",
                 ff_precheck="MODEL quasi-static: a feed-forward step dm adds <= dm to the arms' load while the object rests on the counter; ramp transient MEASURED in calibration only")
    elif method == "claw_guard":
        f = _claw_calib_file()
        per, files = {}, {str(f)}
        for t in sorted(TK.TASKS):                       # each task in the file it is read from (claw_calib_file(t): its own file for box_shelf)
            ft = claw_calib_file(t)
            e = _claw_entry(json.loads(ft.read_text()), t, ft) if ft.exists() else None
            if e is not None:
                per[t] = e
                files.add(str(ft))
        a.update(claw_cap="MODEL: per-claw F_cap / g of the static rows ((3 kg NERO payload rating, MEASURED-spec) - gripper mass)",
                 claw_calib_file=str(f) if len(files) == 1 else sorted(files),
                 EPS_CLAW=({t: f"{e['EPS_CLAW'][0]} kg {e['EPS_CLAW'][1]}" for t, e in per.items()} or f"no entry in {f}: every task is refused"),
                 K_STEP_CLAW=({t: f"{e['K_STEP_CLAW'][0]} kg/mm {e['K_STEP_CLAW'][1]}" for t, e in per.items()} or f"no entry in {f}: every task is refused"),
                 tasks_without_entry="refused (ValueError); no pooled, eps_lo or total-K_STEP stand-in",
                 torque_rows="MODEL: joint-torque rows kept at the worst COM (rung_tau_u)",
                 split="MODEL lever rule on the per-claw reads; interval from EPS_CLAW + per-claw noise bound (ASSUMED TAU_NOISE); the arms' load split, not the COM")
    else:
        raise ValueError(f"_new_method_assumptions: no assumptions text for method {method!r}")
    return a


def make_probe(ep, task, eps_lo, eps_free, rng=None, noise=True, method=None, adaptive=True, **extra):
    """the one place a Probe is built.  method None -> PROBE_METHOD (env BIMANUAL_PROBE, default "claw_guard" since 11-13).  method="ladder" (programmatic only, not in METHODS) returns the module's
    `Probe` (looked up now, so probe_liftoff, which patches P.Probe, and probe_al keep working)."""
    method = PROBE_METHOD if method is None else method
    if method not in METHODS + _PROGRAMMATIC:
        raise ValueError(f"probe method {method!r} not in {METHODS}")
    cls = {"poslift": PosLiftProbe, "poslift_ff": PosLiftFFProbe, "claw_guard": ClawGuardProbe}.get(method) or Probe
    pr = cls(ep, task, eps_lo, eps_free, rng=rng, noise=noise, **(dict(adaptive=adaptive) if method != "ladder" else {}), **extra)
    pr.method = method
    return pr


def method_of(pr):
    return getattr(pr, "method", "ladder")


def default_calib(method=None, task=None):
    """CALIB.json of the method's eps (the eps must match the method): poslift -> the repo copy; ladder -> the 11-03 file; poslift_ff / claw_guard ->
    NEW_CALIB (claw_guard: RS.PROBE_CALIB_CLAW_GUARD; with `task` that has its own file, claw_calib_file(task): box_shelf)."""
    m = PROBE_METHOD if method is None else method
    if m == "poslift":
        return str(POSLIFT_CALIB)
    if m == "claw_guard" and task is not None:
        return str(claw_calib_file(_base_key(task)))
    return str(NEW_CALIB[m]) if m in NEW_CALIB else LADDER_CALIB


def _k_step_note():
    try:
        k, src = poslift_k_step()
    except ValueError as e:                    # a CALIB without K_STEP: say so, do not invent a value
        return f"not in CALIB ({e}); adaptive step unavailable"
    return f"MEASURED {k:.4g} kg/mm, {src} (adaptive step dz = min(DZ, H/K_STEP))"


def method_assumptions(method=None):
    a = _method_assumptions(method)
    ov = pl_overrides()
    if ov:
        a["PL_env_overrides"] = f"{ov}: ASSUMED values / files replaced by env in this process (the values above are the overridden ones)"
    return a


def _method_assumptions(method=None):
    method = PROBE_METHOD if method is None else method
    if method in ("poslift_ff", "claw_guard"):
        return _new_method_assumptions(method)
    if method == "poslift":
        return dict(probe_method="poslift", DZ=f"{DZ} m ASSUMED, USER-approved 11-09", Z_MAX=f"{Z_MAX} m ASSUMED, USER-approved 11-09",
                    FREE_TOL=f"{FREE_TOL} kg ASSUMED, USER-approved 11-09", T_HOLD=f"{T_HOLD_POSLIFT} s ASSUMED, USER-approved 11-09",
                    N_FREE_CONFIRM=f"{N_FREE_CONFIRM} ASSUMED, USER-approved 11-09", T_MOVE=f"{T_MOVE} s design",
                    TAU_NOISE=f"+-{TAU_NOISE} Nm/joint ASSUMED uniform", tracker="carry.LeverCtl (FL-MPC, pre-11-07)",
                    DZ_MIN=f"{DZ_MIN} m ASSUMED, USER-approved 11-09", K_STEP=_k_step_note(),
                    free_test="rate |dL|/dz < FREE_TOL/DZ",
                    guard="u(read L) > U_ADMIT (1.0 MODEL: rated limits, USER 11-09)")
    return dict(probe_method="ladder", DM=f"{DM} kg ASSUMED", O_MAX=f"{O_MAX} kg ASSUMED", FREE_RATIO=f"{FREE_RATIO} ASSUMED",
                TAU_NOISE=f"+-{TAU_NOISE} Nm/joint ASSUMED uniform", tracker="carry.LeverCtl (FL-MPC, pre-11-07)")


def set_method(method):
    """the probe method of this process (runs/probe_run.py --method); probe.py stays the only writer of PROBE_METHOD."""
    global PROBE_METHOD
    PROBE_METHOD = method


def load_calib(path, method):
    """CALIB.json of the probe method `method` (its eps must match the method).  Asserts the file's "method" field; the 11-03 ladder file predates the
    field (no "method" key) and is accepted for "ladder" only.  Returns the whole dict."""
    c = json.loads(pathlib.Path(path).read_text())
    got = c.get("method", "ladder" if "method" not in c and "variant" not in c else None)
    assert got == method, f"{path}: CALIB method {got!r} != probe method {method!r} (eps must match the method)"
    return c


# ------------------------------------------------------------------------------------------------- jobs
def _seed(kind, task, i):
    return int(np.random.SeedSequence([{"calib": 11, "e2e": 22, "onepoke": 33}[kind], CC.TASK_ID[task], i]).generate_state(1)[0])


def _world(task, seed):
    return CC.sample_world(task, TK.prior_box(task), np.random.default_rng(seed))


def _episode(world, wp=None):
    return CR.CarryEpisode(world, m_hat=0.0, fric_comp=True, weld_solref=CC.WELD_STIFF, wp=wp)


ASSUMPTIONS = dict(probe_method="ladder (see method_assumptions() for the active method)", DM=f"{DM} kg ASSUMED push step", O_MAX=f"{O_MAX} kg ASSUMED max push above the lower bound",
                   FREE_RATIO=f"{FREE_RATIO} ASSUMED free test (one rung)", TAU_NOISE=f"+-{TAU_NOISE} Nm/joint ASSUMED uniform",
                   grasp="ASSUMED rigid weld (user 11-01), stiff solref (0.004, 1)", controller="LeverCtl + FRIC_COMP (ASSUMED gains)",
                   rows="arm-side static rows (user 11-02 pm), U_ADMIT 1.0 MODEL (rated limits, USER 11-09)", worlds="uniform on the full prior per task")
