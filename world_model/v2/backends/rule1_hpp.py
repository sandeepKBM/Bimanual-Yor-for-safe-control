"""backends/rule1_hpp.py -- which recoveries of an HPP carry plan pass the Rule 1 rows, at every branch point (USER 2026-12-17: "like a service", an opt-in tool that gives
ground truth on which recoveries are possible; it chooses nothing and arms nothing).  SIMULATION ONLY.  Entry: runs/recovery_truth (the CLI) -> evaluate().

Candidates are the proposer's recovery skills (proposer/schema.RECOVERY_SKILLS) per carry part, each with the RecoveryGoal of planners/hpp_recovery.skill_goal (None for the stop-only
skills hold / let_go).  EVERY candidate is evaluated at EVERY branch point of its part (checks/rule1.branch_times: 0.25 s grid + the part end).

One recovery = the path-clock stop (controllers/path_clock.stop_from, the executor's own clock, from the branch point at clock rate 1), then the planner's recovery path
(recover(part, s_end, goal) -> plan_recovery summary: end, pieces (part, s0, s1), a_recovery; no pieces for a stop-only skill).  Rows (each torque row exact under MODEL at each key,
sampled over the keys; theta = its hull), split in two groups:
  motion   stop             torque at a = sqrt 2 * a_plan over the keys from the branch to the stop end (MODEL: the crate's world axis is held to a_plan by the clock stop, so a
                            robot-frame axis sees at most sqrt 2 * a_plan)
           stop_ratio       max over the stop of |rdot y_d + r^2 y_dd| / lim_a (lim_a_t on a tube part) <= 1 + ratio_tol
           hold_after_stop  torque at a = 0 at the stop-end key
           retrace/advance  torque at a = a_recovery over the keys the pieces walk (MODEL: each piece is hpp_plan.retime_slice of the part's own spline, crate axis limit a_recovery / sqrt 2)
           collision        the plan's timed recheck (hpp_planner.recheck) is ok for every part the stop and the pieces walk; MISSING without a record (re-timing changes only s(t), the
                            curve is the same; sampled by the recheck's own samples)
  landing  set_down:start   S = support row at the start dest on the start support; R_K = hpp_static.admit of the whole plan on theta (depth 1)
           set_down:goal    S = support row at hpp_static.end_point on the goal support; R_K = zero remaining moves
           hold / let_go    refuted (USER 11-17: safe = resting on a support; a crate held in the arms, or let go in place, is not)
A candidate is POSSIBLE at a branch point when both groups pass; its verdict over the part is the worst over the branch points.  Guarantee: capped at "sampled" (branch grid, keys).

Keys.  Static keys = hpp_static.path_samples (the solution's waypoint rows, N_PER_PART per part); motion keys = every motion_key_s of planned time on the timed spline (USER 2026-12-06)
plus each branch key and each stop-end key.  The static keys and the plan admission are the objects hpp_static.admit uses (gate: u at the static keys equals its u_nom).

Not covered (NOT_COVERED, in every result's assumptions): configurations between samples; triggers between branch grid points; base acceleration / tip rows during the stop (H7);
tracking error; the clock rate at the branch is 1 (the base alignment gate and the tube factor are not modelled); the base stop monitors (tube exit, clearance) that end a drive
early; the claw vs the held crate; load sag / tilt under a heavier true load; settle / release holds after the recovery; the release itself (let_go).

HppPathData (a plain dict; backends may not import planners; built by runs/recovery_truth.path_data): plan_key, parts {P1,P2,P3: dict(T, t, s_t, q18 (base x y yaw, lift, left 7,
right 7), refs (y_d, y_dd, lim_a[, lim_a_t]))}, static_q {part: (m, 18)}, crate_rest, crate_end (x y z qx qy qz qw), base_yaw_grasp, recheck, motion_key_s, ratio_tol, a_plan,
a_recovery, start_support, goal_support.
"""
from __future__ import annotations

import dataclasses
import math
import time

import numpy as np

from world_model.v2.backends import hpp_static as HS
from world_model.v2.backends import rule1_contents as RC
from world_model.v2.backends import static_admission as SA
from world_model.v2.backends.carry import probe as PR
from world_model.v2.backends.carry import thresholds as TH_
from world_model.v2.checks import payload as PAY
from world_model.v2.checks import rule1 as R1
from world_model.v2.checks import support as SUP
from world_model.v2.checks import theta as TH
from world_model.v2.checks.row import ORDER, Row, missing
from world_model.v2.controllers import path_clock as PCK
from world_model.v2.core import tasks as TK

SEGS = HS.SEGS                          # (("lift", "P1"), ("carry", "P2"), ("place", "P3")): admission step <- HPP part
SQRT2 = math.sqrt(2.0)                  # MODEL: a per-axis world bound a_plan gives at most sqrt 2 * a_plan on a rotated robot-frame axis (as runs/hpp_wb_smoke)
TAU_EPS = 1e-9                          # MODEL [s]: key times closer than this are one key
S_EPS = 1e-9                            # MODEL: a path parameter this close to the stop's s_end is the stop end
MOTION_ROWS = ("stop", "stop_ratio", "hold_after_stop", "retrace", "advance", "collision")
NOT_COVERED = dict(between_samples="configurations between the keys are not bounded (samples only)", branch_grid="0.25 s grid; triggers between grid points not checked",
                   base_rows="base acceleration / tip during the stop not covered (H7)", tracking="tracking error not covered",
                   clock_rate="the path clock runs at rate 1 at the branch (the base alignment gate and the tube factor are not modelled)",
                   base_stop_monitors="the run-time base stop monitors (tube exit, clearance) that end a drive early are not modelled",
                   claw="the claw vs the held crate is unchecked (USER 11-17)", load="load sag / tilt under a heavier true load not covered",
                   holds="the settle / release holds after a recovery are not specified here", release="the release of let_go (the crate leaving the claws) is not modelled")


# ----------------------------------------------------------------------------------------------------------------------- keys (pure numpy)
@dataclasses.dataclass
class Br:
    """one branch point of a part of the planned path, with its offline path-clock stop."""
    seg: str
    part: str
    t: float                    # branch time (s of planned time from the part start)
    tau_b: float                # clock time at the branch (= t)
    tau_end: float              # clock time where the stop ends (= T when the stop finishes the part)
    finish: bool                # the stop ran to the part end
    key_b: str
    key_e: str
    ratio_max: float            # max over the stop of |rdot y_d + r^2 y_dd| / lim_a (the reference stays within its planned limits when <= 1 + ratio_tol)
    r_end: float
    steps: int
    v_crate: float | None       # planned crate speed at the branch (record only)


class HppKeys:
    """the keyed configurations of an HppPathData: motion keys, branch keys, stop-end keys; the branch points with their stops.  Pure numpy (no physics)."""

    def __init__(self, data: dict):
        for k in ("parts", "motion_key_s", "ratio_tol", "a_plan", "a_recovery"):
            if k not in data:
                raise ValueError(f"HppPathData: missing {k!r}")
        self.data = data
        self.q: dict = {}
        self.order: dict = {}               # part -> {round(tau, 9): key}
        self.T: dict = {}
        self.branches: dict = {}            # seg -> [Br]
        ds = float(data["motion_key_s"])
        if not ds > 0:
            raise ValueError(f"HppPathData: motion_key_s {ds} must be > 0")
        for seg, P in SEGS:
            if P not in data["parts"]:
                raise ValueError(f"HppPathData: part {P!r} missing")
            d = data["parts"][P]
            n = len(d["t"])
            if np.shape(d["q18"]) != (n, 18) or len(d["s_t"]) != n:
                raise ValueError(f"HppPathData[{P}]: q18 {np.shape(d['q18'])} / s_t {np.shape(d['s_t'])} do not match t ({n})")
            self.order[P] = {}
            T = float(d["T"])
            self.T[seg] = T
            taus = [k * ds for k in range(int(math.ceil(T / ds - 1e-9))) if k * ds < T - TAU_EPS] + [T]
            for tau in taus:
                self._key(P, tau)
            brs = []
            for t in R1.branch_times(T):
                tb = min(float(t), T)
                st = PCK.stop_from(d["refs"], tb, 1.0, T)
                kb, ke = self._key(P, tb), self._key(P, st["tau_end"])
                brs.append(Br(seg, P, float(t), tb, st["tau_end"], bool(st["finish"]), kb, ke, st["ratio_max"], st["r_end"], st["steps"], self._v_crate(d, tb)))
            self.branches[seg] = brs

    @staticmethod
    def _v_crate(d, tau):
        yd = np.asarray(d["refs"]["y_d"], float)
        if yd.ndim != 2 or yd.shape[1] < 20:
            return None
        return float(np.linalg.norm([np.interp(tau, d["t"], yd[:, c]) for c in (17, 18, 19)]))

    def _key(self, part, tau) -> str:
        rk = round(float(tau), 9)
        got = self.order[part].get(rk)
        if got is not None:
            return got
        d = self.data["parts"][part]
        name = f"{part}@{rk:.9f}"
        q = np.asarray(d["q18"], float)
        self.q[name] = np.array([np.interp(rk, d["t"], q[:, c]) for c in range(18)], float)
        self.order[part][rk] = name
        return name

    def keys_between(self, part, a, z) -> list:
        """every key of `part` with a <= tau <= z (both ends are keys when they are a branch / stop-end / part end time)."""
        return [k for tau, k in sorted(self.order[part].items()) if a - TAU_EPS <= tau <= z + TAU_EPS]

    def tau_of_s(self, part, s) -> float:
        d = self.data["parts"][part]
        s_t, t = np.asarray(d["s_t"], float), np.asarray(d["t"], float)
        if s <= s_t[0]:
            return float(t[0])
        if s >= s_t[-1]:
            return float(d["T"])
        return float(np.interp(s, s_t, t))

    def s_end(self, br: Br) -> float:
        """the part's path parameter where the stop of br ends (linear in the DT samples, as executor._finish_stop)."""
        d = self.data["parts"][br.part]
        return float(np.interp(br.tau_end, d["t"], d["s_t"]))

    def piece_keys(self, br: Br, summ: dict) -> list:
        """the keys the recovery pieces walk (a set: ascending tau within a part, no repeats; the rows are maxima over it); a piece's end at the stop's s_end is the stop-end key."""
        s_end = float(summ["s_end"]) if "s_end" in summ else None
        out = []
        for pc in summ.get("pieces", []):
            P = pc["part"]
            taus = []
            for s in (pc["s0"], pc["s1"]):
                if P == br.part and s_end is not None and abs(s - s_end) <= S_EPS:
                    taus.append(br.tau_end)
                else:
                    taus.append(self.tau_of_s(P, float(s)))
            for k in self.keys_between(P, min(taus), max(taus)):
                if k not in out:
                    out.append(k)
        return out


def landing_of(skill: str, summ: dict) -> str:
    """the landing of a recovery: set_down:start | set_down:goal (the pieces end on a support of the plan) | hold:stop | let_go:in_place (stop-only skills)."""
    if skill == "let_go":
        return "let_go:in_place"
    end = summ.get("end")
    if end == "start":
        return "set_down:start"
    if end == "goal":
        return "set_down:goal"
    return "hold:stop"


def collision_row(recheck, parts, name="collision") -> Row:
    """the timed recheck record -> one row over the walked parts.  Accepts the summary form of runs/carry/hpp_carry and runs/hpp_wb_smoke ({ok, parts: {P: {ok, n, min_grown}}})
    and the raw hpp_planner.recheck output ({parts: {P: {ok, stats: {n_samples}}}})."""
    if not recheck or "parts" not in recheck:
        return missing(name, "no timed recheck record is bound to this plan (hpp_planner.recheck: runs/recovery_truth --recheck run|stored:PATH): the collision row cannot be evaluated")
    bad, miss, n = [], [], 0
    for P in parts:
        v = recheck["parts"].get(P)
        if v is None or v.get("ok") is None:
            miss.append(P)
        elif not v["ok"]:
            bad.append(P)
        else:
            n += int(v.get("n") or (v.get("stats") or {}).get("n_samples") or 0)
    if miss:
        return missing(name, f"the timed recheck has no verdict for part(s) {miss}")
    if bad:
        return Row(name, False, margin=None, unit="", guarantee="refuted", worst=dict(parts=list(parts), bad=bad), assumptions=dict(model="the timed recheck of the walked part(s) failed"),
                   why=f"the timed recheck failed for {bad}")
    return Row(name, True, margin=None, unit="", guarantee="sampled", worst=dict(parts=list(parts), n_samples=n), n=n or None,
               assumptions=dict(model="every part the stop and the pieces walk passed the server's coal recheck of its timed path; a recovery visits only configurations of that spline "
                                      "(re-timing changes s(t) only); sampled by the recheck; tracking error, load sag / tilt and the claw vs the held crate are NOT covered"))


# ----------------------------------------------------------------------------------------------------------------------- physics context
class Ctx:
    """the rows of one timed HPP plan on one world: one cap over the static, motion, branch and stop-end keys; per-key utilisation cached by (theta hull, a).
    static = dict(static_q, crate_rest, crate_end, base_yaw_grasp) (the solution; hpp_static.plan_samples' inputs); data = HppPathData; recover(part, s_end, goal JSON) -> plan_recovery summary."""

    def __init__(self, task: str, world, static: dict, data: dict, recover):
        self.task, self.world, self.data, self.recover = task, world, data, recover
        self.td = TK.task(task)
        self.bt = TK.fixed_task(task)
        self.em = PR.empty_mass(self.bt)
        self.keys = HppKeys(data)
        parts = {n: np.asarray(static["static_q"][n], float) for n in ("P1", "P2", "P3")}
        self.ps, self.be = HS.path_samples(parts, world, np.asarray(static["crate_rest"], float), np.asarray(static["crate_end"], float), float(static["base_yaw_grasp"]))
        qs = {}
        for k, v in self.ps.cap["q"].items():                 # the static keys back as 18-column rows (only the arm columns matter)
            q = np.zeros(18)
            q[HS.COL["left"]], q[HS.COL["right"]] = v["left"], v["right"]
            qs[k] = q
        clash = set(qs) & set(self.keys.q)
        if clash:
            raise ValueError(f"static and motion key names clash: {sorted(clash)[:3]}")
        qs.update(self.keys.q)
        self.cap, self.offs = HS.keyed_samples(self.be, qs, world)
        self._envs, self._u, self._adm, self._land = {}, {}, {}, {}

    # ------------------------------------------------------------------ theta -> contents
    def env(self, lo, hi):
        k = (round(lo, 6), round(hi, 6))
        if k not in self._envs:
            sp = PR.interval_spec(self.task, lo - self.em, hi - self.em, world=self.world)
            self._envs[k] = (sp, self.be.make_envelope(sp, self.cap, self.offs))
        return self._envs[k]

    def u_key(self, lo, hi, a, key):
        k = (round(lo, 6), round(hi, 6), round(float(a), 9), key)
        if k not in self._u:
            sp, env = self.env(lo, hi)
            self._u[k] = env.worst(sp.contents, [key], float(a), PAY.MODE)
        return self._u[k]

    def u_max(self, theta, keys, a):
        """max over the keys of u at peak acceleration a (per-key worst, the same math as Envelope.worst over the key list) -> (u, binding detail)."""
        lo, hi = RC._hull(theta)
        best = (-1.0, None)
        for key in keys:
            u, det = self.u_key(lo, hi, a, key)
            if u > best[0] or u != u:
                best = (u, dict(det or {}, key=key))
        if best[0] != best[0]:
            return float("inf"), dict(best[1] or {}, nonfinite=True)
        return best

    def torque_row(self, theta, keys, a, name) -> Row:
        lo, hi = RC._hull(theta)
        u, det = self.u_max(theta, keys, a)
        det = det or {}
        return Row(name, bool(u <= PAY.U_ADMIT), margin=float(PAY.U_ADMIT - u), unit="utilisation", guarantee="sampled",
                   worst={**{k: v for k, v in det.items() if k in ("wp", "m", "c", "Fz", "twist", "key")}, "u_max": float(u), "a": float(a), "n_samples": len(keys)},
                   assumptions=dict(model=PAY.GUARANTEE.replace("proof under MODEL", "exact under MODEL at each key", 1) + f" over the theta hull [{lo:.3f}, {hi:.3f}] kg total x acceleration box at {len(keys)} keys",
                                    n_samples=len(keys)),
                   why="" if u <= PAY.U_ADMIT else f"utilisation {u:.3f} > {PAY.U_ADMIT} at a = {a:.3f} m/s^2 ({len(keys)} keys, binding {det.get('key')})")

    # ------------------------------------------------------------------ plan admission (the static rows on the waypoint samples)
    def plan_admission(self, theta):
        lo, hi = RC._hull(theta)
        k = (round(lo, 6), round(hi, 6))
        if k not in self._adm:
            self._adm[k] = HS.admit(self.task, self.world, lo - self.em, hi - self.em, self.ps, self.be)
        return self._adm[k]

    def static_u(self, theta, a):
        """u at the static keys (all parts) at acceleration a: the number to compare with hpp_static.admit's u_nom (gate)."""
        return self.u_max(theta, list(self.ps.offs), a)[0]

    def still_row(self, theta) -> Row:
        """holding the crate still (a = 0) at the static keys: the reason a heavy theta cannot be carried at all."""
        r = self.torque_row(theta, list(self.ps.offs), 0.0, "still_pose")
        if not r.ok:
            r = dataclasses.replace(r, why=f"holding the crate still at a sampled pose exceeds the rated limits: u = {r.worst['u_max']:.3f} > {PAY.U_ADMIT} at a = 0 (binding {r.worst.get('key')})")
        return r

    # ------------------------------------------------------------------ landings
    def landing_row(self, landing: str, theta) -> Row:
        lo, hi = RC._hull(theta)
        key = (landing, round(lo, 6), round(hi, 6))
        if key in self._land:
            return self._land[key]
        nm = f"landing[{landing}]"
        kind, _, arg = landing.partition(":")
        if kind == "set_down":
            sp, _ = self.env(lo, hi)
            cont = sp.contents
            if arg == "start":
                from world_model.v2.backends import base_route as BR
                be = BR.default_backend()
                sup, geo = be.start_support(self.world), getattr(be, "start_geo", lambda w: None)(self.world)
                s = SUP.support_row(self.td, np.asarray(be.start_dest(self.world), float), sup["x"], sup["y"], sp.empty_mass, sp.empty_com, cont, geo=geo)
                adm = self.plan_admission(theta)
                ok = not adm.get("action", "refuse").startswith("refuse")
                w = Row("R_K[start]", ok, margin=None, unit="", guarantee="proof" if ok else "refuted",
                        worst=dict(depth=1, nodes=1, K=R1.K, node_cap=R1.NODE_CAP, action=adm.get("action"), a_admit=adm.get("a_admit")),
                        assumptions=dict(model="constructive witness = the plan's whole P1-P3 path admitted by hpp_static.admit on this theta (static rows on the waypoint samples)"),
                        why="" if ok else f"the plan from the start is refused on [{lo:.3f}, {hi:.3f}] kg total: {adm.get('action')}")
            else:
                sup = SA.support_top(self.task, self.world)
                end_xy = np.asarray(TH_.o_ref(self.world), float)[:2] + np.asarray(self.ps.disp, float)[:2]
                s = SUP.support_row(self.td, end_xy, sup["x"], sup["y"], sp.empty_mass, sp.empty_com, cont, geo=SA.support_geo_for(self.world, self.td.goal_support))
                w = Row("R_K[goal]", True, margin=None, unit="", guarantee="proof", worst=dict(depth=0, nodes=0, K=R1.K, node_cap=R1.NODE_CAP, action="the landing is the plan's goal"),
                        assumptions=dict(model="zero remaining moves: the crate is set down at the goal of the plan (placement error NOT covered)"))
            rows = [s, w]
        else:
            rows = [Row("landing.not_supported", False, margin=None, unit="", guarantee="refuted", worst=dict(landing=landing),
                        assumptions=dict(model="USER 11-17: safe = resting on a support; a crate held in the arms or let go in place is not"),
                        why=f"{landing}: not resting on a support (USER 11-17)")]
        self._land[key] = RC._merge(nm, rows)
        return self._land[key]

    # ------------------------------------------------------------------ one candidate at one branch point
    def recovery_rows(self, br: Br, skill: str, goal, theta) -> tuple:
        """-> (motion Row (merged), landing Row, info) for candidate `skill` (goal = RecoveryGoal JSON, None for a stop-only skill) at branch point br on theta."""
        s_end = self.keys.s_end(br)
        if goal is None:
            summ = dict(end="hold", pieces=[], a_recovery=float(self.data["a_recovery"]))
        else:
            summ = dict(self.recover(br.part, s_end, goal))
        summ["s_end"] = s_end
        a_stop, a_rec = SQRT2 * float(self.data["a_plan"]), float(summ.get("a_recovery", self.data["a_recovery"]))
        keys_stop = self.keys.keys_between(br.part, br.tau_b, br.tau_end)
        move = self.keys.piece_keys(br, summ)
        walked = [br.part] + [pc["part"] for pc in summ.get("pieces", []) if pc["part"] != br.part]
        tol = float(self.data["ratio_tol"])
        rows = [self.torque_row(theta, keys_stop, a_stop, "stop"),
                Row("stop_ratio", bool(br.ratio_max <= 1.0 + tol), margin=float(1.0 + tol - br.ratio_max), unit="ratio", guarantee="sampled",
                    worst=dict(ratio_max=br.ratio_max, ratio_tol=tol, r_end=br.r_end, steps=br.steps, finish=br.finish),
                    assumptions=dict(model="the clock stop keeps |rdot y_d + r^2 y_dd| within the plan's own lim_a (lim_a_t on a tube part), checked at every control step of the offline stop"),
                    why="" if br.ratio_max <= 1.0 + tol else f"the clock stop's reference ratio {br.ratio_max:.4f} exceeds 1 + {tol}"),
                self.torque_row(theta, [br.key_e], 0.0, "hold_after_stop")]
        if move:
            rows.append(self.torque_row(theta, move, a_rec, "advance" if summ.get("end") == "goal" else "retrace"))
        rows.append(collision_row(self.data.get("recheck"), walked))
        landing = landing_of(skill, summ)
        motion = RC._merge(f"{skill}@t={br.t:.2f}:motion", rows)
        return motion, self.landing_row(landing, theta), dict(landing=landing, summary={k: v for k, v in summ.items() if k != "goal"}, n_stop_keys=len(keys_stop), n_move_keys=len(move))


# ----------------------------------------------------------------------------------------------------------------------- the service
def _status(r: Row) -> str:
    return "pass" if r.ok else ("missing" if r.guarantee == "missing" else "fail")


def _worst_status(sts) -> str:
    sts = list(sts)
    return "fail" if "fail" in sts else ("missing" if "missing" in sts else "pass")


def _row_brief(r: Row) -> dict:
    return dict(name=r.name, ok=r.ok, guarantee=r.guarantee, why=r.why)


def candidate(ctx: Ctx, seg: str, skill: str, goal, theta) -> dict:
    """one candidate over every branch point of its part -> dict(skill, goal, motion, landing, possible (pass | fail | missing), guarantee, first_fail_t, per_branch)."""
    per_branch, gs = [], []
    for br in ctx.keys.branches[seg]:
        mo, la, info = ctx.recovery_rows(br, skill, goal, theta)
        sm, sl = _status(mo), _status(la)
        gs += [mo.guarantee, la.guarantee]
        per_branch.append(dict(t=br.t, motion=sm, landing=sl, landing_kind=info["landing"], possible=_worst_status((sm, sl)),
                               failing=[dict(row=k, **{kk: v.get(kk) for kk in ("guarantee", "why", "margin")}) for k, v in (mo.worst or {}).items() if not v.get("ok", True)]
                               + ([] if la.ok else [_row_brief(la)]),
                               stop=dict(tau_b=br.tau_b, tau_end=br.tau_end, finish=br.finish, ratio_max=br.ratio_max, r_end=br.r_end, steps=br.steps), v_crate=br.v_crate,
                               recovery=info["summary"], n_stop_keys=info["n_stop_keys"], n_move_keys=info["n_move_keys"]))
    motion = _worst_status(b["motion"] for b in per_branch)
    landing = _worst_status(b["landing"] for b in per_branch)
    possible = _worst_status((motion, landing))
    if possible == "pass":
        weakest = min(gs, key=ORDER.index) if gs else "sampled"
        guarantee = "sampled" if weakest == "proof" else weakest          # the branch grid and the keys are samples: never "proof"
    else:
        guarantee = "refuted" if possible == "fail" else "missing"
    first = next((b["t"] for b in per_branch if b["possible"] != "pass"), None)
    return dict(skill=skill, goal=goal, motion=motion, landing=landing, possible=possible, guarantee=guarantee, first_fail_t=first, n_branch_points=len(per_branch), per_branch=per_branch)


def evaluate(ctx: Ctx, candidates: dict, theta_total: tuple, assumptions: dict | None = None) -> dict:
    """the service: every candidate of every carry part at every branch point on theta_total = (lo, hi) kg TOTAL carried mass.
    candidates = {seg: [(skill, RecoveryGoal JSON | None), ...]} (seg in lift / carry / place).  -> dict(theta_total, plan (hpp_static.admit on theta: action, a_admit, u_nom), still, parts
    {seg: dict(part, branch_times, candidates [candidate()])}, assumptions, wall_s).  Nothing is chosen or armed."""
    t0 = time.time()
    lo, hi = float(theta_total[0]), float(theta_total[1])
    theta = RC.theta_box(lo, hi)
    adm = ctx.plan_admission(theta)
    still = ctx.still_row(theta)
    out = dict(task=ctx.task, theta_total_kg=[lo, hi], contents_kg=[round(lo - ctx.em, 4), round(hi - ctx.em, 4)], plan_key=ctx.data.get("plan_key"),
               plan=dict(action=adm.get("action"), a_admit=adm.get("a_admit"), u_nom=adm.get("u_nom")), still=_row_brief(still) | dict(u_max=still.worst.get("u_max")),
               a_plan=float(ctx.data["a_plan"]), a_recovery=float(ctx.data["a_recovery"]), n_keys=len(ctx.keys.q), parts={})
    for seg, P in SEGS:
        out["parts"][seg] = dict(part=P, T=ctx.keys.T[seg], branch_times=[b.t for b in ctx.keys.branches[seg]],
                                 candidates=[candidate(ctx, seg, sk, g, theta) for sk, g in candidates.get(seg, [])])
    out["assumptions"] = dict(assumptions or {}, not_covered=NOT_COVERED, K=dict(value=R1.K, tag="ASSUMED", src="checks/rule1.K (R_K depth)"),
                              NODE_CAP=dict(value=R1.NODE_CAP, tag="ASSUMED", src="checks/rule1.NODE_CAP"), branch_dt=dict(value=R1.BRANCH_DT, tag="ASSUMED", src="checks/rule1.BRANCH_DT"),
                              motion_key_s=dict(value=ctx.data["motion_key_s"], tag="USER 2026-12-06"), a_stop=dict(value=SQRT2 * float(ctx.data["a_plan"]), tag="MODEL", src="sqrt 2 * a_plan"),
                              ratio_tol=dict(value=ctx.data["ratio_tol"], tag="ASSUMED (USER 2026-11-29)", src="hpp_plan.RATIO_TOL"),
                              clock_rate=dict(value=1.0, tag="MODEL", src="the path clock runs at rate 1 at the branch (nominal)"),
                              U_ADMIT=dict(value=PAY.U_ADMIT, tag="MODEL", src="checks/payload.U_ADMIT"),
                              landing_rule="USER 11-17: safe = resting on a support (hold / let_go landings refuted; their motion rows are reported apart)",
                              guarantee="sampled at most (branch grid and keys)")
    out["wall_s"] = round(time.time() - t0, 2)
    return out
