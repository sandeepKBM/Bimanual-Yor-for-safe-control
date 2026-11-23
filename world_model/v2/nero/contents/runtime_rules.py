"""nero/contents/runtime_rules.py -- the glue between the checkers (adapters/) and the executor (stack/executor.py) for Rules 3 and 4 at run time.  SIMULATION ONLY, offline.
stack/executor.py may import no adapters and no new nero.contents module, so what it needs from them is handed in as data / callables built here:

  certs_from_rule1(recs)          {step index: Rule 1 step record} for run_segments(certs=...) (adapters/rule1_contents.run_cell records)
  rule4_hook(task, wp, a, tilt=)  handles["rule4"](seg, t_branch, theta_new, rest_at=None) -> dict(accepted, record, target, wall_s, n_rounds): the Rule 4 propose-check loop with the
                                  OFFLINE mock target proposer (stack/proposer/mock.MockTargetProposer; no VLM / LLM / network is ever called) on a CarryState at that branch time
  theta_new_from_read(...)        Theta_0 ∩ {theta : h(theta) in [y - nu, y + nu]} (D1) = what a contradicting reading leaves

Wiring (probe_select / behind_job):
    r1 = run_cell(..., fallback=True)                         # the wide table needs Theta_0
    certs = RR.certs_from_rule1(r1); handles = dict(rule4=RR.rule4_hook(task, wp, a, tilt=<the plan's TiltSpec from planned_path_rows>))
    CR.run_segments(ep, rec, branch_backups=True, certs=certs, handles=handles)
"""
from __future__ import annotations

import importlib
import time

from world_model.v2.adapters import rule1_contents as RC
from world_model.v2.adapters import rule4_contents as R4C
from world_model.v2.checks import theta as TH
from world_model.v2.checks import rule4 as R4
from world_model.v2.stack.proposer import escalate as ES
from world_model.v2.stack.proposer import mock as MK


def certs_from_rule1(recs) -> dict:
    """run_cell step records -> {step index: record}.  A step without an admitted record is kept (the executor refuses the run: fail closed)."""
    return {int(r["step"]): r for r in recs}


def theta_new_from_read(y: float, nb: float, spec: TH.ReadingSpec, theta_t: TH.ThetaSet, theta_0: TH.ThetaSet) -> TH.ThetaSet:
    """D1: a reading CONSISTENT with theta_t (y inside reading_range(spec, theta_t)) gives theta_t ∩ slab; a contradicting one gives Theta_0 ∩ {theta : h(theta) in [y - nu, y + nu]},
    nu = spec.noise (= EPS_FREE + the MAX nb over the task's path samples, so >= the measured nb: sound).  nb is accepted for the record only."""
    return TH.theta_from_reading(spec, theta_0, float(y), theta_t=theta_t)


def rule4_hook(task: str, wp=None, a: "float | None" = None, planner: str = "closed_chain", allow_set_down: bool = True, tilt=None, world=None):
    """the Rule 4 callable for stack/executor.py.  Offline mock target proposer only.  The sim is paused while this computes (latency 0 in sim time, ASSUMED; wall_s recorded).
    tilt (11-17): the per-plan load tilt measurement (collision_rows.TiltSpec) of the plan being run; it is set on the Rule 1 context EXPLICITLY at every call (the cached Ctx is
    shared).  None = Rule 4 refuses: MISSING, no target is checked."""
    def hook(seg, t_branch, theta_new, rest_at=None):
        t0 = time.time()
        if tilt is None:
            return dict(accepted=False, record=None, target=None, wall_s=round(time.time() - t0, 3), n_rounds=0, missing=True,
                        why="MISSING: no per-plan load tilt measurement for the Rule 4 collision rows (rule4_hook(tilt=))")
        ctx = RC.get_ctx(task, planner, wp, world)      # world: the run world (geometry)
        ctx.tilt = tilt
        model = ctx.model(float(a if a is not None else RC.AD.A_NOM))
        st = R4C.CarryState(ctx, model, seg, float(t_branch), rest_at)
        check0, _tr = R4C.make_check(st, theta_new)
        last = {}

        def check(tg):
            ok, rows, adm = check0(tg)
            if adm is not None:
                last[tg.name] = adm
            return ok, rows, adm

        acc, log = R4.loop(st, theta_new, MK.MockTargetProposer(task, allow_set_down), check, failing_rows=())
        rec = None if acc is None else last.get(acc.name)
        return dict(accepted=bool(acc is not None and rec is not None), record=rec, target=None if acc is None else acc.name, wall_s=round(time.time() - t0, 3),
                    n_rounds=len(log), why=None if acc is not None else "no accepted target in MAX_ROUNDS")
    return hook


# ================================================================================================================ D4 / D5a: run-time escalation (USER 11-20)
"""User rule 11-20: "given current state if it is stable then no issues keep going; if reaching a place where, or gonna reach soon to, an uncertified wild west then we need to get to
safety so that the robot can call sonnet for modified instructions".  SIMULATION ONLY, offline (a mock / replay channel in every test; this module never builds a backend).

  hook = escalation_hook(c, channel, run_state, replan)    -> handles["escalate"] of stack/executor.run_segments; replan = probe_select.replan_from_rest bound to the run
  hook.notify(kind, t_sim, ctx)         kind "future_uncovered" (the look-ahead, ctx step / theta / why) | "contradiction" (a boundary contradiction landed at rest): send ONE call-back
                                        (the channel's own budget, 4 per world) unless one is outstanding; the run KEEPS RUNNING the covered steps.  Never from a family run.
  hook.go_safe_due(pix)                 -> dict | None: the boundary before the uncovered step: the executor runs that boundary's certified recovery to a safe landing (event go_safe)
  hook.at_rest(t_sim, ep)               -> dict(segments, certs, handles, pre_phases, callback_id, plan_id) | None.  A ready reply is adopted through replan (probe_select.replan_from_rest, D5a); a reply not
                                        ready yet -> state "wait" (the executor advances the sim at rest up to timeout_s after the send); timeout / refusal / cap / error / late / a reply
                                        that fails Rule 1 -> None, state "end" (the run stays at rest: rec["escalation"]["end"] = "refused").  D5b (mid-carry suffix adoption) is NOT built.
  hook.finish(rec)                      rec["callbacks"], rec["budget_at_carry_start"], rec["escalation"]
Landed at the goal (support and tolerance, stack/goal.check_goal) -> end "done", no call.
"""
import dataclasses  # noqa: E402


START_TOL_M = 0.005      # ASSUMED [m]: the landed object centre counts as "back at its start" within this xy distance (replan_from_rest plans from the start world only, see below)
START_TOL_RAD = 0.02     # ASSUMED [rad]: the same for the base yaw of a table-behind task
REGRASP_T_S = 2.0        # ASSUMED [s]: duration of the claws' return to the stored grasp pose before the weld is re-engaged (the minimal regrasp of a landing at the start; the general pre-grasp is another agent's seam)
GEO_REMEASURE_NOT_BUILT = "geo_remeasure_not_built"      # refused_by code of D5a in geometry mode (G1 design 3.7 v1)
STATUSES = ("adopted", "refused", "late", "unused", "cap", "error", "timeout")


def landed_state(ep) -> dict:
    """the object's state at rest, read from the episode (truth of the sim: the robot has a lab camera for this in the real setup, ASSUMED): obj_xy, the support name it touches, the goal check
    row (stack/goal.check_goal on the task's goal), the base pose (table-behind)."""
    import mujoco
    from world_model.v2.adapters import state_carry as SCY
    from world_model.v2.stack import goal as GL
    m, d = ep.m, ep.d
    names = set(getattr(ep, "support_geoms", {}) or {}) | {"counter", "shelf"}
    touching = set()
    for c in d.contact[:d.ncon]:
        for a, b in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
            if m.geom_bodyid[b] == ep.obj and m.geom(a).name in names:
                touching.add(m.geom(a).name)
    es = SCY.from_carry(ep, finished=True, pre_hold_viol=None)
    row = GL.check_goal(GL.goal_for(ep.task, ep.world, backend=importlib.import_module("world_model.v2.adapters.base_sweep")), es)      # records: truth backend
    return dict(obj_xy=[float(es.now["obj_x"]), float(es.now["obj_y"])], obj_z=float(es.now["obj_z"]), supports=sorted(touching), at_goal=bool(row.ok), goal_row=dict(ok=bool(row.ok), why=row.why),
                base_pose=(ep.sb.pose().tolist() if getattr(ep, "base", "") == "swerve" else None))




class EscalationHook:
    """handles["escalate"] (see the section docstring).  replan = callable(c, ep, pend) -> probe_select.replan_from_rest's dict (tests inject a stub)."""

    def __init__(self, c, channel, run_state=None, replan=None):
        self.c, self.ch, self.rs = c, channel, run_state
        if replan is None:
            raise ValueError("escalation_hook needs replan= (probe_select.replan_from_rest bound to the run, or a test stub)")
        self.replan = replan
        self.timeout_s = float(getattr(channel, "timeout_s", ES.CALLBACK_TIMEOUT_S))
        self.budget_at_carry_start = channel.budget.record()
        self.out = None            # the outstanding Pending (sent, not adopted / dropped)
        self.go_step = None        # the step whose boundary must be reached safely
        self.go_why = None
        self.cap = False           # a send was refused by the call-back budget
        self.state = dict(action="idle")
        self.final = {}            # call id -> final status
        self.why = {}              # call id -> reason (refusal)
        self.events = []
        self.end = None            # dict(end, status, why, t_sim)
        self.n_adopted = 0

    # ------------------------------------------------------------------ executor API
    def notify(self, kind, t_sim, ctx):
        ctx = ctx or {}
        if ctx.get("where") == "family":
            return
        j = ctx.get("step")
        if self.out is not None or (self.cap and kind == "future_uncovered" and self.go_step is not None):
            if kind == "future_uncovered" and j is not None and (self.go_step is None or j < self.go_step):
                self.go_step = int(j)
            return
        th = ctx.get("theta")
        try:
            th_j = th.to_json() if hasattr(th, "to_json") else th
        except Exception:
            th_j = None
        state = dict(step=j, phase="at a boundary" if kind == "contradiction" else "carrying", t_sim=round(float(t_sim), 3), note="the robot goes to rest before the uncovered step" if kind == "future_uncovered" else "the robot is at rest after a recovery")
        evidence = dict(trigger=kind, step=j, why=ctx.get("why"), theta=th_j, lookahead=[dict(step=x.get("step"), status=x.get("status"), why=x.get("why")) for x in (ctx.get("lookahead") or [])])
        p = self.ch.send(float(t_sim), state, evidence, j, trigger=kind)
        if p is None:
            self.cap = True
        else:
            self.out = p
        if kind == "future_uncovered" and j is not None:
            self.go_step, self.go_why = int(j), ctx.get("why")

    def go_safe_due(self, pix):
        if self.go_step is None or int(pix) < self.go_step:
            return None
        return dict(step=self.go_step, why=self.go_why, callback_id=None if self.out is None else self.out.id)

    def mark_safe(self, pix, safe):
        self.go_step = None
        self.safe_ok = bool(safe)

    def unsafe(self, t_sim, why):
        self._end(t_sim, "refused", "unsafe", f"the landing is not safe: {why}")

    def reject(self, res, why):
        """the executor refused an adoption this hook had approved (certificate mismatch): undo it."""
        cid = (res or {}).get("callback_id")
        if cid is not None:
            self.final[cid] = "refused"
            self.why[cid] = why
            self.n_adopted = max(0, self.n_adopted - 1)
        self._end(None, "refused", "rule1", why)

    def at_rest(self, t_sim, ep):
        self.state = dict(action="end", status=None)
        try:
            ld = landed_state(ep)
        except Exception:
            ld = None
        if ld is not None and ld["at_goal"]:
            self._end(t_sim, "done", None, "landed at the goal: no call needed")
            self._drop("unused")
            return None
        p = self.out
        if p is None:
            self._end(t_sim, "refused", "cap" if self.cap else "no_call", "the budget of call-backs is spent" if self.cap else "no call-back outstanding")
            return None
        deadline = p.t_send + self.timeout_s
        if p.t_ready is None:                                             # error / timeout: no reply ever
            if p.status == "timeout" and t_sim < deadline - 1e-9:
                self.state = dict(action="wait", until=deadline, status="timeout")
                return None
            self._end(t_sim, "refused", p.status, f"call-back {p.status}: {(p.record or {}).get('reasons')}")
            self._drop("timeout" if p.status == "timeout" else "error")
            return None
        ready = self.ch.ready(t_sim) if p.t_ready <= deadline + 1e-9 else None
        if ready is None:
            until = min(p.t_ready, deadline)
            if t_sim < until - 1e-9:
                self.state = dict(action="wait", until=until, status="pending")
                return None
            self._end(t_sim, "refused", "late", f"the reply was ready at t = {p.t_ready:.1f} s, {self.timeout_s:.0f} s after the send is t = {deadline:.1f} s")
            self._drop("late")
            return None
        if ready.status in ("timeout", "error"):                          # the backend gave up (a timeout is a call-back that took its whole timeout_s: latency_s = timeout_s)
            self._end(t_sim, "refused", ready.status, f"call-back {ready.status}: {(ready.record or {}).get('reasons')}")
            self._drop(ready.status)
            return None
        if ready.status != "ok" or ready.plan is None:
            self._end(t_sim, "refused", "refused", f"the reply failed validation: {(ready.record or {}).get('reasons')}")
            self._drop("refused")
            return None
        res = self.replan(self.c, ep, ready)
        if res.get("done"):
            self._end(t_sim, "done", None, res.get("why"))
            self._drop("unused")
            return None
        if not res.get("ok"):
            self.why[p.id] = res.get("why")
            self._end(t_sim, "refused", res.get("refused_by") or "rule1", res.get("why"))
            self._drop("refused")
            return None
        self.final[p.id] = "adopted"
        self.n_adopted += 1
        self.out, self.go_step = None, None
        self.events.append(dict(kind="adopted", callback_id=p.id, t_sim=float(t_sim), plan_id=res.get("plan_id")))
        self.state = dict(action="adopt")
        return dict(res, callback_id=p.id)

    def finish(self, rec):
        out = []
        for r in self.ch.record():
            r = dict(r)
            fin = self.final.get(r["id"])
            st = r.get("status")
            if fin is None:
                fin = {"skipped": "cap", "refused": "refused", "error": "error", "timeout": "timeout"}.get(st, "unused")
            r["status"] = fin
            if r["id"] in self.why:
                r["adopt_reason"] = self.why[r["id"]]
            out.append(r)
        rec["callbacks"] = out
        rec["budget_at_carry_start"] = self.budget_at_carry_start
        rec["escalation"] = dict(end=(self.end or {}).get("end"), status=(self.end or {}).get("status"), why=(self.end or {}).get("why"), t_sim=(self.end or {}).get("t_sim"),
                                 n_adopted=self.n_adopted, events=list(self.events), timeout_s=self.timeout_s, timeout_tag="ASSUMED")

    # ------------------------------------------------------------------ internals
    def _drop(self, status):
        if self.out is not None:
            self.final.setdefault(self.out.id, status)
        self.out, self.go_step = None, None

    def _end(self, t_sim, end, status, why):
        self.end = dict(end=end, status=status, why=why, t_sim=None if t_sim is None else float(t_sim))
        self.state = dict(action="end", status=status)
        self.events.append(dict(kind="end", **{k: v for k, v in self.end.items() if k != "t_sim"}, t_sim=self.end["t_sim"]))


def escalation_hook(c, channel, run_state=None, replan=None) -> EscalationHook:
    """-> handles["escalate"].  c = probe_select.Ctx (the pipeline's closures), channel = stack.proposer.escalate.Channel (its budget is the call-back budget), run_state = the _RunState
    of probe_select (its Theta_t / constants feed the re-admission), replan = test hook."""
    return EscalationHook(c, channel, run_state=run_state, replan=replan)

