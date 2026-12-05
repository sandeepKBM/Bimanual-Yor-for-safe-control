"""nero/contents/probe_select.py -- OUR per-world run on schema v2: the LLM's probes -> coverage -> Rule 1 -> Rule 2 re-ask -> carry.  SIMULATION ONLY.   (11-09, probe-selection build step 6)

Called by runs/probe_run._e2e_job (fixed base) and behind_job.behind_job (table behind) when the proposer plan is schema v2 (plan["plan_dict"] has "phenomena"); the plan-less default job keeps its own code unchanged.

One world, one episode (the carry continues in the episode the probe ran in).  Attempt loop (NO cap on re-asks, ruling 11-09; every attempt is recorded):
  1 PROBES    stack.probing.run_probes on Theta_t with the probes THIS plan lists that have not run yet (N2: only the LLM's selection runs; an omitted skill's phenomenon sits on its
              fallback).  Before each probe the checker evaluates the skill's own limit rows (Weigh.limit_rows = checks/probe_rung); static verdict "carry" on all of Theta_t ->
              "no_probe_needed".  Readings are intersected into Theta_t on their own fields only (the world is never shrunk to model sensing).
  2 T3        a reading disjoint from the earlier sound set (or an internally inconsistent one) STOPS the run: counted event, no carry, the object is let go in place.
  3 COVERAGE  checks/coverage on the checker's own list PHI(task): measured, approved fallback, else uncovered -> refuse (enforce mode, ruling 11-09 Q1).
  4 RULE 1    the static admission (carry_cert.static_cell on the plan's compiled segments) on Theta_t's contents interval; table behind: + the base command (backends/base_envelope
              .pick_command) and the plan recompiled at that command.  Admitted -> carry (stored backups); not admitted -> 5.
  5 RULE 2    T1: a reading showed a phenomenon in PHI the plan did not name (Reading.detail["shows"]) -> re-ask.  T2: no plan recovery is viable on Theta_t, i.e. the admission
              refuses (a lower-bound-only weigh ends here too) -> re-ask with the readings, the probes the checker skipped, the failing rows and the worst vertex.
              The re-ask (propose.reask_rule2_until_accepted) returns a plan that is validated + compiled (planner build; table behind at behind_job.CHECK_CMD, the per-world command at step 4); then 1-4 again.
              FIXED POINT: a re-asked plan whose id was already tried cannot change the (deterministic) verdict: the loop stops there ("reask_fixed_point"), counted.  Not a cap.
    T4 (11-16, USER-approved): the static admission admits -> Rule 1 (adapters/rule1_contents.run_cell: per step, ONE recovery viable for
              every theta from every branch point; n_sampled = 0, closed_chain, the plan's wp and a_admit).  A refused step's failing rows are tagged by checks/fixability.  Any FIXABLE /
              FIXABLE_GEOMETRY row -> re-ask (trigger "T4", evidence rule1_refusals + fixed_constraints); only NOT_FIXABLE rows -> refuse (refused_by "rule1", no re-ask).  The same failing-FIXABLE
              signature on MAX_SAME_T4_SIGNATURE (3, ASSUMED, USER 11-16) consecutive T4 attempts -> stop ("t4_repeat") and refuse.  A T4 loop that ends without a plan Rule 1 admits refuses.
    11-17 (USER "gate on all, fail closed"):
      PLANNED-PATH ROWS  after the static admission and the base command pick, every run evaluates the closed_chain plan at a_admit: motion rows (joint_pos with margin carry.PATH_MARGIN_MIN
              0.05 rad ASSUMED, joint_speed, reach, closed_chain), the swept collision row (arm_arm, arm_world, obj_world must ALL be present, else MISSING) and the tilt row (MEASURED for THIS
              plan at admission, tilt_measure.measure_plan: n = 20 ASSUMED worlds from the belief cell, base move included, fresh every run, table + seeds in the row; n_over / n_stopped / n_errors > 0 refuse).  Any ok=False or MISSING -> decision "refuse (planned path)"
              (refused_by "path_rows"), trigger T2-like (re-ask with the failing row names).  All rows are in att["path_rows"].
      RULE 1 MISSING     a task not in RULE1_TASKS is refused: rule1 = dict(guarantee="missing", why=...), decision "refuse (Rule 1 missing)" (no silent skip).
      Rule 1 crash (run_rule1 or the failure tagging) = "refuse (Rule 1 error)", the error recorded.  The admitted base command is handed to rule1_contents.run_cell(cmd=).
      REQUEST BUDGET     ONE stack.proposer.propose.RequestBudget per run (plan["proposer"]["budget"], made by same_worlds._proposer_plans) charges the Phase A asks and every Rule 2 / T4 re-ask;
              "request_cap" ends the loop with no carry.
      T1 (a reading showed a phenomenon the plan did not name) is NOT REACHABLE with the built skills: the only built probe is Weigh, which always shows PH1 (rec["t1_reachable"] = False).
Not run here: a re-ask needs plan["proposer"] = dict(spec, cache, offline[, reask_limit]); without it a refusal ends the run ("reask_unavailable").
Out of scope (ruling 11-09 Q1 option c): PH4 / PH5 / PH6 (catalog.OUT_OF_SCOPE_NOTE) in every record.
Bounds: nothing numeric is new here; the probe numbers are probe.py's (EPS from the poslift CALIB, MEASURED), the admission thresholds are the checkers' (U_ADMIT 1.0 MODEL).
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

import numpy as np

from world_model.v2.backends import skills_contents as SK
from world_model.v2.backends import outcome_carry as OCC
from world_model.v2.runs import u_groups as _UG
from world_model.v2.backends.carry import probe as P
from world_model.v2.backends.carry import carry as CR
from world_model.v2.proposer import probing as PB
from world_model.v2.checks import fixability as FX
from world_model.v2.checks import grade as GRD
from world_model.v2.checks import kinds as KD
from world_model.v2.proposer import schema as S
from world_model.v2.proposer import propose as PP
from world_model.v2.proposer import compile as PC
from world_model.v2.proposer.skills import catalog as CAT

FIELD = SK.FIELD
THETA_MODES = (None, "no_probe", "oracle_mass", "oracle_theta", "estimate")
REFUSED_BY = ("static", "coverage", "base_cmd", "compile", "T3", "probe", "rule1", "path_rows")
MAX_SAME_T4_SIGNATURE = PP.MAX_SAME_T4_SIGNATURE      # ASSUMED, USER 11-16 approved N = 3 (one place: stack/proposer/propose.py)
RULE1_TASKS = ("box", "tray2", "tray4", "tray6", "box_behind", "tray6_behind", "box_bookcase")     # adapters/rule1_contents supports these (not pot); box_bookcase added 11-17 (USER)
T4_REFUSE_ACTION = "refuse (Rule 1, not fixable by the plan)"
T4_NO_PLAN_ACTION = "refuse (Rule 1: no re-asked plan admitted)"
PATH_ACTION = "refuse (planned path)"
RULE1_MISSING_ACTION = "refuse (Rule 1 missing)"
RULE1_ERROR_ACTION = "refuse (Rule 1 error)"
T1_REACHABLE = False          # the only built probe (Weigh) always shows PH1; no built skill can show a phenomenon the plan did not name (recorded in every run record)


@dataclass
class Ctx:
    task: str                         # the task name of the plan / records (box | tray6 | pot | tray6_behind | box_behind)
    pt: str                           # the probe's task key (the base task for a table-behind task)
    i: int
    seed: int
    ep: object
    world: object
    plan: dict                        # job plan: wp, fallback, plan_dict (accepted v2 plan), plan_id, proposer
    eps_lo: float
    eps_free: float
    static: Callable                  # (c_lo, c_hi, wp) -> carry_cert.static_cell dict
    cmax: Callable                    # (wp) -> heaviest admissible contents mass or None
    check: Callable                   # (plan dict) -> CompiledPlan | raises PlanRejected   (validation compile of a re-asked plan)
    method: str | None = None
    adaptive: bool = True
    behind: bool = False
    cmd: Callable | None = None       # behind: (c_lo, c_hi) -> (base command | None, rows)
    cmd_wp: Callable | None = None  # behind (11-17): (c_lo, c_hi, wp) -> (base command | None, rows); preferred over `cmd` when set (the rows then record the plan's lift as not modelled)
    path_rows: Callable | None = None  # (task, wp, a, (c_lo, c_hi)) -> [row dict]; None = planned_path_rows (closed_chain plan at a; tests inject a stub)
    at_cmd: Callable | None = None  # behind: (plan dict, base command) -> WaypointPlan  (raises PlanRejected)
    rows_json: Callable | None = None
    coverage_mode: str = "enforce"
    make_skills: Callable | None = None   # tests: (weigh) -> {skill id: ProbeSkill}
    rule1: Callable | None = None     # T4 (11-16): (task, (c_lo, c_hi), wp, a) -> [run_cell step records]; None = adapters/rule1_contents.run_cell (closed_chain, static rows only); tests inject a stub
    # --- demo_runner arms (11-12, Stage 0d).  All default to off: the default path is bit-identical.
    theta_mode: str | None = None     # None = probe -> Theta_t (default) | "no_probe" (admit on Theta_0, no probe) | "oracle_mass" / "oracle_theta" (Theta = the TRUE contents point [c, c], no probe;
                                      # oracle_theta also needs `static` / `cmd` closed over the true COM point) | "estimate" (probe, then admit on the point [mid, mid] of its interval)
    on_phase: Callable | None = None  # (name) -> None, called at the phase boundaries: "probe" | "ramp_hold" | "nominal" | "refused_fallback"
    dry: bool = False                 # return right after the admission (no ramp / carry / fallback): smoke and unit tests
    # --- 11-20 B5: the pre-grasp phase (plans with a grasp step only; every other plan never reads these)
    grasp_card: str | None = None     # path of the base end-pose error card (adapters/grasp_rows.CARD when None); a missing card makes the pre-grasp rows FAIL CLOSED (missing_card)
    unloaded_card: str | None = None  # path of the UNLOADED base card (adapters/base_tip_model.UNLOADED_CARD when None); a missing card makes the unloaded tip row MISSING (fail closed)
    pre_rows: Callable | None = None  # tests: (world, wp, task) -> [Rule 1 shaped step records] in place of adapters/grasp_rows.pre_records
    # --- 11-20 G5: geometry mode.  None (default) = every check reads `world` (the truth world), the run is byte-identical to before.  A GeomWorld = the measured geometry SET: every check / admission /
    #     row call reads it (see check_world(c)), under BR.use_backend(adapters.geom_world) for the whole run (run_world); physics, the record and the episode keep the truth `world`.
    check_world: object = None


def check_world(c):
    """the world every check / admission / row call reads: the geometry set when the run is in geometry mode (Ctx.check_world), else the truth world (c.world)."""
    cw = getattr(c, "check_world", None)
    return cw if cw is not None else c.world


def geo_mode(c) -> bool:
    return c.check_world is not None


def _run_facts(c):
    """the scene facts of the run's own world for a proposer prompt: the set's facts in geometry mode, else prompt.scene_facts of the run world (never the task's default scene)."""
    if geo_mode(c):
        return _geo_facts(c)
    from world_model.v2.proposer import prompt as PR
    return PR.scene_facts(c.task, check_world(c))


def _geo_facts(c, answers=None):
    """geometry mode: the scene facts the proposer may see (no number of the true world): plan['proposer']['scene_facts'] when the caller set it, else prompt.geo_facts of the set."""
    from world_model.v2.proposer import prompt as PR
    f = (c.plan.get("proposer") or {}).get("scene_facts")
    return f if f is not None else PR.geo_facts(c.task, c.check_world.gs, answers)


def clean(x):
    """JSON-friendly: inf -> None, tuples -> lists, numpy scalars -> float."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if math.isinf(x) or math.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def reading_json(rd):
    return dict(skill=rd.skill, output=rd.output, fields={f: clean(v) for f, v in rd.fields.items()}, why=rd.detail.get("why"))


def failing_rows(st):
    """the failing admission rows of a carry_cert.static_cell dict, as short dicts (the re-ask evidence)."""
    out = []
    for seg, rr in (st or {}).get("rows", {}).items():
        for name, r in rr.items():
            if isinstance(r, dict) and r.get("ok") is False:
                d = dict(row=f"{name}[{seg}]")
                for k in ("u_max", "a", "a_plan", "a_open", "margin_m", "worst"):
                    if k in r:
                        d[k] = r[k]
                out.append(d)
    return clean(out)


def round_out(lo, hi, nd=4):
    """Theta rounded OUTWARD (floor for lo, ceil for hi at nd decimals): the set may only grow (11-17)."""
    f = 10.0 ** nd
    def snap(x):
        n = float(x) * f
        return float(round(n)) if abs(n - round(n)) < 1e-6 else n      # a value that IS a 4-decimal number stays itself (float noise)
    return math.floor(snap(lo)) / f, math.ceil(snap(hi)) / f


def _cap_exc():
    return getattr(PP, "RequestCapReached", None) or type("_NoCap", (Exception,), {})


def _row_dict(name, ok, margin=None, guarantee="", why="", **extra):
    m = None if margin is None or not math.isfinite(float(margin)) else float(margin)
    return dict(name=str(name), ok=bool(ok) if ok is not None else None, margin=m, guarantee=str(guarantee), why=str(why)[:600], **extra)


def _from_row(r):
    return _row_dict(r.name, r.ok, r.margin, r.guarantee, r.why)


TILT_N = 20            # ASSUMED (11-17): worlds per per-plan tilt measurement (tilt_measure.N_PLAN_DEFAULT)


def planned_path_rows(task, wp, a, theta, cmd=None, plan_id="", tilt_dir=None, procs=None, n=None, strict_claw=False, out=None, world=None):
    """USER 11-17: the rows of the NOMINAL planned closed_chain path (plan_for(inputs(task, wp), a)): motion (joint_pos margin PATH_MARGIN_MIN, joint_speed, reach, closed_chain), the swept
    collision row (arm_arm, arm_world, obj_world: every class present on every piece, else MISSING), the tilt row (measured table, default plan only, else MISSING).
    The tilt row is MEASURED for this plan at admission time (tilt_measure.measure_plan; n = TILT_N 20 ASSUMED; worlds i.i.d. from the belief cell; base move included).
    11-17 (USER "Checker uses measured tilt"): the tilt is measured FIRST and the collision row covers the measured load tilt (collision_rows(plan, tilt=tilt_from_table(...)));
    no usable measurement = a MISSING collision row.  out (dict, optional) receives "tilt_spec" (collision_rows.TiltSpec or None) for Rule 1 / Rule 4 (same plan, cell, a).
    -> [row dict]; ok False or guarantee "missing" refuses.  Raises nothing for a row failure (a crashed row is a MISSING row)."""
    from world_model.v2.backends import motion_rows as MR
    from world_model.v2.backends import collision_rows as RCOL
    from world_model.v2.checks import tilt as TL
    from world_model.v2.checks import collision as K
    from world_model.v2.planners import closed_chain as CCP
    rows = []
    try:
        plan = CCP.plan_for(CCP._nominal_inputs(task, wp) if world is None else CCP.inputs_for_world(task, world, wp), float(a))      # world: the run world (geometry)
    except Exception as ex:                                              # PlanRefused or anything else: no plan = no rows = MISSING (never an admission)
        return [_row_dict("planned_path", False, None, "missing", f"closed_chain plan at a = {a} not built: {ex!r}"[:500])]
    try:
        rows += [_from_row(r) for r in MR.motion_rows(plan)]
    except Exception as ex:
        rows.append(_row_dict("motion_rows", False, None, "missing", f"motion_rows crashed: {ex!r}"[:500]))
    spec, spec_why = None, "tilt measurement not run"
    try:                                                                 # 11-17: the tilt is MEASURED first; the collision row covers the measured load tilt
        from world_model.v2.backends.carry import carry as CR
        from world_model.v2.backends.carry import tilt_measure as TM
        lo, hi = round_out(theta[0], theta[1])
        tdir = pathlib.Path(tilt_dir) if tilt_dir else pathlib.Path(tempfile.mkdtemp(prefix="tilt_plan_"))
        tab, tinfo = TM.measure_plan(task, wp, (lo, hi), float(a), n=int(n or TILT_N), procs=procs, out_dir=tdir / f"{plan_id or 'plan'}_a{a}_{f'{cmd:g}' if cmd is not None else 'c-'}_{lo}-{hi}",
                                     cmd=cmd, plan_id=plan_id, strict_claw=strict_claw,
                                     **({"world_set": world} if callable(getattr(world, "set_key_data", None)) else {}))       # geometry mode (G5): the n carries run on members of the set.  MEASURED for THIS plan, fresh in this run (USER 11-17); refuses on n_over / n_stopped / n_errors via tilt_row
        tr = TL.tilt_row(tab, TM.cell_key(task, (lo, hi)), float(a), CR.U_TILT_OBJ)
        tx = dict(table_path=tinfo["table_path"], seeds=tinfo["seeds"], n=tinfo["n"], tilt_wall_s=tinfo["wall_s"], procs=tinfo["procs"], n_tag="ASSUMED")
        trow = dict(_from_row(tr), **tx)
        try:
            spec = RCOL.tilt_from_table(tab, TM.cell_key(task, (lo, hi)), float(a), source=tinfo["table_path"])
        except RCOL.TiltMissing as ex:
            spec_why = str(ex)
    except Exception as ex:
        trow = _row_dict("obj_tilt", False, None, "missing", f"tilt row crashed: {ex!r}"[:500])
        spec_why = f"tilt measurement crashed: {ex!r}"[:300]
    if out is not None:
        out["tilt_spec"] = spec
    try:
        cr = RCOL.collision_rows(plan, tilt=spec)
        if cr.guarantee == "missing":
            d = _row_dict("collision", False, None, "missing", cr.why if spec is not None else f"{cr.why} [{spec_why}]")
        else:
            by = (cr.worst or {}).get("by_class_all", {})
            absent = sorted({c for c in K.CLASSES for bc in by.values() if c not in bc} | ({c for c in K.CLASSES} if not by else set()))
            d = _from_row(cr)
            if absent:
                d = _row_dict("collision", False, None, "missing", f"collision classes missing on some piece: {absent}")
        rows.append(d)
    except Exception as ex:
        rows.append(_row_dict("collision", False, None, "missing", f"collision_rows crashed: {ex!r}"[:500]))
    rows.append(trow)
    return rows


def path_rows_failing(rows):
    """names (with why) of the rows that refuse: ok False or MISSING."""
    out = []
    for r in rows:
        miss = r.get("guarantee") == "missing"
        if r.get("ok") is True and not miss:
            continue
        out.append(r)
    return out


CERT_MISMATCH_ACTION = "refuse (cert mismatch)"      # 11-17: the Rule 1 certificate does not match the plan / episode the carry would run


def run_rule1(c, lo, hi, wp, a, cmd=None, tilt=None):
    """Rule 1 per step on the admitted plan (rule1_contents.run_cell, n_sampled = 0, closed_chain; 11-17: fallback=True = the wide Rule 3 table needs Theta_0, -> the step records.  cmd = the admitted base command (behind tasks)."""
    if c.rule1 is not None:
        return c.rule1(c.task, (lo, hi), wp, a)
    from world_model.v2.backends import rule1_contents as R1
    kw = {} if cmd is None else dict(cmd=cmd)
    with tempfile.TemporaryDirectory(prefix="t4_rule1_") as td:
        return R1.run_cell(c.task, (lo, hi), pathlib.Path(td), n_sampled=0, planner="closed_chain", fallback=True, wp=wp, a=a, tilt=tilt, world=check_world(c), **kw)


def rule1_failures(recs):
    """the failing rows of every refused step of run_cell's records (all programs), tagged -> (fixable [dict], fixed [dict], untagged [dict]).  Row dicts carry step_index, step,
    recovery_program, branch_t, row, pair, distance_m, d_min_m, kind, knobs, key, why."""
    fixable, fixed, untagged, seen = [], [], [], set()
    for r in recs:
        if r.get("admitted"):
            continue
        rows = [(pn, x) for pn, pp in (r.get("per_program") or {}).items() for x in pp.get("failing", [])] or [(None, x) for x in (r.get("rows") or [])]
        if not rows:                                           # run_cell refusal without rows (the plan's a above a_admit)
            rows = [(None, dict(name="rule1_a_exceeds", guarantee="missing", why=r.get("refusal") or ""))]
        for pn, x in rows:
            pi = FX.parent_info(x.get("name", ""))
            for lf in FX.leaves(x):
                tg = FX.tag_leaf(lf["name"], lf["guarantee"], lf["why"])
                d = dict(step_index=r.get("step"), step=r.get("seg"), recovery_program=pn or pi["program"], branch_t=pi["branch_t"], row=lf["name"], pair=tg.pair or None,
                         distance_m=tg.distance_m, d_min_m=tg.d_min_m, swept_bound_m=tg.swept_bound_m, kind=tg.kind, knobs=list(tg.knobs), key=tg.key, why=(lf["why"] or tg.why)[:240])
                dk = (d["step_index"], d["recovery_program"], d["branch_t"], d["key"], d["row"], d["pair"])
                if dk in seen:
                    continue
                seen.add(dk)
                (fixable if tg.kind in (FX.FIXABLE, FX.FIXABLE_GEOMETRY) else untagged if tg.kind == FX.UNTAGGED else fixed).append(d)
    return fixable, fixed, untagged


def t4_signature(fixable):
    """sorted tuple of (step, row-family key, pair) of the failing FIXABLE rows (the repeat guard)."""
    return tuple(sorted({(d["step_index"], d["key"], d["pair"] or "") for d in fixable}, key=lambda x: (x[0] if x[0] is not None else -1, x[1], x[2])))


def _norm(name, ok, margin, step=None):
    """one normalized row (checks/grade.py): kind = kinds.kind_of(name) (it reads a "[seg]" suffix by the prefix rule), unit = KINDS[kind]["unit"] (the one source)."""
    k = KD.kind_of(str(name))
    m = None if margin is None or not math.isfinite(float(margin)) else float(margin)
    return dict(name=str(name), kind=k, ok=ok, margin=m, unit=KD.KINDS[k]["unit"] if k else None, step=step)


def normalized_rows(st=None, prows=None, rule1=None, base_why=None):
    """owner 11-23: the ONE adapter from the admission's row shapes to the normalized rows grade() takes -> [{name, kind, ok, margin, unit, step}].  Sign: margin >= 0 passes, < 0 fails.
      st (carry_cert.static_cell dict): torque_payload margin = U_ADMIT - u_max; open_content = a_open - a_plan; support_dest = margin_m; any other static row: margin None.  Static rows are
        keyed by segment name and no segment -> step table exists, so step is None.  A row object that appears under two segments (support_dest) is taken once.
      prows (planned_path_rows dicts): margin as given; a row with guarantee "missing" is NOT EVALUATED (ok None): a missing model is not a physical failure.
      rule1 (rule1_failures dicts, all failing): margin = distance_m - d_min_m, step = step_index.
      base_why (decision["why_base"], {cmd: ["row: why", ...]}): name only (ok False), margin None, step None."""
    from world_model.v2.backends.carry import envelope as E
    out, seen = [], set()
    for seg, rr in ((st or {}).get("rows") or {}).items():
        for name, r in rr.items():
            if not isinstance(r, dict) or id(r) in seen:
                continue
            seen.add(id(r))
            if name == "torque_payload" and r.get("u_max") is not None:
                m = E.U_ADMIT - float(r["u_max"])
            elif name == "open_content" and r.get("a_open") is not None and r.get("a_plan") is not None:
                m = float(r["a_open"]) - float(r["a_plan"])
            elif name == "support_dest":
                m = r.get("margin_m")
            else:
                m = None
            out.append(_norm(name, r.get("ok"), m))
    for r in prows or []:
        miss = r.get("guarantee") == "missing"
        out.append(_norm(r.get("name"), None if miss else r.get("ok"), r.get("margin")))
    for d in rule1 or []:
        dm, dn = d.get("distance_m"), d.get("d_min_m")
        out.append(_norm(d.get("row"), False, None if dm is None or dn is None else float(dm) - float(dn), d.get("step_index")))
    seen_b = set()
    for L, lst in (base_why or {}).items():
        for t in lst:
            nm = str(t).split(": ", 1)[0]
            if nm not in seen_b:
                seen_b.add(nm)
                out.append(_norm(nm, False, None))
    return out


def _set_grade(w, att, **kw):
    """grade the CURRENT plan's failure_modes against this admission's rows (v3 plans only; a v2 plan has no failure_modes and nothing is recorded) -> w.grade, att["failure_modes_graded"].
    Called after the rows and again after Rule 1 (which adds its failing rows); the last call wins."""
    fm = w.cur_pd.get("failure_modes")
    if fm is None:
        return
    w.grade = GRD.grade(fm, normalized_rows(**kw))
    att["failure_modes_graded"] = clean(w.grade)


def evidence(trigger, readings, events, st, cov, shown=None, extra_rows=None, action=None, rule1_refusals=None, fixed_constraints=None):
    """the Rule 2 evidence dict (prompt.reask_evidence_block): only measurements and checker outputs (no truth)."""
    skipped = [dict(probe=e["skill"], why=e["kind"], failed_rows=e.get("failed_rows", [])) for e in events if e["kind"] in ("skipped", "no_probe_needed")]
    ev = dict(trigger=trigger, readings=[reading_json(r) for r in readings], probes_skipped=clean(skipped), failing_rows=failing_rows(st) + clean(extra_rows or []),
              coverage=None if cov is None else [dict(phi=r.phi, status=r.status, by=r.by) for r in cov.rows], action=action)
    if st and st.get("worst_nom"):
        ev["worst"] = clean(dict(st["worst_nom"], contents_mass_set_kg=st.get("contents_m")))
    if shown:
        ev["phenomena_shown"] = list(shown)
    if rule1_refusals:
        ev["rule1_refusals"] = clean([{k: d[k] for k in ("step_index", "step", "recovery_program", "branch_t", "row", "pair", "distance_m", "d_min_m", "kind", "knobs")} for d in rule1_refusals])
    if fixed_constraints:
        ev["fixed_constraints"] = clean([dict(step_index=d["step_index"], row=d["row"], why=d["why"]) for d in fixed_constraints])
    return {k: v for k, v in ev.items() if v not in (None, [], {})} | dict(trigger=trigger)


def _why(weigh, events):
    if any(e["kind"] == "ran" for e in events):
        return weigh.why
    if any(e["kind"] == "T3" for e in events):
        return "T3"
    if any(e["kind"] == "skipped" for e in events):
        return "probe_skipped"
    if any(e["kind"] == "no_probe_needed" for e in events):
        return "no_probe_needed"
    return "no_probe_selected"


@dataclass
class _RunState:
    """the mutable state of one run_world call, shared by the phase functions (no behaviour of its own).  run_world builds it with _start; each _phase_* reads and updates it."""
    c: Ctx
    t0: float
    task: str
    pt: str
    ep: object
    e: float
    c0: tuple
    phi: object
    cfg: dict
    M: float
    weigh: object
    skills: dict
    cur_pd: dict
    cur_wp: object
    first_wp: object
    seen: set
    cum: object
    mode: str | None
    cur_cp: object = None
    ran: set = dataclasses.field(default_factory=set)
    events: list = dataclasses.field(default_factory=list)
    readings: list = dataclasses.field(default_factory=list)
    estimate: object = None
    attempts: list = dataclasses.field(default_factory=list)
    reasks: list = dataclasses.field(default_factory=list)
    t_events: list = dataclasses.field(default_factory=list)
    stopped: object = None
    end_reason: object = None
    decision: object = None
    st: object = None
    cov: object = None
    wp_run: object = None
    cmd_rows: object = None
    r1_final: object = None                                                  # 11-17: the Rule 1 records + the (wp, a, cmd) they were computed on, set only when every step was admitted
    t4_sigs: list = dataclasses.field(default_factory=list)                  # T4 (11-16): the failing-FIXABLE signatures so far
    t4_pending: object = None                                                # the Rule 1 refusal of the current attempt
    # per-attempt (reset by _phase_probe)
    k: int = 0
    att: dict = dataclasses.field(default_factory=dict)
    run: object = None
    shown: list = dataclasses.field(default_factory=list)
    trigger: object = None
    r1_fixable: list = dataclasses.field(default_factory=list)
    r1_fixed: list = dataclasses.field(default_factory=list)
    t4_ev: dict = dataclasses.field(default_factory=dict)
    # execute / record (set after the attempt loop)
    pr: object = None
    probe_viol: object = None
    rec: dict = dataclasses.field(default_factory=dict)
    admitted: bool = False
    grade: object = None                                                     # owner 11-23: the last admission grade of the current plan (checks/grade.grade), None for a v2 plan / not graded
    pre: object = None                                                       # 11-20 B5: the pre-grasp phase record (rows + the executed approach / grasp), None for a plan without a grasp step


def _start(c: Ctx):
    """-> _RunState: the world's constants, the weigh skill, the first plan; validates theta_mode and announces the "probe" phase."""
    t0 = time.time()
    task, pt, ep = c.task, c.pt, c.ep
    e = P.empty_mass(pt)
    c0 = tuple(float(x) for x in P.prior_contents(pt))
    phi = CAT.phi(task)
    cfg = c.plan.get("proposer") or {}
    M = P.true_mass(ep)
    weigh = SK.Weigh(ep, pt, c.eps_lo, c.eps_free, rng=np.random.default_rng(c.seed), method=c.method, adaptive=c.adaptive)
    skills = {"weigh": weigh} if c.make_skills is None else c.make_skills(weigh)
    cur_pd, cur_wp = c.plan["plan_dict"], c.plan["wp"]
    first_wp = cur_wp
    seen = {cur_pd.get("plan_id")}
    cum = PB.ProbeRun(theta_t={FIELD: c0})
    mode = c.theta_mode
    if mode not in THETA_MODES:
        raise ValueError(f"theta_mode {mode!r} not in {THETA_MODES}")
    if mode in ("oracle_mass", "oracle_theta"):
        cum.theta_t = {FIELD: (M - e, M - e)}                              # ORACLE: the true contents mass (truth, not a measurement); the world is the point
    if c.on_phase:
        c.on_phase("probe")
    return _RunState(c=c, t0=t0, task=task, pt=pt, ep=ep, e=e, c0=c0, phi=phi, cfg=cfg, M=M, weigh=weigh, skills=skills, cur_pd=cur_pd, cur_wp=cur_wp,
                     first_wp=first_wp, seen=seen, cum=cum, mode=mode)


def _phase_probe(w: _RunState):
    """one attempt, part 1: run the plan's not-yet-run probes, fold the readings into Theta_t (T3 contradictions).  -> True when T3 stopped the run (the attempt is recorded)."""
    c, cur_pd, cur_wp, cum, mode = w.c, w.cur_pd, w.cur_wp, w.cum, w.mode
    k = len(w.attempts)
    w.k = k
    w.t4_pending, w.r1_fixable, w.r1_fixed, w.t4_ev = None, [], [], {}
    w.grade = None
    w.att = att = dict(attempt=k, plan_id=cur_pd.get("plan_id"), phenomena=cur_pd["phenomena"], probes=list(cur_pd["probes"]))
    cm = c.cmax(cur_wp)
    w.weigh.m_stop = None if cm is None else w.e + cm
    todo = [] if mode in ("no_probe", "oracle_mass", "oracle_theta") else [s for s in cur_pd["probes"] if s not in w.ran]
    cat = {sid: dataclasses.replace(s, preconditions=tuple(p for p in s.preconditions if p not in w.ran)) for sid, s in CAT.SKILLS.items()}
    w.run = run = PB.run_probes(todo, w.skills, cum.theta_t, static_same=lambda th, w_=cur_wp: not c.static(*th[FIELD], w_)["action"].startswith("refuse"), skill_catalog=cat)     # ARM-SIDE static verdict only (static_same_arm_only, 11-17): the base command pick, the planned-path rows and Rule 1 are NOT in it
    att["probe_events"] = clean(run.events)
    w.events += [dict(ev, attempt=k) for ev in run.events]
    w.readings += run.readings
    w.ran |= {ev["skill"] for ev in run.events if ev["kind"] in ("ran", "T3")}
    cum.theta_t = run.theta_t
    cum.measured = list(dict.fromkeys(cum.measured + run.measured))
    if mode == "estimate":                                              # admit on the POINT [mid, mid] of the probe interval (the estimate); the interval is kept in the record
        lo_e, hi_e = cum.theta_t[FIELD]
        if w.estimate is None:
            w.estimate = dict(interval=[lo_e, hi_e], point=0.5 * (lo_e + hi_e), lower_bound_only=any(r.output == "lower_bound" for r in w.readings))
        cum.theta_t = {FIELD: (w.estimate["point"], w.estimate["point"])}
    for ev in run.events:
        if ev["kind"] == "T3":
            w.t_events.append(dict(kind="T3", attempt=k, skill=ev["skill"], contradictions=clean(ev["contradictions"])))
    for rd in run.readings:
        if rd.detail.get("inconsistent"):
            w.t_events.append(dict(kind="T3", attempt=k, skill=rd.skill, contradictions=[dict(field=FIELD, why="reading lower bound above its upper bound", reading=clean(rd.detail["inconsistent"]))]))
            run.stopped = "T3"
    if run.stopped == "T3":
        w.stopped = "T3"
        att["stopped"] = "T3"
        w.attempts.append(att)
        return True
    return False


def _phase_admit(w: _RunState):
    """one attempt, part 2: coverage -> static admission -> base command -> planned-path rows -> Rule 1 (T4) on Theta_t.  Sets w.decision / w.trigger.
    -> True when the attempt ended in a trigger that may be re-asked (T1 / T2 / fixable T4), False when the attempt loop ends here (admitted by Rule 1, or refused with no re-ask)."""
    c, task, cur_pd, cur_wp, cum, cfg, k, att = w.c, w.task, w.cur_pd, w.cur_wp, w.cum, w.cfg, w.k, w.att
    named = [p["id"] for p in cur_pd["phenomena"]]
    new_names = [p.get("name") for p in cur_pd["phenomena"] if p["id"] == CAT.NEW] + [p["id"] for p in cur_pd["phenomena"] if p["id"] != CAT.NEW and p["id"] not in w.phi]
    w.shown = shown = sorted({s for rd in w.run.readings for s in rd.detail.get("shows", []) if s in w.phi and s not in named})
    w.cov = cov = CAT.coverage(task, cum, mode=c.coverage_mode, named=named, new_names=new_names)
    c_lo, c_hi = cum.theta_t[FIELD]
    w.st, w.cmd_rows, w.wp_run = None, None, None
    prows = None
    path_out = {}                                                        # 11-17: planned_path_rows hands its TiltSpec to Rule 1 / Rule 4 (same plan, cell, a)
    if cov.refuses:
        w.decision = decision = dict(action="refuse (uncovered)", a_admit=None, u_nom=None, contents=[c_lo, c_hi], refused_by="coverage", uncovered=cov.uncovered)
    else:
        w.st = st = c.static(c_lo, c_hi, cur_wp)
        w.decision = decision = dict(action=st["action"], a_admit=st["a_admit"], u_nom=st["u_nom"], contents=[c_lo, c_hi], refused_by=None if st["a_admit"] is not None else "static")
        if c.behind and decision["a_admit"] is not None:                  # base command: highest of the card commands with every base row passing on Theta; then the plan at that command
            cmd, w.cmd_rows = c.cmd_wp(c_lo, c_hi, cur_wp) if c.cmd_wp is not None else c.cmd(c_lo, c_hi)
            decision["base_cmd"] = cmd
            if cmd is None:
                w.decision = decision = dict(decision, action="refuse (base command)", a_admit=None, refused_by="base_cmd",
                                             why_base={f"{L:g}": [kk + ": " + v.why for kk, v in rr.items() if not v.ok] for L, rr in w.cmd_rows.items()})
            else:
                try:
                    w.wp_run = c.at_cmd(cur_pd, cmd)
                except S.PlanRejected as ex:
                    w.decision = decision = dict(decision, action="refuse (compile at command)", a_admit=None, refused_by="compile", why_compile=[ex.stage, list(ex.reasons)])
        if decision["a_admit"] is not None:       # USER 11-17: the planned-path rows of the NOMINAL plan at a_admit (after the static admission and the base command pick)
            wp_path = w.wp_run if c.behind else cur_wp
            try:
                prows = (c.path_rows(c.task, wp_path, decision["a_admit"], (c_lo, c_hi)) if c.path_rows is not None else
                         planned_path_rows(c.task, wp_path, decision["a_admit"], (c_lo, c_hi), cmd=decision.get("base_cmd"), plan_id=str(cur_pd.get("plan_id") or ""),
                                           tilt_dir=cfg.get("tilt_dir"), procs=(int(cfg["tilt_procs"]) if cfg.get("tilt_procs") else None), n=cfg.get("tilt_n"),
                                           strict_claw=bool(getattr(w.ep, "strict_claw", False)), out=path_out, world=check_world(c)))       # 11-17: the tilt measurement uses the run's own strict_claw
            except Exception as ex:                                              # a crashed row is MISSING, never an admission
                prows = [_row_dict("planned_path", False, None, "missing", f"path rows crashed: {ex!r}"[:500])]
            att["path_rows"] = clean(prows)
            bad = path_rows_failing(prows)
            if bad:
                w.decision = decision = dict(decision, action=PATH_ACTION, a_admit=None, refused_by="path_rows", path_rows_failing=clean([dict(row=r["name"], guarantee=r.get("guarantee"), why=r.get("why")) for r in bad]))
    att.update(coverage=cov.to_dict(), decision=clean(decision), t1_shown=shown)
    gkw = dict(st=w.st, prows=prows, base_why=decision.get("why_base"))
    _set_grade(w, att, **gkw)
    w.attempts.append(att)
    if shown:
        w.trigger = "T1"
    elif decision["a_admit"] is None:
        w.trigger = "T2"
    elif c.task not in RULE1_TASKS:                   # USER 11-17: no Rule 1 for this task = refused as MISSING, never a silent admission
        att["rule1"] = dict(guarantee="missing", why="Rule 1 not built for this task")
        w.decision, w.end_reason = dict(decision, action=RULE1_MISSING_ACTION, a_admit=None, refused_by="rule1"), "rule1_missing"
        att["decision"] = clean(w.decision)
        w.t_events.append(dict(kind="T4", attempt=k, missing=True, reasked=False))
        return False
    else:                                                               # T4: the static admission admits; Rule 1 (a recovery viable from every stop point) on the plan it admits
        wp_r1 = w.wp_run if c.behind else cur_wp
        try:
            r1 = run_rule1(c, *round_out(c_lo, c_hi), wp_r1, decision["a_admit"], cmd=decision.get("base_cmd") if c.behind else None,
                           tilt=path_out.get("tilt_spec"))                # 11-17: the planned-path tilt measurement covers the recovery collision rows (None -> MISSING)
            if w.pre is not None:                                             # 11-20 B5: the pre_base_move / grasp steps are admitted by the pre-grasp rows already evaluated (and executed), not by Rule 1's fail-closed placeholder
                prem = {rc["seg"]: rc for rc in w.pre["records"]}
                r1 = [prem[x["seg"]] if x.get("seg") in prem else x for x in r1]
            att["rule1"] = dict(a=decision["a_admit"], cmd=decision.get("base_cmd") if c.behind else None,
                                steps=clean([dict(step=x.get("step"), seg=x.get("seg"), admitted=bool(x.get("admitted")), program=x.get("program"), refusal=x.get("refusal"),
                                                  programs=x.get("programs")) for x in r1]))
            if all(x.get("admitted") for x in r1):
                w.r1_final = dict(recs=r1, wp=wp_r1, a=decision["a_admit"], cmd=decision.get("base_cmd") if c.behind else None, tilt=path_out.get("tilt_spec"))
                return False
            w.r1_fixable, w.r1_fixed, r1_untag = rule1_failures(r1)
            _set_grade(w, att, rule1=w.r1_fixable + w.r1_fixed + r1_untag, **gkw)
        except Exception as ex:                                         # owner 11-16 / 11-17: fail CLOSED (a crashed safety check, or its failure tagging, never lets the carry run); recorded
            att["rule1"] = dict(error=repr(ex)[:300])
            w.decision, w.end_reason = dict(decision, action=RULE1_ERROR_ACTION, a_admit=None, refused_by="rule1"), "rule1_error"
            att["decision"] = clean(w.decision)
            w.t_events.append(dict(kind="T4", attempt=k, error=att["rule1"]["error"], reasked=False))
            return False
        r1_fixable, r1_fixed = w.r1_fixable, w.r1_fixed
        att["rule1"]["fixable"], att["rule1"]["fixed"], att["rule1"]["untagged"] = clean(r1_fixable), clean(r1_fixed), clean(r1_untag)
        sig = t4_signature(r1_fixable)
        w.t4_pending = t4_pending = dict(decision, action=T4_NO_PLAN_ACTION, a_admit=None, refused_by="rule1", rule1_rows=clean(r1_fixable + r1_fixed + r1_untag))
        if not r1_fixable:                                              # nothing the plan can fix: refuse here, no re-ask
            t4_pending["action"] = T4_REFUSE_ACTION
            att["decision"] = clean(t4_pending)
            w.decision, w.end_reason = t4_pending, "rule1_not_fixable"
            w.t_events.append(dict(kind="T4", attempt=k, refused_steps=sorted({d["step_index"] for d in r1_fixed}), signature=[], fixable=False, reasked=False))
            w.t4_pending = None
            return False
        w.t4_sigs.append(sig)
        att["rule1"]["signature"] = clean(sig)
        w.trigger = "T4"
        w.t4_ev = t4_ev = dict(refused_steps=sorted({d["step_index"] for d in r1_fixable + r1_fixed}), signature=clean(sig), fixable=True, rows=[f"{d['step_index']}:{d['key']}:{d['pair'] or ''}" for d in r1_fixable])
        if len(w.t4_sigs) >= MAX_SAME_T4_SIGNATURE and len(set(w.t4_sigs[-MAX_SAME_T4_SIGNATURE:])) == 1:     # the same failure on N consecutive T4 attempts: stop
            w.end_reason = "t4_repeat"
            w.t_events.append(dict(kind="T4", attempt=k, refused_by="rule1", **t4_ev, repeat_stop=True))
            return False
    return True


def _phase_reask(w: _RunState):
    """one attempt, part 3: record the trigger and ask the proposer for a new plan (Rule 2).  -> True when a new plan was adopted (next attempt), False when the loop ends."""
    c, cfg, k, decision, cov = w.c, w.cfg, w.k, w.decision, w.cov
    trigger, shown, st, cur_pd = w.trigger, w.shown, w.st, w.cur_pd
    lower_only = any(r.output == "lower_bound" for r in w.readings)
    w.t_events.append(dict(kind=trigger, attempt=k, refused_by=decision["refused_by"], lower_bound_only=bool(lower_only), phenomena_shown=shown,
                           failing_rows=[r["row"] for r in failing_rows(st)] + [r["row"] for r in (decision or {}).get("path_rows_failing", [])], **w.t4_ev))
    if not cfg.get("spec"):
        w.end_reason = "reask_unavailable"
        return False
    if cfg.get("reask_limit") and len(w.reasks) >= int(cfg["reask_limit"]):
        w.end_reason = "reask_limit"
        return False
    ev = evidence(trigger, w.readings, w.events, st, cov, shown, action=decision["action"], rule1_refusals=w.r1_fixable, fixed_constraints=w.r1_fixed)
    if w.grade and w.grade["named_failed"]:
        ev["named_failed"] = clean(w.grade["named_failed"])        # owner 11-23: re-ask evidence lines (prompt.reask_evidence_block); the rejection re-asks keep them through the evidence prefix
    if decision["refused_by"] == "base_cmd":
        ev["failing_rows"] = ev.get("failing_rows", []) + [dict(row="base_cmd", why=clean(decision.get("why_base")))]
    if cov.refuses:
        ev["failing_rows"] = ev.get("failing_rows", []) + [dict(row="coverage", why=f"uncovered phenomena {cov.uncovered}")]
    if decision.get("refused_by") == "path_rows":                      # 11-17: the planned-path rows that refused (T2-like re-ask)
        ev["failing_rows"] = ev.get("failing_rows", []) + [dict(row=r["row"], why=f"{r.get('guarantee')}: {r.get('why')}"[:400]) for r in decision.get("path_rows_failing", [])]
    bkw = {} if cfg.get("budget") is None else dict(budget=cfg["budget"])      # ONE RequestBudget per run (same_worlds._proposer_plans / run_bookcase): Phase A asks + every re-ask
    gkw = {}
    if geo_mode(c):                                                    # G5 leak fix: without scene_facts / world the re-ask prompt would carry the NOMINAL scene's numbers
        try:
            gkw = dict(scene_facts=_geo_facts(c), world=c.check_world)
        except Exception as ex:                                          # fail closed: no facts of the set = no re-ask (never the truth scene)
            w.end_reason = "reask_facts_error"                          # our facts builder failed, not the model: never a proposer_error (USER 2026-11-28)
            w.reasks.append(dict(attempt=k, trigger=trigger, from_plan=cur_pd.get("plan_id"), to_plan=None, n_asks=0, rejected_attempts=[], proposer_error=None,
                                 facts_error=f"geo_facts: {ex!r}"[:300], failure_kind="facts_error", record={}, wall_s=0.0))
            return False
    else:                                                              # the prompt facts come from the run's own world, never the task's default scene
        gkw = dict(world=check_world(c))
    try:
        new_pd, new_cp, rec_q, info = PP.reask_rule2_until_accepted(w.task, cur_pd, ev, c.check, backend_spec=cfg["spec"], cache_dir=cfg.get("cache"), offline=bool(cfg.get("offline")),
                                                                     images=cfg.get("images"), image_note=cfg.get("image_note"), **bkw, **gkw)
    except _cap_exc():                                                  # the backstop (the loop itself returns "request_cap" in info)
        w.end_reason = "request_cap"
        w.reasks.append(dict(attempt=k, trigger=trigger, from_plan=cur_pd.get("plan_id"), to_plan=None, n_asks=0, rejected_attempts=[], proposer_error=None, record={}, wall_s=0.0))
        return False
    small = {kk: rec_q.get(kk) for kk in ("kind", "spec", "model", "reasoning", "backend", "request_hash", "raw_reply_path", "status", "stage", "reasons", "plan_id", "cached", "trigger")}
    w.reasks.append(dict(attempt=k, trigger=trigger, from_plan=cur_pd.get("plan_id"), to_plan=new_pd.get("plan_id") if new_cp is not None else None, n_asks=info["n_asks"],
                         rejected_attempts=clean(info["attempts"]), proposer_error=info["proposer_error"], record=small, wall_s=info["wall_s"]))
    if new_cp is None:
        fk = info.get("failure_kind")
        w.end_reason = ("request_cap" if info.get("end_reason") == "request_cap" else
                        f"reask_{fk}" if fk in ("planner_refused", "grasp_unreachable") else "reask_error")     # USER 2026-11-28: a planner / grasp refusal is not a proposer error
        return False
    if new_pd.get("plan_id") in w.seen:
        w.end_reason = "reask_fixed_point"
        return False
    w.seen.add(new_pd.get("plan_id"))
    w.cur_pd, w.cur_cp, w.cur_wp = new_pd, new_cp, new_cp.wp
    return True


def _settle_t4(w: _RunState):
    """after the attempt loop: a T4 that ended without a plan Rule 1 admits (re-ask unavailable / limit / error / fixed point / repeat) is refused."""
    if w.t4_pending is not None and not w.stopped and (w.decision or {}).get("a_admit") is not None and w.end_reason is not None:
        att_last = w.attempts[-1]
        w.decision = w.t4_pending
        att_last["decision"] = clean(w.decision)


def _dry_record(w: _RunState):
    c = w.c
    return clean(dict(dry=True, task=w.task, i=c.i, seed=c.seed, M_true=w.M, theta_mode=w.mode, estimate=w.estimate, decision=None if w.stopped else w.decision, stopped=w.stopped,
                      theta_t={f: list(v) for f, v in w.cum.theta_t.items()}, coverage=None if w.cov is None else w.cov.to_dict(), reask_end=w.end_reason, n_reasks=len(w.reasks)))


def _phase_record(w: _RunState):
    """the probe's outcome: start the record (Theta, soundness, probe fields, base fields, decision) and announce the next phase."""
    c, ep, pr, cum, decision = w.c, w.ep, w.pr, w.cum, w.decision
    ep.mark_contents("after_probe")
    w.probe_viol = ep.track["viol"]
    w_ok = "PH1" in cum.measured
    theta_total = [pr.M_lo, pr.M_hi] if w_ok else [w.e + cum.theta_t[FIELD][0], w.e + cum.theta_t[FIELD][1]]
    sound = bool(theta_total[0] - 1e-9 <= w.M <= theta_total[1] + 1e-9)
    why = _why(w.weigh, w.events)
    w.rec = rec = dict(task=w.task, i=c.i, seed=c.seed, probe_method=P.method_of(pr), probe_assumptions=P.method_assumptions(P.method_of(pr)), M_true=w.M, why=why, rungs=pr.rungs,
                       Theta=theta_total, theta_sound=sound, peak_u=round(getattr(pr, "peak_u", 0.0), 4), probe_time_s=getattr(pr, "probe_time_s", None), probe_viol=w.probe_viol,
                       probe_track=dict(pr.track), theta_world=CR._theta(c.world), u_read_max=round(float(getattr(pr, "u_read_max", 0.0)), 4), guard_events=list(getattr(pr, "guard_events", [])),
                       probe_summary=getattr(pr, "summary", None), sim_abort=getattr(pr, "sim_abort", None))
    if c.behind:
        rec.update(base_cmd=None, base_rows=None, base_source=None)
        if w.cmd_rows is not None:
            rec.update(base_cmd=(decision or {}).get("base_cmd"), base_rows=c.rows_json(w.cmd_rows))
    w.admitted = bool(decision and decision["a_admit"] is not None and not w.stopped)
    rec["decision"] = None if w.stopped else decision
    if c.on_phase:
        c.on_phase("ramp_hold" if w.admitted else "refused_fallback")


def _phase_carry(w: _RunState):
    """the admitted plan: belief, ramp / hold, the Rule 1 certificate match, the carry.  A certificate mismatch refuses (w.admitted = False, w.decision updated)."""
    c, ep, pr, task, decision, rec = w.c, w.ep, w.pr, w.task, w.decision, w.rec
    if c.behind:
        ep.wp, ep.cc = w.wp_run, None                  # the carry runs the plan at the picked command (the geometry key ignores the command)
    elif w.cur_wp is not w.first_wp:
        ep.wp, ep.cc = w.cur_wp, None                  # a re-asked plan
    ep.set_belief(0.5 * (decision["contents"][0] + decision["contents"][1]), a_plan=decision["a_admit"])
    m_nom = ep.m_nom
    ep.ctl.mass = pr.m_ff
    pr._ramp(m_nom, 0.3)
    ep.run_phases([("hold", 0.4)])
    ep.ctl.mass = m_nom
    if c.on_phase:
        c.on_phase("nominal")
    certs = handles = None
    cert_refusal, carry = None, None
    r1_final = w.r1_final
    if r1_final is not None:
        # 11-17: Rule 1 must have run on exactly the (wp, a) the episode carries; any difference refuses (never carries)
        wp_now = w.wp_run if c.behind else w.cur_wp
        if r1_final["wp"] is not wp_now and r1_final["wp"] != wp_now:
            cert_refusal = "Rule 1 ran on a different waypoint plan than the episode carries"
        elif abs(float(r1_final["a"]) - float(ep.a_plan)) > 1e-9:
            cert_refusal = f"Rule 1 ran at a = {r1_final['a']} but the episode plans at a_plan = {ep.a_plan}"
        else:
            from world_model.v2.runs.carry import runtime_rules as RR
            certs = RR.certs_from_rule1(r1_final["recs"])
            handles = dict(rule4=RR.rule4_hook(task, wp_now, float(r1_final["a"]), tilt=r1_final.get("tilt"), world=check_world(c)))       # 11-17: the plan's own tilt measurement (None -> Rule 4 refuses, MISSING)
            ep.read_seed = int(np.random.SeedSequence([44, int(P.CC.TASK_ID.get(task, 0)), int(c.i)]).generate_state(1)[0])               # deterministic per world (the noise stream of the in-carry claw-load reads)
            cb = w.cfg.get("callback")                        # D4 (11-20): plan["proposer"]["callback"] = a stack.proposer.escalate.Channel, or dict(spec, cache, offline, replay, budget, timeout_s); absent = no hook, the record is unchanged
            if cb is not None:
                from world_model.v2.proposer import escalate as ES
                ch = cb if isinstance(cb, ES.Channel) else ES.Channel(task, cb["spec"], cb.get("cache"), bool(cb.get("offline")), cb.get("budget"), replay=cb.get("replay"),
                                                                       timeout_s=float(cb.get("timeout_s", ES.CALLBACK_TIMEOUT_S)), plan=w.cur_pd, facts=cb.get("facts"))
                if ch.facts is None:                               # the call-back prompt carries the facts of the run's own world (the set in geometry mode), never the default scene's numbers
                    ch.facts = _run_facts(c)
                handles["escalate"] = RR.escalation_hook(c, ch, run_state=w, replan=lambda c_, ep_, p_, w=w: replan_from_rest(c_, ep_, p_, run_state=w))
    if cert_refusal is None:
        carry = CR.run_segments(ep, dict(segments=[]), branch_backups=True, certs=certs, handles=handles, **({} if w.pre is None else dict(part="carry")))
        cert_refusal = carry.get("refused")
    if cert_refusal is not None:
        w.admitted = False
        w.decision = decision = dict(decision, action=CERT_MISMATCH_ACTION, refused_by="cert_mismatch", cert_problems=(carry.get("cert_problems") if carry is not None else None), why_cert=cert_refusal)
        rec["decision"] = decision
    else:
        rec["carry"] = dict(segments=carry["segments"], end_in_R=carry["end_in_R"], pre_hold_viol=carry["pre_hold_viol"])
        for k_ in ("rule3", "boundary", "boundary_reads", "callbacks", "budget_at_carry_start", "escalation", "go_safe"):
            if carry.get(k_) is not None:
                rec["carry"][k_] = carry[k_]
        rec["carry"]["refused"] = None
        rec["uncertified"] = bool((carry.get("rule3") or {}).get("n_uncertified", 0) > 0)
        rec["outcome"] = "carried" if (carry["end_in_R"][0] and not any(s["nominal"]["viol"] for s in carry["segments"])) else "carry_failed"
        if (carry.get("escalation") or {}).get("end") == "refused":      # D4d: the robot stayed at rest after a go-safe / recovery (no adoption): not a carry, not a refusal-fallback (it must not move again)
            rec["outcome"] = "escalation_refused"


def _phase_refuse(w: _RunState):
    """not admitted (refused by a checker, T3, or a certificate mismatch): ramp the load off, the plan's fallback (or hold / weld off / retreat), then the in-R check."""
    c, ep, pr, rec = w.c, w.ep, w.pr, w.rec
    cert_mm = (w.decision or {}).get("refused_by") == "cert_mismatch"
    pr._ramp(0.0, 0.5)
    fb = tuple(w.cur_cp.fallback) if w.cur_cp is not None else tuple(c.plan.get("fallback") or ())
    if fb:
        ep.run_phases(PC.fallback_phases(fb, ep))
        rec["fallback"] = list(fb)
    else:
        ep.run_phases([("hold", 0.3), ("weld", False), ep.retreat_phase(), ("hold", 0.5)])
    okR, whyR = ep.in_R()
    rec["refuse_end_in_R"] = [okR, whyR]
    rec["outcome"] = "refused_cert_mismatch" if cert_mm else ("refused_in_R" if okR and not ep.track["viol"] else "refused_bad")


def _phase_finish(w: _RunState):
    """the derived record fields (any_U, recovery, occupancy outcome, refused_by, v2 block, wall_s).  -> rec."""
    c, ep, task, rec, decision, stopped, end_reason = w.c, w.ep, w.task, w.rec, w.decision, w.stopped, w.end_reason
    cfg, cum, cov = w.cfg, w.cum, w.cov
    rec.setdefault("uncertified", False)
    rec["any_U"] = bool(w.probe_viol or ep.track["viol"] or any(s["nominal"]["viol"] for s in rec.get("carry", {}).get("segments", []))
                        or rec.get("carry", {}).get("pre_hold_viol"))            # 11-12 B12: the ramp / hold between probe and carry
    rec["recovery"] = _UG.recovery_of(rec.get("carry", {}).get("segments"))                 # 11-12 B4 step 1: recorded, not in the outcome
    rec["recovery_bad"] = _UG.recovery_bad(rec["recovery"])
    carried = "carry" in rec
    rec.update(OCC.measure(ep, task, carried, rec["any_U"], rec["carry"]["pre_hold_viol"] if carried else None, refused=not carried, reason=rec["outcome"],
                           end_in_R=tuple(rec["carry"]["end_in_R"] if carried else rec["refuse_end_in_R"])))
    rec["refused_by"] = None if carried else ("T3" if stopped else (decision or {}).get("refused_by") or "probe")
    if end_reason == "reask_error" and not carried and not stopped:      # 11-12 B7: a proposer error ended the Rule 2 loop (not a static refusal)
        rec["refused_by"] = "proposer_error"
    elif end_reason in ("reask_planner_refused", "reask_grasp_unreachable", "reask_facts_error") and not carried and not stopped:
        rec["refused_by"] = end_reason[len("reask_"):]
    counts = Counter(t["kind"] for t in w.t_events)
    final_pd = w.cur_pd
    if w.mode is not None:
        rec["theta_mode"] = w.mode
        rec["estimate"] = clean(w.estimate)
    events, readings, reasks, attempts = w.events, w.readings, w.reasks, w.attempts
    rec["v2"] = clean(dict(
        plan_id=final_pd.get("plan_id"), first_plan_id=c.plan["plan_dict"].get("plan_id"), phenomena=final_pd["phenomena"], handles={p["id"] if p["id"] != CAT.NEW else f"NEW:{p.get('name')}": p["handle"] for p in final_pd["phenomena"]},
        probes_selected=list(final_pd["probes"]), probes_run=[ev["skill"] for ev in events if ev["kind"] == "ran"],
        probes_skipped=[dict(skill=ev["skill"], kind=ev["kind"], failed_rows=ev.get("failed_rows")) for ev in events if ev["kind"] in ("skipped", "no_probe_needed", "not_run")],
        readings=[reading_json(r) for r in readings], theta_t={f: list(v) for f, v in cum.theta_t.items()}, coverage=None if cov is None else cov.to_dict(),
        n_reasks=len(reasks), reasks=reasks, reask_end=end_reason, t1_reachable=T1_REACHABLE, request_budget=(cfg.get("budget").record() if cfg.get("budget") is not None else None), t_events=w.t_events, t_counts=dict(counts), stopped=stopped, attempts=attempts,
        out_of_scope=CAT.OUT_OF_SCOPE_NOTE, guarantee="proof for the admission rows under MODEL; Theta_t from the weigh = sampled (calibration n = 20 per task)"))
    if final_pd.get("failure_modes") is not None:                            # schema v3 plans only (a v2 record is unchanged); graded = the LAST admission grade of the final plan
        from world_model.v2.proposer import prompt as _PR
        rec["failure_modes"] = clean(dict(list=final_pd["failure_modes"], graded=w.grade, prompt_version=_PR.PROMPT_VERSION,
                                          ungraded=[dict(attempt=r["attempt"], graded=None, ungraded_stage=a.get("stage")) for r in reasks for a in (r.get("rejected_attempts") or [])]))   # owner 11-23: rejected (parse/schema/compile/planner) attempts have no rows: not graded
    rec["wall_s"] = round(time.time() - w.t0, 1)
    return rec


def has_pregrasp(c: Ctx):
    """True when the run starts with a grasp step: the plan has one and the episode starts free (arms at the travel pose, nothing welded)."""
    wp = c.plan.get("wp")
    return bool(wp is not None and getattr(wp, "grasp", ()) and not getattr(c.ep, "grasped", True))


def _phase_pregrasp(c: Ctx):
    """11-20 B5, before the first probe: pre-grasp base drive -> grasp (plans with a grasp step only).  The rows first (adapters/grasp_rows: the drive swept with the plan's arms pose and the crate a
    static obstacle, the unloaded tip row, the approach + hold clearance at every base pose of the MEASURED end-pose error box); a failing row refuses with its evidence and NOTHING moves.  Then the
    executed approach and grasp (carry.run_segments part="pre": base move, servo to the hold, claw close, weld).  -> dict(records, rows_ok, ran, refused (None | str), refused_by, run (the run record)).
    A grasp step the servo did not reach (executor: 1 mm / 1 deg, ASSUMED) stops safe, never welds."""
    wp = c.plan["wp"]
    if c.pre_rows is not None:
        recs = c.pre_rows(check_world(c), wp, c.task)
    else:
        from world_model.v2.backends import grasp_rows as GR
        recs = GR.pre_records(check_world(c), wp, task=c.task, card_path=c.grasp_card, unloaded_card_path=getattr(c, "unloaded_card", None))
    bad = [r for r in recs if not r.get("admitted")]
    pre = dict(records=clean(recs), rows_ok=not bad, ran=False, refused=None, refused_by=None, run=None)
    if bad:
        pre.update(refused="pre-grasp rows: " + "; ".join(str(r.get("refusal"))[:300] for r in bad), refused_by="pre_grasp_rows")
        return pre
    rp = dict(segments=[])
    run = CR.run_segments(c.ep, rp, branch_backups=False, part="pre")
    pre.update(ran=True, run=clean(dict(segments=run["segments"], grasp=run.get("grasp"), refused=run.get("refused"), end_in_R=run.get("end_in_R"))))
    if run.get("refused"):
        pre.update(refused=run["refused"], refused_by="grasp")
    elif any(sg["nominal"]["viol"] for sg in run["segments"]):
        v = next(sg["nominal"]["viol"] for sg in run["segments"] if sg["nominal"]["viol"])
        pre.update(refused=f"U during the pre-grasp phase: {v}", refused_by="pre_grasp_U")
    elif not getattr(c.ep, "grasped", False):
        pre.update(refused="the grasp step did not run", refused_by="grasp")
    return pre


def _pregrasp_refusal(c: Ctx, pre):
    """the record of a run that refused in the pre-grasp phase (no probe, no carry; a failed row moved nothing, a failed grasp stopped safe with nothing welded)."""
    ep = c.ep
    okR, whyR = ep.in_R()
    rec = dict(task=c.task, i=c.i, seed=c.seed, outcome="refused_pre_grasp", refused_by=pre["refused_by"], decision=dict(action="refuse (" + str(pre["refused_by"]) + ")", a_admit=None,
               refused_by=pre["refused_by"], why=pre["refused"]), pre=pre, grasp=(pre.get("run") or {}).get("grasp"), base_cmd=None, base_rows=None, probe_viol=None, theta_sound=None,
               refuse_end_in_R=[okR, whyR], any_U=bool(ep.track["viol"]), uncertified=False, recovery=None, recovery_bad=False, v2=None, wall_s=0.0,
               robot="pre-grasp refusal: no weld was made" + ("; no motion executed (a row failed)" if not pre["ran"] else "; the arms were stopped where the servo ended (claws open)"))
    return rec


def run_world(c: Ctx):
    """geometry mode (Ctx.check_world set): the whole run inside ONE BR.use_backend(adapters.geom_world) (G1 design 2.4; restored on return AND on an exception); else _run_world unchanged."""
    if c.check_world is None:
        return _run_world(c)
    import importlib
    from world_model.v2.backends import base_route as BR
    if hasattr(c.ep, "check_world"):
        c.ep.check_world = c.check_world                                 # CarryEpisode.plan_inputs() reads the set too
    with BR.use_backend(importlib.import_module("world_model.v2.backends.geom_world")):
        return _run_world(c)


def _run_world(c: Ctx):
    """-> rec (the record of the fixed-base job, plus rec["v2"] and the table-behind fields the caller adds).
    Phases: [pre-grasp: rows -> base drive -> grasp, plans with a grasp step only] -> per attempt (_phase_probe -> _phase_admit -> _phase_reask) -> _settle_t4 -> _phase_record -> _phase_carry | _phase_refuse -> _phase_finish."""
    pre = None
    if has_pregrasp(c):
        pre = _phase_pregrasp(c)
        if pre["refused"] is not None:
            return _pregrasp_refusal(c, pre)
    w = _start(c)
    w.pre = pre
    while True:
        if _phase_probe(w):                                              # T3: contradictory readings stop the run
            break
        if not _phase_admit(w):                                          # admitted by Rule 1, or refused with no re-ask
            break
        if not _phase_reask(w):                                          # no new plan: the loop ends
            break
    _settle_t4(w)
    w.pr = w.weigh.probe
    if c.dry:
        return _dry_record(w) if w.pre is None else dict(_dry_record(w), pre=w.pre)
    _phase_record(w)
    if w.pre is not None:
        w.rec["pre"] = w.pre
        w.rec["grasp"] = (w.pre.get("run") or {}).get("grasp")
    if w.admitted:
        _phase_carry(w)                                                  # (seam: the escalation hook goes in/after this phase)
    if not w.admitted:
        _phase_refuse(w)
    return _phase_finish(w)


# ------------------------------------------------------------------------------------------------------------------ jobs
def is_v2(plan):
    pd = (plan or {}).get("plan_dict")
    return bool(pd) and "phenomena" in pd and "probes" in pd


def fixed_job(args, method=None, adaptive=True, make_skills=None, rule1=None, path_rows=None, check_world=None):
    """args = (task, i, eps_lo, eps_free, plan): the schema-v2 counterpart of runs/probe_run._e2e_job (fixed base).  Never raises."""
    task, i, eps_lo, eps_free, plan = args
    seed = P._seed("e2e", task, i)
    t0 = time.time()
    try:
        w = P._world(task, seed)
        ep = P._episode(w, plan["wp"])
        ctx = Ctx(task=task, pt=task, i=i, seed=seed, ep=ep, world=w, plan=plan, eps_lo=eps_lo, eps_free=eps_free,
                  static=lambda lo, hi, wp, w_=w: P.static_interval(task, lo, hi, w_, wp=wp), cmax=lambda wp, w_=w: P.c_admit_max(task, wp=wp, world=w_),
                  check=lambda pl, w_=w: PC.compile_plan(pl, task, world=w_), method=method, adaptive=adaptive, make_skills=make_skills, rule1=rule1,
                  path_rows=path_rows, check_world=check_world)               # path_rows: test hook (None = planned_path_rows, the real rows)
        return run_world(ctx)
    except Exception as e:
        import traceback
        return dict(task=task, i=i, seed=seed, outcome="error", error=repr(e), tb=traceback.format_exc()[-800:], wall_s=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------- re-admission after a landing (runtime_rules' escalation hook calls it)
def _is_start(c, ld) -> "str | None":
    """None when the landing equals the start the planning world (the pipeline's closures, compile's task_spec) is built for; else the reason it does not."""
    from world_model.v2.runs.carry import runtime_rules as RR
    from world_model.v2.backends import base_route as BR
    w = check_world(c)
    if geo_mode(c):                                     # G5 leak fix: the start point of the SET (GeomWorld.point(): interval midpoints), never the truth world's obj_xy
        ox, oy = (float(v) for v in BR.default_backend().object_box(w)["xy"][:2])
    else:
        ox, oy = (float(w.obj_xy[0]), float(w.obj_xy[1]))
    dxy = float(np.hypot(ld["obj_xy"][0] - ox, ld["obj_xy"][1] - oy))
    if dxy > RR.START_TOL_M:
        return f"the object landed {dxy * 1e3:.1f} mm from its start xy (> RR.START_TOL_M {RR.START_TOL_M * 1e3:.0f} mm, ASSUMED): planning from a moved start needs the per-world closures (Ctx.static / cmd / path_rows / compile start) rebuilt for the landed world; not built"
    if "counter" not in ld["supports"] and ld["supports"] != []:
        return f"the object rests on {ld['supports']}, not on its start support 'counter': compile_plan starts every plan on the counter; not built"
    if not ld["supports"]:
        return "the object touches no known support"
    return None


def replan_from_rest(c, ep, pend=None, run_state=None, cum=None) -> dict:
    """D5a: the plan of a ready call-back reply, planned from the LANDED state and admitted by the normal pipeline (compile -> coverage -> static -> base command -> planned-path rows -> Rule 1,
    probe_select._phase_admit on a state built from the landed episode; no probing, no re-ask).  -> dict(ok, done, why, landed, admission, [segments, certs, handles, pre_phases, plan_id]).
    done: the landed object is already at the goal (no admission run).  ok False: refused, `why` says by what (the run stays at rest).
    Supported landing: back at the start support and start xy (within RR.START_TOL_M), base at its start pose.  Anything else is refused with that reason (needs compile / prompt / closures changes)."""
    from world_model.v2.runs.carry import runtime_rules as RR
    from world_model.v2.proposer import schema as S
    from world_model.v2.proposer.skills import catalog as CAT
    out = dict(ok=False, done=False, why=None)
    if geo_mode(c):                                     # G5 / design 3.7 v1: the re-measure after a slip / regrasp is not built in geometry mode; refuse, recorded (the run stays at rest)
        out.update(refused_by=RR.GEO_REMEASURE_NOT_BUILT, why="geometry mode: re-measuring the geometry after a slip / regrasp (D5a) is not built (refused_by geo_remeasure_not_built)")
        return out
    try:
        ld = out["landed"] = RR.landed_state(ep)
    except Exception as e:
        out["why"] = f"landed state not readable: {e!r}"
        return out
    if ld["at_goal"]:
        out.update(done=True, why="landed at the goal")
        return out
    why = _is_start(c, ld)
    if why is None and ld["base_pose"] is not None:
        from world_model.v2.backends import base_route as BR
        p0 = np.asarray(BR.default_backend().start_pose(check_world(c)), float)
        p1 = np.asarray(ld["base_pose"], float)
        if float(np.hypot(*(p1[:2] - p0[:2]))) > RR.START_TOL_M or abs(float(p1[2] - p0[2])) > RR.START_TOL_RAD:
            why = f"the base is not at its start pose (moved {np.hypot(*(p1[:2] - p0[:2])) * 1e3:.1f} mm, {abs(p1[2] - p0[2]):.3f} rad): planning from a moved base needs the base start pose of the world rebuilt; not built"
    if why is not None:
        out["why"] = why
        return out
    pd = None if pend is None else pend.plan
    if pd is None:
        out["why"] = "no reply plan"
        return out
    if getattr(ep, "planner", "scripted") != "closed_chain":
        out["why"] = "the episode does not run the closed_chain planner"
        return out
    base = run_state
    try:
        cp = c.check(pd)                                                  # compile (validation + planner build); raises PlanRejected
    except S.PlanRejected as ex:
        out["why"] = f"compile: {ex.stage}: {'; '.join(map(str, ex.reasons))}"[:600]
        return out
    except Exception as ex:
        out["why"] = f"compile crashed: {ex!r}"[:300]
        return out
    cum_ = cum if cum is not None else (None if base is None else base.cum)
    if cum_ is None:
        from world_model.v2.proposer import probing as PB
        cum_ = PB.ProbeRun(theta_t={FIELD: tuple(float(x) for x in P.prior_contents(c.pt))})
    w = _RunState(c=c, t0=time.time(), task=c.task, pt=c.pt, ep=ep, e=(base.e if base is not None else P.empty_mass(c.pt)), c0=(base.c0 if base is not None else tuple(P.prior_contents(c.pt))),
                     phi=CAT.phi(c.task), cfg=(base.cfg if base is not None else (c.plan.get("proposer") or {})), M=(base.M if base is not None else P.true_mass(ep)), weigh=None, skills={},
                     cur_pd=pd, cur_wp=cp.wp, first_wp=cp.wp, seen={pd.get("plan_id")}, cum=cum_, mode=None)
    w.k, w.cur_cp, w.run = 0, cp, SimpleNamespace(readings=[])
    w.att = dict(attempt=0, plan_id=pd.get("plan_id"), phenomena=pd["phenomena"], probes=list(pd["probes"]))
    try:
        again = _phase_admit(w)
    except Exception as ex:
        out["why"] = f"admission crashed (fail closed): {ex!r}"[:300]
        return out
    out["admission"] = clean(dict(decision=w.decision, rule1=w.att.get("rule1"), path_rows_failing=(w.decision or {}).get("path_rows_failing"), coverage=w.att.get("coverage")))
    if again or w.r1_final is None or (w.decision or {}).get("a_admit") is None:
        out["why"] = f"refused by {(w.decision or {}).get('refused_by') or 'the checkers'}: {(w.decision or {}).get('action')}"
        return out
    r1 = w.r1_final
    wp_now = w.wp_run if c.behind else cp.wp
    ep.wp, ep.cc = wp_now, None
    dec = w.decision
    ep.set_belief(0.5 * (dec["contents"][0] + dec["contents"][1]), a_plan=dec["a_admit"])
    from world_model.v2.planners.closed_chain import ClosedChainPlanner
    from world_model.v2.core.types import SkillCall
    plan = ClosedChainPlanner().plan(None, SkillCall("carry_task", dict(task=ep.task, a_plan=ep.a_plan)), SimpleNamespace(episode=ep))
    key0 = next((k for k in getattr(ep, "stored", {}) if str(k).startswith("start_")), None)
    if key0 is None:
        out["why"] = "no stored grasp pose to regrasp from"
        return out
    out.update(ok=True, segments=list(plan.segments), certs=RR.certs_from_rule1(r1["recs"]), plan_id=pd.get("plan_id"),
               handles=dict(rule4=RR.rule4_hook(c.task, wp_now, float(r1["a"]), tilt=r1.get("tilt"), world=check_world(c))),
               pre_phases=[("to", key0, RR.REGRASP_T_S), ("hold", 0.3), ("weld", True), ("hold", 0.3)], why="admitted")
    return out
