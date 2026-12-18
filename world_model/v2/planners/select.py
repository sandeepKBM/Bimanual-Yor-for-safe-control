"""planners/select.py -- ordered planner selection (design section 5, USER 2026-12-06: the list is per task in its YAML (`planners:`), a run config may override it, the VLM never names a planner).  SIMULATION ONLY.

plan_with(task, goals, ws=, sim=, theta=, opts=, planners=None) -> (plan, record)
    order  = `planners` (a run config's override) else TaskDef.planners; empty -> ValueError (no silent default)
    walk   the first planner whose capabilities cover the goals plans (plan_goals); not covered -> skipped with the reason; PlanRefused -> next planner
    record = dict(task, order, used, refusals=[dict(planner, stage "capability" | "plan", reason, info)])  (also plan.provenance["planner_select"])
    none   -> PlanRefused listing every refusal (info["refusals"]); never a substitute plan
Planners come from core/registry.PLANNERS (a new planner is added by registering it); the object must implement core.types.GoalPlanner.
"""
from __future__ import annotations

from world_model.v2.core import registry as RG
from world_model.v2.core import tasks as TK
from world_model.v2.core.types import PlanRefused


def planner_order(task, planners=None) -> tuple:
    order = tuple(planners) if planners else tuple(TK.task(str(task)).planners)
    if not order:
        raise ValueError(f"{task}: no planner list (TaskDef.planners is empty and the run config gave none)")
    return order


FAILURE_INFO_KEYS = ("refused_info", "workers", "parts_done", "detail")   # JSON-safe failure information kept whole (backends/failure_record.py reads it); every other non-scalar is dropped


def _info(e):
    return {k: v for k, v in (getattr(e, "info", None) or {}).items() if isinstance(v, (str, int, float, bool, type(None))) or k in FAILURE_INFO_KEYS}


def plan_with(task, goals, *, ws=None, sim=None, theta=None, opts=None, planners=None, make=None):
    """see the module doc.  make(name) -> planner instance (default: RG.get("planners", name)())."""
    order = planner_order(task, planners)
    make = make or (lambda n: RG.get("planners", n)())
    refusals = []
    opts = {"task": task, **(opts or {})}
    for name in order:
        pl = make(name)
        ok, why = pl.capabilities().covers(list(goals))
        if not ok:
            refusals.append(dict(planner=name, stage="capability", reason=why, info={}))
            continue
        try:
            plan = pl.plan_goals(ws, goals, sim, theta, opts)
        except PlanRefused as e:
            refusals.append(dict(planner=name, stage="plan", reason=str(e), info=_info(e)))
            continue
        rec = dict(task=str(task), order=list(order), used=name, refusals=refusals)
        plan.provenance["planner_select"] = rec
        return plan, rec
    raise PlanRefused(f"no planner of {list(order)} planned the goals: " + " | ".join(f"{r['planner']} ({r['stage']}): {r['reason']}" for r in refusals), reason="no_planner",
                      order=",".join(order), refusals=refusals)
