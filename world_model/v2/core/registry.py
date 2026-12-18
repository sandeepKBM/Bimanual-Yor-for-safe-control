"""core/registry.py -- name -> "module:attr" import strings per component kind, resolved lazily by get(kind, name).  SIMULATION ONLY.

None = placeholder (not built yet): get() raises NotImplementedError.  Add an entry here when a component lands; no component imports another
by path, so universes/skills/planners stay swappable from an EvalSpec.
"""
from __future__ import annotations

import importlib

UNIVERSES = {
    "democ": "world_model.v2.envs.universes.democ:DemoCUniverse",
    "pot": "world_model.v2.envs.universes.pot:PotUniverse",
    "house": None,    # placeholder: not built
}
SKILLS = {
    "pregrasp": "world_model.v2.backends.skills.pregrasp:PreGrasp",
}
MEASURE = {                        # measuring skills of the probe-selection build (11-09): id -> adapter class; None = design only (skills/catalog.py status "design")
    "weigh": "world_model.v2.backends.skills_contents:Weigh",      # adapter layer (drives the carry sim); lands in build step 3
    "hold_moment": None,
    "shake_listen": None,
    "watch_item": None,
}
PLANNERS = {"hpp": "world_model.v2.planners.hpp_planner:HPPPlanner"}
RUN_PLANNERS = tuple(PLANNERS)      # USER 2026-12-09 "HPP only": the planners a run (geometry loop, carry episode, task YAML `planners:`) may name
RETIRED_PLANNERS = {"scripted": "3815f52", "closed_chain": "3815f52", "approach": "3815f52"}      # deleted planners: name -> the last commit whose run path ran it (git history is the way back)


def retired_message(name):
    return (f"planner {name!r} is deleted: HPP is the only carry planner (USER 2026-12-09); the last commit whose run path ran it is {RETIRED_PLANNERS[name]} "
            f"(git checkout {RETIRED_PLANNERS[name]} to reproduce such a run); the planners are {RUN_PLANNERS}")


TARGET_PROPOSERS = {                # Rule 4 target proposers: class(task, allow_set_down) -> callable(state, theta_t, failing_rows) -> [Target]
    "mock": "world_model.v2.proposer.mock:MockTargetProposer",
}
FACTS = {                           # fact tables the skill cards render: name -> function() -> {key: (value, unit, tag, src)}
    "robot": "world_model.v2.proposer.robot_facts:facts",
    "weigh_residuals": "world_model.v2.proposer.robot_facts:weigh_residuals",     # function(task) -> {"EPS_LO", "EPS_FREE": dict(value, unit, tag, src)}: the weigh residuals of the task's own calibration file
}
WORLD_LISTS = {                     # task world lists: name -> function(task, i) -> (seed, world)
    "table_behind": "world_model.v2.envs.table_behind.worlds:behind_world",
}
TRAY_FILTERS = {                    # tray_rep safety filters built on bridge/filters.Filter (tray_rep/bridge/filters.make_filter resolves these names)
    "F5": "world_model.v2.backends.tray_rep.sets.filter:F5SetFilter",                 # analytic set-reachability filter
    "F5P": "world_model.v2.backends.tray_rep.sets.vlmprior.filter:F5PFilter",        # F5 + synthetic VLM prior / online belief resistance set
}
CHECKERS = {                       # unified rows (11-09): each is a function returning checks.row.Row (see the module docstrings for the arguments)
    "payload": "world_model.v2.checks.payload:torque_row",
    "payload_rest": "world_model.v2.checks.payload:rest_row",
    "support": "world_model.v2.checks.support:support_row",
    "open_content": "world_model.v2.checks.open_content:open_content_row",
    "probe_rung": "world_model.v2.checks.probe_rung:rung_row",
    "plan_shape": "world_model.v2.checks.plan_shape:check",
    "dynamic": "world_model.v2.checks.dynamic:family_row",
    "tilt": "world_model.v2.checks.tilt:tilt_row",           # MISSING row (not built)
    "monitors_U": "world_model.v2.checks.monitors:u_row",
    "monitors_R": "world_model.v2.checks.monitors:recoverable",
    "admit": "world_model.v2.checks.admit:admit",
    "rule1_admit": "world_model.v2.checks.rule1:admit_step",
    "goal": "world_model.v2.backends.goal:check_goal",
}

_KINDS = {"universes": UNIVERSES, "skills": SKILLS, "measure": MEASURE, "planners": PLANNERS, "checkers": CHECKERS,
          "target_proposers": TARGET_PROPOSERS, "tray_filters": TRAY_FILTERS,
          "world_lists": WORLD_LISTS, "facts": FACTS}


def get(kind: str, name: str):
    """resolve registry[kind][name] to the object (class / function).  Imports lazily."""
    if kind not in _KINDS:
        raise KeyError(f"unknown registry kind {kind!r}; have {sorted(_KINDS)}")
    table = _KINDS[kind]
    if name not in table:
        raise KeyError(f"{kind}: unknown name {name!r}; have {sorted(table)}")
    spec = table[name]
    if spec is None:
        raise NotImplementedError(f"{kind}/{name} is a registered placeholder (not built yet)")
    mod, attr = spec.split(":")
    return getattr(importlib.import_module(mod), attr)


PLANNER_MODULES = {                # planner-side modules the lower layers (rows, the episode) read by name
    "hpp": "world_model.v2.planners.hpp_planner",
    "hpp_recovery": "world_model.v2.planners.hpp_recovery",     # plan_recovery(branch_state, goal) of an HPP carry plan (executor phase wb_recover); not a carry planner name
    "waypoint_plan": "world_model.v2.planners.waypoint_plan",   # WaypointPlan, planning_world; not a carry planner name
}
HPP_PROBLEM = "world_model.v2.backends.hpp_problem"          # adapter modules the HPP planner builds its problem from (planners/ may not import backends/)
HPP_BASE_BACKEND = "world_model.v2.backends.base_sweep"
EXECUTOR = "world_model.v2.executor.executor"      # the phase / segment loop (run_phases, run_segments)


def planner_module(planner):
    """the planner a caller passed in: a module (or any object with the planner's functions) is returned as given; a name resolves through
    PLANNER_MODULES.  Lower layers (rows, the episode) take the planner this way and never import planners/ by path."""
    if not isinstance(planner, str):
        return planner
    if planner in RETIRED_PLANNERS:
        raise ValueError(retired_message(planner))
    if planner not in PLANNER_MODULES:
        raise KeyError(f"planner_module: unknown planner {planner!r}; have {sorted(PLANNER_MODULES)}")
    return importlib.import_module(PLANNER_MODULES[planner])


def executor(ex=None):
    """the executor a caller passed in (a module with run_phases / run_segments), or the default one."""
    return importlib.import_module(EXECUTOR) if ex is None else ex


def names(kind: str) -> list[str]:
    return sorted(_KINDS[kind])
