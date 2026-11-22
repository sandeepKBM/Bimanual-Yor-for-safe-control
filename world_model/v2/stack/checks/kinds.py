"""stack/checks/kinds.py -- the fixed failure kinds of the proposer's `failure_modes` list (USER 11-22, schema v3).  PURE data: no physics, no adapters import.

One kind per physical failure; each checker row name maps to one kind through kind_of(row_name).  Rows that are not a physical failure are NON_FAILURE (never graded).
The table is the owner's appendix of docs/status/failure_modes_plan_2026-11-22.md (wave-0 row search).  `checks` is what the failure is, in physical words (shown in the
prompt's kinds card: mechanism and unit, no advice); `unit` is the unit of the row margin; `source` = "file:function" of the main row producer (under world_model/v2/).
Parameterised names the search could not resolve are caught by stack/tests/test_kinds_registry.py on reference runs (wave 2).
"""
from __future__ import annotations

import re

NO_ROW = "no_row"            # a failure the model names that no checker row covers (the entry then gives a `name`)

KINDS = {
    "arm_torque":   dict(checks="an arm joint needs more torque than its limit allows while carrying the object and its contents, in a pose or during a motion",
                         unit="utilisation (torque over limit)", source="stack/checks/payload.py:torque_row"),
    "claw_force":   dict(checks="the vertical force one claw must hold under the object's weight and acceleration exceeds the claw's force limit",
                         unit="N", source="stack/checks/base_motion.py:claw_dynamic_row"),
    "base_tip":     dict(checks="the combined centre of mass of robot and load leaves the polygon of the wheel contacts while the base accelerates, so the base tips",
                         unit="m (distance inside the wheel polygon)", source="stack/checks/base_tip.py:tip_row"),
    "open_content": dict(checks="liquid or loose items on an open object are thrown out because the horizontal acceleration is above the spill limit",
                         unit="m/s^2", source="stack/checks/open_content.py:open_content_row"),
    "object_tilt":  dict(checks="the carried object tilts past its tilt limit while it is accelerated",
                         unit="deg", source="stack/checks/tilt.py:tilt_row"),
    "support":      dict(checks="the object's footprint does not lie on the support it is set down on (or lands on, if the motion stops early), or its centre of mass is outside that footprint",
                         unit="m (distance inside the support)", source="stack/checks/support.py:support_row"),
    "collision":    dict(checks="the object, an arm or the robot body comes closer than the minimum clearance to another body or to the scene along the motion or the base sweep",
                         unit="m", source="stack/checks/collision.py:swept_clearance_row"),
    "joint_limits": dict(checks="a joint position or joint speed along the motion is outside the arm's limits",
                         unit="rad or rad/s", source="adapters/rule1_contents.py (joint rows)"),
    "reach":        dict(checks="the claws cannot reach a required pose: no arm configuration inside the joint limits exists, or the path between poses is not connected",
                         unit="m or rad (pose error)", source="stack/planners/closed_chain.py (PlanRefused reasons)"),
    "closed_chain": dict(checks="the two claws and the object form a closed chain whose loop constraint cannot be kept along the motion",
                         unit="m (loop error)", source="stack/planners/closed_chain.py"),
    "grasp":        dict(checks="the claws cannot close on the object's tabs, approach them, or hold the object after closing",
                         unit="m or N", source="adapters/grasp_rows.py:grasp_capture / grasp_approach / grasp_hold"),
    "base_stop":    dict(checks="when the base has to stop during a step, its stopping distance and stopping state are not safe along the route, at rest, in recovery or for the later steps",
                         unit="m", source="stack/checks/base_stop.py"),
    "recovery":     dict(checks="a recovery skill, run when a step is abandoned, is not safe or not executable on some world of the set",
                         unit="rate of failing worlds", source="stack/checks/dynamic.py:family_row"),
    "base_route":   dict(checks="the base route is malformed, outside the allowed ranges, or has no drivable plan",
                         unit="m or deg", source="stack/planners/base_route.py"),
    "timing":       dict(checks="no time parametrisation of the path keeps the joint speeds and accelerations inside their limits",
                         unit="s", source="stack/planners/closed_chain.py (toppra)"),
    "goal":         dict(checks="the object ends farther from the task goal than the goal tolerance, or the plan has the wrong shape to reach the goal",
                         unit="m", source="stack/checks/plan_shape.py"),
}

# kind -> exact row names, then prefixes (the part of a row name before "[", "." or ":"), from the owner's appendix.
_NAMES = {
    "arm_torque": ("torque_payload", "rest_payload", "base_torque", "base_stop.torque", "base_stop.landing_hold", "hold_poses", "stop", "hold_after_stop", "retrace", "advance",
                   "decel_to_target"),
    "claw_force": ("claw_dynamic", "claw_payload"),
    "base_tip": ("base_tip", "pre_base_tip_unloaded", "base_stop.tip"),
    "open_content": ("open_content", "base_open_content", "base_stop.open_content"),
    "object_tilt": ("obj_tilt",),
    "support": ("support_dest", "landing", "landing.not_supported", "base_stop.goal_support"),
    "collision": ("collision", "base_sweep", "base_sweep_pre", "pre_base_sweep", "base_stop.continuation", "approach_clearance", "roof_clearance", "base_height"),
    "joint_limits": ("joint_pos", "joint_speed", "retreat_speed"),
    "reach": ("reach", "unreachable", "grasp_unreachable", "disconnected", "fk", "no in-limit solution", "approach_standoff", "approach_via", "approach_rrt", "retreat"),
    "closed_chain": ("closed_chain",),
    "grasp": ("grasp_capture", "grasp_approach", "grasp_hold"),
    "base_stop": ("base_stop", "base_stop.in_route", "base_stop.at_rest", "base_stop.recovery", "base_stop.next_step"),
    "recovery": ("dynamic", "R_K", "not_executable"),
    "base_route": ("base_route_form", "base_route_range", "base_plan"),
    "timing": ("toppra",),
    "goal": ("goal", "plan_shape"),
}
assert set(_NAMES) == set(KINDS), set(_NAMES) ^ set(KINDS)

NON_FAILURE = ("coverage", "probe_rung", "missing_card", "theta_t", "rule1", "U", "R", "compile", "plan_geometry", "plan_timing", "plan", "static_action", "a_le_a_admit", "no motion")

_EXACT = {n: k for k, names in _NAMES.items() for n in names}
assert len(_EXACT) == sum(len(v) for v in _NAMES.values()), "a row name is listed under two kinds"
_PREFIX_SPLIT = re.compile(r"[\[.:]")


def kind_of(row_name):
    """the kind of a checker row name, or None (a NON_FAILURE name, or a name not in the table).  Order: a merged row "program/leaf" is read by its leaf; the exact name; the
    prefix before "[" / "." / ":" (so "landing[hold]" -> support, "dynamic[0.5]" -> recovery, "R_K[goal]" -> recovery, "base_stop.tip" stays base_tip because exact names come
    first); a name that is only "<something>:<NON_FAILURE>" (e.g. "rule1:coverage", "x:theta_t") -> None; a leaf holding the word "torque" as a whole word -> arm_torque."""
    if not isinstance(row_name, str) or not row_name.strip():
        return None
    leaf = row_name.strip().split("/")[-1]
    if leaf in NON_FAILURE:
        return None
    if leaf in _EXACT:
        return _EXACT[leaf]
    pre = _PREFIX_SPLIT.split(leaf)[0]
    if pre in NON_FAILURE:
        return None
    if pre in _EXACT:
        return _EXACT[pre]
    tail = leaf.rsplit(":", 1)[-1]
    if tail != leaf and tail in NON_FAILURE:
        return None
    if re.search(r"(?<![A-Za-z])torque(?![A-Za-z])", leaf):
        return "arm_torque"
    return None


def kind_ids():
    """the ids a failure-mode entry may use: the kinds, then NO_ROW."""
    return tuple(KINDS) + (NO_ROW,)


def card():
    """the kinds card shown to the proposer (JSON-able; mechanism = `checks` and `unit` only, no advice, no source), deterministic.  {kind: {checks, unit}} for every kind in KINDS."""
    return {k: dict(checks=v["checks"], unit=v["unit"]) for k, v in KINDS.items()}
