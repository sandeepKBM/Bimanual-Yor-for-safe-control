"""stack/skills/robot_card.py -- the robot card: what the robot is and what limits it, from first principles, for the proposer's prompt.  SIMULATION ONLY.   (11-20, plan series A1b)

    render(facts) -> dict(id, kind, mechanism, inputs, changes, limits, cannot)       the same five fields as every skill card (stack/skills/catalog.py SkillCard)
    load_facts()  -> {name: dict(value, unit, tag, src)}                              from adapters/robot_facts.py by a lazy import string

The stack core imports no physics: the facts come from the adapter (the same lazy-import pattern as stack/planners/base_route.py default_backend()).  Every number in the card is a
{placeholder} filled from `facts` or a limit entry read from `facts`; there is no number in this file.  USER 11-20: mechanism, inputs, what it changes in the robot's own state,
physical limits with their tag, what it cannot do; no examples, no advice.

Template helpers shared with catalog.py:  fmt(template, facts) fills {name} placeholders; limit(name, facts) builds one limit entry (value, unit, tag, src).
"""
from __future__ import annotations

import json


def load_facts():
    """the facts of adapters/robot_facts.py (each value read from its source now), resolved by name through core/registry FACTS: stack/ never imports adapters."""
    from world_model.v2.core import registry as RG
    return RG.get("facts", "robot")()


def _show(v):
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_show(x) for x in v) + "]"
    if isinstance(v, dict):
        return json.dumps({k: _show(x) if not isinstance(x, (int, float, str)) else x for k, x in v.items()}, sort_keys=True)
    return str(v)


class _Ctx(dict):
    def __missing__(self, k):
        raise KeyError(f"card template placeholder {{{k}}} has no fact")


def context(facts):
    """{fact name: text of its value} + derived counts, for str.format_map."""
    c = _Ctx({n: _show(f["value"]) for n, f in facts.items()})
    rng = sorted(n for n in facts if n.startswith("arm_joint") and n.endswith("_range_rad"))
    c["arm_joint_count"] = str(len(rng))
    c["base_level_names"] = "L1, L2, L3"
    return c


def fmt(x, facts):
    """fill {placeholders} in a string, or in every string of a (nested) list / dict."""
    if isinstance(x, str):
        return x.format_map(context(facts)) if "{" in x else x
    if isinstance(x, (list, tuple)):
        return [fmt(v, facts) for v in x]
    if isinstance(x, dict):
        return {k: fmt(v, facts) for k, v in x.items()}
    return x


def limit(name, facts, note=None):
    """one limit entry from the fact `name`: dict(name, value, unit, tag, src) (+ note)."""
    f = facts[name]
    d = dict(name=name, value=f["value"], unit=f["unit"], tag=f["tag"], src=f["src"])
    if note:
        d["note"] = note
    return d


ARM_RANGES = tuple(f"arm_joint{i}_range_rad" for i in range(1, 8))

_LIMITS = (ARM_RANGES + ("arm_joint_speed_deg_s", "arm_joint_torque_limit_Nm", "arm_payload_kg_per_arm", "arm_reach_m",
                         "arm_plan_joint_accel_limit_rad_s2", "arm_plan_accel_ramp_s",
                         "claw_nut_force_N", "claw_nut_travel_m", "claw_jaw_angle_max_rad", "claw_jaw_gap_open_m", "claw_jaw_gap_closed_m",
                         "claw_handle_thickness_m", "claw_grasp_clearance_per_side_m",
                         "base_level_L1", "base_level_L2", "base_level_L3", "base_yor_max_vel", "base_yor_max_accel", "base_steer_rate_max_rad_s",
                         "base_measured_peak_accel_by_level"))

MECHANISM = (
    "Two NERO arms with {arm_joint_count} revolute joints each stand on the torso of a four-wheel swerve base. Each joint has a motor that applies a joint torque. The arm "
    "controller turns a planned joint trajectory into joint torques: for every joint it computes the torque that would make the joint follow the reference exactly (torque = "
    "inertia x acceleration + bias forces), plans the joint accelerations over a short horizon, and keeps every joint inside its torque limit and its joint-speed limit. The "
    "controller has no collision or clearance check of its own. Each arm ends in a NYU gripper (claw): two hinged jaws closed by a lead screw whose nut is driven by one motor; the "
    "jaws close on a tab or handle of the object, and the nut force is the claw's actuator limit. In the simulation a closed claw is a rigid weld between the claw and the object, "
    "so the object does not slip in the claws. The two claws hold the object at its two tabs, so the two arms move the object together. The base has four wheel modules; each module "
    "steers (position servo) and drives (velocity servo), so the base translates in any direction and turns in place. The robot reads its own joint positions and the joint "
    "torques of its arms; every other piece of information comes from the scene facts, the images attached to a request and probe readings.")

INPUTS = [dict(name="plan steps", type="list of skill calls",
               range="the only commands: the arguments listed on each skill card; there is no joint-target, joint-torque, speed, acceleration or claw-force argument")]

CHANGES = ("The positions of the {arm_joint_count} joints of each arm, the opening of each claw (open, or closed on the object), the base pose (x, y, yaw in the world frame), and "
           "what the claws hold.")

CANNOT = [
    "command joint torques, joint speeds, accelerations or claw force; the checker chooses the speed and the acceleration of a plan",
    "move the two arms independently: an arm step moves the object, both claws move with it, and the object keeps its orientation (it stays level)",
    "run two steps at the same time: steps run one after another, and during a base move the arm joints hold their reference positions",
    "put a joint outside its range: a plan whose arm poses need it is refused by the planner",
    "sense the inside of the object, the force with which the claw squeezes, or any contact except through the joint torques it reads; the squeeze force of the real claw is unknown (ASSUMED until measured)",
]


def render(facts=None):
    """-> the robot card dict (five fields + id, kind) with every number read from `facts` (default: load_facts())."""
    facts = facts if facts is not None else load_facts()
    return dict(id="robot", kind="robot", mechanism=fmt(MECHANISM, facts), inputs=fmt(INPUTS, facts), changes=fmt(CHANGES, facts),
                limits=[limit(n, facts) for n in _LIMITS], cannot=list(CANNOT))
