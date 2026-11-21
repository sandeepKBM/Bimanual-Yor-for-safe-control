"""stack/proposer/prompt.py -- the system and user prompt of the proposer, per task.  SIMULATION ONLY.   (11-05)

(Schema v2, 11-09: no hidden-parameter table at all; phenomenon cards + measuring-skill cards instead.)
The prompt holds: the task instruction (destination = the TASK INPUT), the scene facts (supports, object size, grasp), the robot limits (config), the skill
vocabulary and the output format.  It holds NO hidden truth: no sampled world, no true contents mass / centre / fills, no prior box (bounds rule: the proposer
states its own belief B).  The text is deterministic (no times, no random ids), so the response cache replays offline.

Destinations: GOAL_DXY of stack/tasks.py (ASSUMED, user-confirmed 11-02) turned into a world xy -- the same destination the fixture plans reach, so
a model plan and the fixture plan are judged on one goal.  Goal tolerance GOAL_TOL_M = 0.03 m (decision 11-03 "goal tolerance 3 cm", ASSUMED).
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from world_model.v2.stack.proposer import schema as S

GOAL_TOL_M = 0.03                 # ASSUMED (11-03 handoff "goal tolerance 3 cm"): end xy of the plan vs the task goal xy


def _world(task, world=None):
    if world is not None:
        return world
    from world_model.v2.nero.contents import carry_cert as CC
    return CC.world_default(task)


def task_spec(task, world=None):
    """the task input: -> dict(instruction, start_xy, goal_xy, goal_support, goal_top, goal_tol_m, supports {name: dict(top, x, y)}, object {...}).  Frames: world."""
    from world_model.v2.nero.contents import objects as OB, scenes as SC
    from world_model.v2.stack.planners import closed_chain as CCP
    from world_model.v2.stack import tasks as TK
    if str(task) == "box_bookcase":
        return _task_spec_bookcase(task, world)
    if getattr(TK.TASKS.get(str(task)), "base", ""):
        return _task_spec_behind(task, world)
    w = _world(task, world)
    kind = CCP.kind_of(task)
    tops = SC.support_tops(w)
    gx, gy = TK.GOAL_DXY[kind]
    goal = [round(float(w.obj_xy[0] + gx), 4), round(float(w.obj_xy[1] + gy), 4)]
    goal_support = TK.of_kind(kind).goal_support if TK.of_kind(kind).goal_support in tops else "counter"
    sup = {k: dict(top=round(float(v["top"]), 4), x=[round(float(a), 4) for a in v["x"]], y=[round(float(a), 4) for a in v["y"]]) for k, v in tops.items()}
    if kind == "box":
        obj = dict(name="closed crate", footprint_xy_m=[w.box_outer[0], w.box_outer[1]], height_m=w.box_outer[2], empty_mass_kg=OB.BOX["mass"],
                   grasp="end tabs on the +y and -y sides, tab centre %.4f m above the support" % SC.GRASP_Z)
        text = (f"Carry the closed crate (it holds hidden contents) from where it stands on the counter and put it on the shelf at xy = ({goal[0]}, {goal[1]}) "
                f"(object centre), then let go.")
    elif kind == "tray":
        n = int(task[4:])
        obj = dict(name=f"serving tray with {n} mugs of coffee", footprint_xy_m=[OB.TRAY["lx"], OB.TRAY["ly"]], rim_height_m=OB.TRAY["rim_h"],
                   empty_mass_kg=OB.TRAY["mass"] + n * OB.CUP["empty"], mugs=dict(n=n, diameter_m=OB.CUP["D"], height_m=OB.CUP["H"], empty_kg_each=OB.CUP["empty"],
                                                                                 capacity_kg_each=OB.CUP["fill_max_kg"]),
                   grasp="end tabs on the +y and -y sides, tab centre %.4f m above the support" % SC.GRASP_Z)
        text = (f"Carry the serving tray with {n} mugs of coffee (the fill of each mug is hidden) from where it stands on the counter to the counter at "
                f"xy = ({goal[0]}, {goal[1]}) (object centre) and set it down there, then let go.  Do not spill.")
    else:
        r = SC.PS.ASSUMED["pan_radius"] + SC.PS.ASSUMED["pan_wall_t"]
        obj = dict(name="covered cooking pot with a loose lid", footprint_radius_m=round(float(r), 4), empty_mass_kg=round(float(SC.pot_empty_props()[0]), 3),
                   grasp="two side handles along the y axis (handle length %.2f m)" % SC.POT_HANDLE_LEN)
        text = (f"Carry the covered pot (it holds hidden contents) from where it stands on the counter to the counter at xy = ({goal[0]}, {goal[1]}) "
                f"(object centre) and set it down there, then let go.  The lid is loose: do not let it slide off.")
    obj["start_xy"] = [round(float(w.obj_xy[0]), 4), round(float(w.obj_xy[1]), 4)]
    obj["start_support"] = "counter"
    return dict(task=task, instruction=text, start_xy=obj["start_xy"], goal_xy=goal, goal_support=goal_support, goal_top=sup[goal_support]["top"],
                goal_tol_m=GOAL_TOL_M, supports=sup, object=obj)


def _task_spec_behind(task, world=None):
    """table-behind tasks (tray6_behind, box_behind; docs/status/table_behind_design_2026-11-09.md section 2 "Proposer prompt").  Goal = TaskDef.goal_dxy on TaskDef.goal_support
    (counter2), world frame.  Two counters with their world extents (MODEL: nero/base/scene mirror), the base start pose.  Skill facts (what base_move does, what the planner refuses) are in the skill cards, not here.  NO contents prior and no sanity ranges (user 11-08: skills supply numbers, the model names phenomena)."""
    from world_model.v2.nero.contents import objects as OB, scenes as SC
    from world_model.v2.stack import tasks as TK
    from world_model.v2.stack.planners import base_route as BR
    td = TK.task(str(task))
    be = BR.default_backend()
    w = world if world is not None else be.world_default(task)
    sup = {k: dict(top=round(float(v["top"]), 4), x=[round(float(a), 4) for a in v["x"]], y=[round(float(a), 4) for a in v["y"]],
                   **({"yaw_deg": round(float(np.degrees(v["yaw"])), 2)} if abs(v.get("yaw", 0.0)) > 0.0 else {})) for k, v in be.supports(w).items()}      # x / y = the AABB of an oriented top
    goal = [round(float(v), 4) for v in be.goal(w)["goal_xy"]]               # the world's goal (geometry backend), not start + a fixed offset
    p0 = be.start_pose(w)
    if td.kind == "box":
        obj = dict(name="closed crate", footprint_xy_m=[w.box_outer[0], w.box_outer[1]], height_m=w.box_outer[2], empty_mass_kg=OB.BOX["mass"],
                   grasp="end tabs on the +y and -y sides, tab centre %.4f m above the support" % SC.GRASP_Z)
        what = "the closed crate (it holds hidden contents)"
        tail = ""
    else:
        n = td.n_cups
        obj = dict(name=f"serving tray with {n} mugs of coffee", footprint_xy_m=[OB.TRAY["lx"], OB.TRAY["ly"]], rim_height_m=OB.TRAY["rim_h"],
                   empty_mass_kg=OB.TRAY["mass"] + n * OB.CUP["empty"], mugs=dict(n=n, diameter_m=OB.CUP["D"], height_m=OB.CUP["H"], empty_kg_each=OB.CUP["empty"],
                                                                                 capacity_kg_each=OB.CUP["fill_max_kg"]),
                   grasp="end tabs on the +y and -y sides, tab centre %.4f m above the support" % SC.GRASP_Z)
        what = f"the serving tray with {n} mugs of coffee (the fill of each mug is hidden)"
        tail = "  Do not spill."
    text = (f"Carry {what} from where it stands on counter 1 (xy = ({round(float(w.obj_xy[0]), 4)}, {round(float(w.obj_xy[1]), 4)}), object centre) to counter 2 BEHIND the robot, "
            f"at xy = ({goal[0]}, {goal[1]}) (object centre), on the support named \"counter2\", set it down there and let go.{tail}")
    obj["start_xy"] = [round(float(w.obj_xy[0]), 4), round(float(w.obj_xy[1]), 4)]
    obj["start_support"] = "counter"
    base = dict(start_pose_xy_yaw_deg=[round(float(p0[0]), 4), round(float(p0[1]), 4), round(float(np.degrees(p0[2])), 2)],
                note="pose of the base rotation centre",
                supports_world_frame_xy_m=dict(counter_1=sup["counter"], counter_2=sup["counter2"]))
    return dict(task=task, instruction=text, start_xy=obj["start_xy"], goal_xy=goal, goal_support=td.goal_support, goal_top=sup[td.goal_support]["top"],
                goal_tol_m=GOAL_TOL_M, supports=sup, object=obj, base=base)


def _task_spec_bookcase(task, world=None):
    """box_bookcase (USER 11-16): GOAL ONLY ("we do not need to tell what skills to use", "we should not give steps"): one goal sentence + map facts (supports, the
    bookcase boards' world extents, the base start pose, the crate size and grasp tabs).  No skill or step hints, no known-good route, no turning hint (the system
    prompt already lists the skills and their limits).  Images (torso camera) are attached by the caller (nero/contents/plan_images.py)."""
    from world_model.v2.nero.contents import objects as OB, scenes as SC
    from world_model.v2.stack import tasks as TK
    from world_model.v2.stack.planners import base_route as BR
    td = TK.task(str(task))
    be = BR.default_backend()
    w = world if world is not None else be.world_default(task)
    sup = {k: dict(top=round(float(v["top"]), 4), x=[round(float(a), 4) for a in v["x"]], y=[round(float(a), 4) for a in v["y"]],
                   **({"yaw_deg": round(float(np.degrees(v["yaw"])), 2)} if abs(v.get("yaw", 0.0)) > 0.0 else {})) for k, v in be.supports(w).items()}      # x / y = the AABB of an oriented top
    goal = [round(float(v), 4) for v in be.goal(w)["goal_xy"]]               # the world's goal (geometry backend), not start + a fixed offset
    p0 = be.start_pose(w)
    obj = dict(name="closed crate", footprint_xy_m=[w.box_outer[0], w.box_outer[1]], height_m=w.box_outer[2], empty_mass_kg=OB.BOX["mass"],
               grasp="end tabs on the +y and -y sides, tab centre %.4f m above the support" % SC.GRASP_Z,
               start_xy=[round(float(w.obj_xy[0]), 4), round(float(w.obj_xy[1]), 4)], start_support="counter")
    text = (f"Put the closed crate (it holds hidden contents) from counter 1 into the lower compartment of the two-level bookcase behind the robot, "
            f"with the crate centre at xy = ({goal[0]}, {goal[1]}) on the compartment's support (support name \"{td.goal_support}\"), and let go.")
    scene = dict(frame="world; metres; z up", base_start_pose_xy_yaw_deg=[round(float(p0[0]), 4), round(float(p0[1]), 4), round(float(np.degrees(p0[2])), 2)],
                 base_pose_note="pose of the base rotation centre",
                 supports_world_frame=dict(counter_1=sup["counter"], bookcase_lower_compartment_support=sup[td.goal_support]),
                 bookcase_boards_world_extents=be.obstacles(w) if hasattr(be, "obstacles") else None)
    return dict(task=task, instruction=text, start_xy=obj["start_xy"], goal_xy=goal, goal_support=td.goal_support, goal_top=sup[td.goal_support]["top"],
                goal_tol_m=GOAL_TOL_M, supports=sup, object=obj, base=scene)


def robot_limits():
    """the robot card (stack/skills/robot_card.py): mechanism, inputs, changes, limits (value, unit, tag, source), cannot.  Every number is read from its source by
    adapters/robot_facts.py (nero/config.py is the one source of arm and claw limits; nothing is copied into this file).  Thin wrapper kept for the callers."""
    from world_model.v2.stack.skills import robot_card as RC
    return RC.render()


def scene_facts(task, world=None):
    """everything the model may know about the scene (JSON-able, deterministic).  No hidden truth.  Schema v2 (default): no hidden-parameter table, no sanity ranges, no
    contents prior -- the phenomenon cards and the built-skill cards instead (skills/catalog.cards). """
    sp = task_spec(task, world)
    behind = task in S.BASE_TASKS
    if behind:
        frame = ("world frame, metres, z up.  The left arm holds the +y handle/tab, the right arm the -y one (at the start; they turn with the base).  Arm-step numbers "
                 "(lift, move, place) are world-frame translations of the object; the robot's +x axis is the world +x axis at the start and turns with the base (after a 180 degree turn the robot faces -x).")
    else:
        frame = "world frame, metres, z up.  Decreasing x moves the object toward the robot.  The left arm holds the +y handle/tab, the right arm the -y one."
    grasped = task in S.GRASP_TASKS
    common = dict(task=sp, robot=robot_limits(), frame=frame,
                  grasp=("At the start both claws are open and the object stands on its start support; the grasp step closes both claws on its tabs, and from then on each claw is rigidly welded "
                         "to its tab (ASSUMED: the closed claw is a rigid grasp).  The object stays level while it is carried." if grasped else
                         "Both claws are rigidly welded to the object at its handles/tabs for the whole motion (ASSUMED: grasping is not part of this task).  The object stays level."),
                  vocabulary=S.vocabulary(tuple(sp["supports"]), base=behind, grasp=grasped))
    from world_model.v2.stack.skills import catalog as CAT
    c = CAT.cards(task)
    return dict(common, phenomena=c["phenomena"], measuring_skills=c["skills"], skill_cards=CAT.skill_cards(task, ("step", "recovery")))


SYSTEM_V2 = """You are the high-level planner of a two-arm robot (two 7-DoF NERO arms) in a simulation. You write the plan; a separate low-level planner turns it into joint motions and a checker verifies it before anything moves. You never control joints.

The object holds hidden contents. You do NOT estimate any number about them. Instead you name the physical effects (phenomena) of the hidden contents that matter for this task, and say how each one is handled: measured by one of the robot's measuring skills, or not measurable. The robot's measuring skills produce the numbers; the checker uses them.

You must return ONE JSON object and nothing else (no prose outside it, no code fence needed). Format:
{"phenomena": [{"id": "<phenomenon id from the cards>", "why": "<one short sentence>", "handle": {"measure": "<measuring skill id>"}},
               {"id": "<phenomenon id from the cards>", "why": "<one short sentence>", "handle": {"unmeasurable": "<one short sentence: why no skill measures it>"}},
               {"id": "NEW", "name": "<short name>", "why": "<one short sentence>", "handle": {"unmeasurable": "<one short sentence>"}}],
 "probes": [{"skill": "<measuring skill id>"}, ...],
 "steps": [{"skill": "<name>", "args": {...}, "why": "<one short sentence>"}, ...],
 "recoveries": {"<step index>": [{"skill": "<recovery skill>", "args": {}}, ...], ...},
 "fallback": [{"skill": "<recovery skill>", "args": {}}, ...]}

Rules:
1. phenomena: list every effect of the hidden contents that could make this carry fail, using the phenomenon ids on the cards. A phenomenon that is not on the cards gets the id "NEW" and a "name". Each phenomenon appears once. Its handle is EITHER {"measure": <id of a measuring skill whose card lists this phenomenon under "measures">} OR {"unmeasurable": <reason>}. Name a skill only if its card says it measures that phenomenon; a plan that names a skill for a phenomenon it does not measure is rejected.
2. probes: the measuring skills to run before the carry, in the order to run them, each once. Every skill in probes must be the handle of at least one phenomenon, and every skill used as a handle must be in probes. The robot runs only the probes you list, and the checker may skip a probe that its own limits do not allow.
3. No number about the contents anywhere (no masses, no ranges, no positions): numbers are allowed only in the arguments of steps. A reply with a number outside step arguments is rejected.
4. steps: a sequence of SEGMENTS, one object-level motion each (lift, move, place), then release as the LAST step. Exactly one place, directly before release. Use only the skills and argument ranges listed in the scene facts. All numbers are metres in the world frame.
5. recoveries: for EVERY motion step (lift, move, place, and base_move where offered) give at least one recovery skill that is safe to run if the step has to be abandoned halfway (hold, retrace, set_down, let_go). Keys are the 0-based step indices as strings. Only the first recovery of a step is executed today; list the best one first. Letting go in the air drops the object. Recoveries take no "covers" field.
6. fallback: 1 to 3 recovery skills to run if the whole plan is not admitted (nothing has moved yet; the object is still on its start support).
7. The object must clear everything it passes over, must end within the goal tolerance of the task goal on the named support, and must never be dragged along a support: horizontal motion needs height above the support.
8. You do not set speeds or accelerations; the checker admits or slows the plan.
9. Unknown skills, unknown phenomenon ids, extra keys, missing keys or numbers outside the ranges make the whole reply invalid; it is then rejected, not repaired."""


PROMPT_VERSION = "v3"          # recorded with every proposer call (propose.py _record); v2 = SYSTEM_V2 + the vocabulary-only skill text of 11-09..11-19

SYSTEM_V3 = f"""You are the high-level planner of a two-arm robot in a simulation. You write the plan; a separate low-level planner turns it into joint motions and a checker verifies it before anything moves. You never control joints. The robot card and the skill cards in the request state what the robot is, what each skill does physically, its inputs, what it changes, its limits and what it cannot do.

The object holds hidden contents. You name the physical effects (phenomena) of the hidden contents that matter for the task and say how each is handled: measured by one of the robot's measuring skills, or not measurable. The measuring skills produce the numbers; the checker uses them.

Return ONE JSON object and nothing else (no prose outside it, no code fence needed). Format:
{{"phenomena": [{{"id": "<phenomenon id from the cards>", "why": "<one short sentence>", "handle": {{"measure": "<measuring skill id>"}}}},
               {{"id": "<phenomenon id from the cards>", "why": "<one short sentence>", "handle": {{"unmeasurable": "<one short sentence: why no skill measures it>"}}}},
               {{"id": "NEW", "name": "<short name>", "why": "<one short sentence>", "handle": {{"unmeasurable": "<one short sentence>"}}}}],
 "probes": [{{"skill": "<measuring skill id>"}}, ...],
 "steps": [{{"skill": "<name>", "args": {{...}}, "why": "<one short sentence>"}}, ...],
 "recoveries": {{"<step index>": [{{"skill": "<recovery skill>", "args": {{}}}}, ...], ...}},
 "fallback": [{{"skill": "<recovery skill>", "args": {{}}}}, ...]}}

A reply is valid only if all of the following hold:
1. phenomena: each id is a phenomenon id from the cards, or "NEW" with a "name"; each appears once. The handle is exactly one of {{"measure": <id of a measuring skill whose card says it measures this phenomenon>}} or {{"unmeasurable": <reason>}}.
2. probes: each measuring skill appears once, in the order it runs; every skill in probes is the handle of at least one phenomenon and every skill used as a handle is in probes. The checker may skip a probe that its own limits do not allow.
3. A number appears only in the arguments of steps; there is no number about the contents anywhere else.
4. steps: at most {S.MAX_STEPS} steps; each skill is a step skill of the skill cards and each argument is inside the range on its card; all lengths are metres in the world frame. The last step is release, exactly one place comes directly before it, and there is at most one base_move.
5. recoveries: every motion step (lift, move, place, base_move) has at least one recovery skill from the recovery cards; the keys are the 0-based step indices as strings; only the first recovery listed for a step is executed. Recoveries take no "covers" field.
6. fallback: 1 to 3 recovery skills, run if the whole plan is not admitted (nothing has moved yet; the object is on its start support).
7. The plan is rejected if its object ends farther from the task goal than the goal tolerance, or not on the named support.
8. The reply has no speed or acceleration field: the checker admits or slows the plan.
9. An unknown skill, an unknown phenomenon id, an extra key, a missing key or a number outside its range makes the reply invalid; it is rejected, not repaired."""


SYSTEM_V3_GRASP = (SYSTEM_V3
                   .replace("The last step is release, exactly one place comes directly before it, and there is at most one base_move.",
                            "The first step is grasp, or a base_move followed by grasp; the last step is release, exactly one place comes directly before it, and there is at most one base_move after the grasp.")
                   .replace("every motion step (lift, move, place, base_move) has at least one recovery skill", "every motion step (grasp, lift, move, place, base_move) has at least one recovery skill"))
assert SYSTEM_V3_GRASP != SYSTEM_V3


def system(task=None):
    """the system prompt of the current format: role + reply format + validity contract only (v3, USER 11-20); the physics of the robot and of each skill is in the cards.
    A grasp task (schema.GRASP_TASKS) has the contract lines that list the step shapes written for the grasp step; every other task: SYSTEM_V3 unchanged."""
    return SYSTEM_V3_GRASP if task in S.GRASP_TASKS else SYSTEM_V3


def __getattr__(name):                        # PR.SYSTEM is read at call time (propose.py), so the env switch applies per call
    if name == "SYSTEM":
        return system()
    raise AttributeError(name)


RETURN_MARK = "Return the JSON object now."       # the last line of every prompt; rejection_prompt strips it from the original prompt by this constant


def user_prompt(task, facts=None, world=None):
    f = facts if facts is not None else scene_facts(task, world)
    return (f"TASK_ID: {task}\n"
            f"TASK: {f['task']['instruction']}\n\n"
            f"SCENE FACTS (JSON):\n{json.dumps(f, sort_keys=True)}\n\n"
            + RETURN_MARK)


def reask_prompt(task, plan_dict, evidence, facts=None, world=None):
    """Rule 2 re-ask.  Schema v2 (default): `evidence` = the dict nero/contents/probe_select builds ({trigger: "T1"|"T2"|"T4", readings, probes_skipped, failing_rows, worst,
    phenomena_shown, coverage}); see reask_evidence_block. """
    f = facts if facts is not None else scene_facts(task, world)
    return (f"TASK_ID: {task}\n"
            f"TASK: {f['task']['instruction']}\n\n"
            f"SCENE FACTS (JSON):\n{json.dumps(f, sort_keys=True)}\n\n"
            "YOUR PREVIOUS PLAN (JSON):\n" + json.dumps(S.reply_of(plan_dict), sort_keys=True) + "\n\n"
            + reask_evidence_block(evidence) + "\n"
            "Return a COMPLETE new plan in the same JSON format (phenomena, probes, steps, recoveries, fallback). " + RETURN_MARK)


REASK_MARK = "RULE 2 RE-ASK"          # the mock proposer keys on it (mock.py)


_CORNER_KEYS = ("worst", "worst_nom", "worst_one", "c", "m", "contents_com", "contents_mass_set_kg", "theta", "vertex", "corner")   # keys that carry a belief-box vertex / contents COM
_CORNER_RE = re.compile(r"(?:,\s*|;\s*|\(\s*|\s)(?:worst\s+vertex|vertex|corner|contents\s+COM|COM|theta|Theta|c|m)\s*[=:]\s*(?:\[[^\]]*\]|\([^)]*\)|[-+0-9.eE]+)", re.I)


def _strip_text(t):
    """remove 'c = [..]', 'm = 3.2', 'vertex=(..)', 'COM: [..]' fragments from a checker why string (they are belief-box corners / contents COM)."""
    return _CORNER_RE.sub("", t) if isinstance(t, str) else t


def _scrub(x):
    if isinstance(x, dict):
        return {k: _scrub(v) for k, v in x.items() if k not in _CORNER_KEYS}
    if isinstance(x, (list, tuple)):
        return [_scrub(v) for v in x]
    return _strip_text(x)


def _scrub_evidence(ev):
    """the evidence minus every belief-box corner / worst vertex / contents COM (USER 11-17).  Kept: measured readings, skipped probes, failing row names + numbers that are not corners, coverage.
    """
    out = dict(ev)
    out.pop("worst", None)
    for k in ("failing_rows", "probes_skipped", "fixed_constraints", "rule1_refusals"):
        if k in out:
            out[k] = _scrub(out[k])
    return out


def reask_evidence_block(ev):
    """the schema-v2 Rule 2 evidence as prompt text (T1: a reading showed a phenomenon the plan did not name; T2: no recovery of the plan is viable on the current set).  Only what
    the robot measured and the checker computed: readings (sound intervals), the probes the checker skipped (with the failing own-limit rows), the failing admission rows, the worst
    vertex of the binding row.  No hidden truth, no world seed."""
    trig = ev.get("trigger", "T2")
    steps_t4 = sorted({r.get("step_index") for r in ev.get("rule1_refusals", []) if r.get("step_index") is not None} | {r.get("step_index") for r in ev.get("fixed_constraints", []) if r.get("step_index") is not None})
    head = {"T1": f"{REASK_MARK} (T1): a probe reading shows a phenomenon your plan did not name.",
            "T2": f"{REASK_MARK} (T2): no recovery of your plan is viable on the parameter set the probes left (the checker refuses the plan on it).",
            "T4": f"{REASK_MARK} (T4): the checker refuses step(s) {steps_t4} of your plan (Rule 1: no recovery works for every remaining world from every stop point)."}[trig]
    parts = [head]
    ev = _scrub_evidence(ev)                                 # USER 11-17: no belief-box corner / worst vertex in the evidence (a clue towards the answer)
    parts.append("READINGS (the robot's measurements; a one-sided reading has hi = null, i.e. only a lower bound was read):\n"
                 + json.dumps(ev.get("readings", []), sort_keys=True))
    if ev.get("probes_skipped"):
        parts.append("PROBES THE CHECKER DID NOT RUN (probe, why, failing limit rows):\n" + json.dumps(ev["probes_skipped"], sort_keys=True))
    if ev.get("phenomena_shown"):
        parts.append("PHENOMENA SHOWN BY A READING AND NOT NAMED IN YOUR PLAN:\n" + json.dumps(ev["phenomena_shown"], sort_keys=True))
    if ev.get("failing_rows"):
        parts.append("FAILING CHECKER ROWS ON THE CURRENT SET:\n" + json.dumps(ev["failing_rows"], sort_keys=True))
    if ev.get("rule1_refusals"):
        parts.append("RULE 1 REFUSALS (step, recovery, stop time, row, pair, distance vs limit):\n"
                     + json.dumps(ev["rule1_refusals"], sort_keys=True))
    if ev.get("fixed_constraints"):
        parts.append("FIXED CONSTRAINTS (not set by the plan):\n" + json.dumps(ev["fixed_constraints"], sort_keys=True))
    if ev.get("coverage"):
        parts.append("COVERAGE (the checker's own phenomenon list: measured, on an approved fallback, or uncovered):\n" + json.dumps(ev["coverage"], sort_keys=True))
    return "\n\n".join(parts) + "\n"


def rejection_prompt(task, attempts, facts=None, world=None, prefix=None):
    """Rule 2 re-ask after a REJECTED plan (user 11-09: no cap on re-asks).  attempts = [{"plan": <validated plan dict or None>, "reply": <raw reply text>, "stage", "reasons"}, ...]
    oldest first.  The prompt = the original prompt + every rejected plan with the checker's structured rejection.  Only what the checker said: no truth, no world seed."""
    f = facts if facts is not None else scene_facts(task, world)
    up = user_prompt(task, f)
    if not up.endswith("\n\n" + RETURN_MARK):                 # a text change of the prompt tail must not silently leave the old tail in the request
        raise ValueError("user_prompt no longer ends with RETURN_MARK")
    parts = [up[:-len("\n\n" + RETURN_MARK)], ""]
    if prefix:                                               # a Rule 2 re-ask whose new plan was rejected: the evidence block stays in the request (it is part of the cache key)
        parts += [prefix, ""]
    for i, at in enumerate(attempts, 1):
        pl = at.get("plan")
        body = (json.dumps(S.reply_of(pl), sort_keys=True)
                if pl and pl.get("status") == "ok" else "(the reply did not parse or validate; raw reply follows)\n" + str(at.get("reply") or ""))
        parts += [f"REJECTED PLAN {i} (JSON):", body,
                  f"REJECTION {i}: stage={at['stage']}; reasons: " + json.dumps(list(at["reasons"])), ""]
    parts.append("The checker rejected the plan above; it was not run (stages: parse/schema = the reply format or ranges; compile = the plan's own consistency with the task; "
                 "planner = the arms cannot build it). Give a COMPLETE plan in the same JSON format. " + RETURN_MARK)
    return "\n".join(parts)


# ----------------------------------------------------------------------------------------------------------------------- geometry mode (USER 11-19; BIMANUAL_GEOM_PROBE=1)
# Codex gets NO scene numbers in its first prompt: the goal in words, the robot's own facts, four room photos (attached by the caller), the geometry schema, the probe cards.
# It answers with priors (+ reasons), a 2D box per entity per photo (the robot's segmentation: privileged sim segmentation until Phase 8, ASSUMED) and probe requests.
GEO_TASKS = ("box_bookcase",)
GEO_GOAL = ("Put the closed crate (it holds hidden contents) from the counter in front of the robot into the lower compartment of the two-level bookcase behind the robot, "
            "and let go.")
GEO_PHOTOS = ("IMAGES: four photos from fixed lab cameras, one on each wall of the room (room_front, room_left, room_back, room_right, in this order), taken before anything moves. "
              "Each photo is 2208 x 1242 pixels. "      # camera fact (USER 11-20; = nero/contents/plan_images.room_size(), pinned by nero/contents/tests/test_box_score.py), not a scene number
              "Pixel coordinates (u right, v down) are those of the photo.")

# The geometry requests' own system prompt (USER 11-20): the role and checker sentences of SYSTEM_V3's first paragraph + the geometry reply contract.  One text for every model
# (Sonnet and Codex); no advice.  Without a system text the Claude Code CLI keeps its own default system prompt (llm.ClaudeCodeVLM.command).  ASSUMED prompt text (D10-2).
GEO_PROMPT_VERSION = "geo1"      # recorded with every geometry call (nero/contents/box_score.py rows); the plan prompts keep PROMPT_VERSION
GEO_SYSTEM = (
    "You are the scene-geometry front end of a two-arm robot in a simulation. You do not write the plan and you never control joints; a separate low-level planner turns "
    "the plan into joint motions and a checker verifies it before anything moves. The request states the task, the robot card, the geometry schema, the probe and query "
    "cards and the photos.\n\n"
    "Reply contract. Return ONE JSON object and nothing else (no prose outside it, no code fence needed), in the format the request gives under 'Reply with ONE JSON object'. "
    "Lengths are metres in the world frame, angles are radians about +z, a photo box is [u0, v0, u1, v1] in pixels of that photo. Every prior is [lo, hi] with lo <= hi. "
    "A probe's 'probe' is one of: {probes}; its 'entity' is an entity name of the reply. A query's 'skill' is one of: {queries}. "
    "Each geometry round, including a round that only asks queries, costs one request of a fixed budget. A reply that breaks the format is rejected, not repaired.")


def geo_system():
    """the system prompt of every geometry request (deterministic; the allowed probe and query ids are read from the cards and the schema)."""
    from world_model.v2.stack.proposer import geo_schema as GSC
    return GEO_SYSTEM.format(probes=", ".join(GSC._probe_ids()), queries=", ".join(GSC.QUERY_SKILLS))


def geom_probe_on():
    return os.environ.get("BIMANUAL_GEOM_PROBE", "") == "1"


def _geo_check_task(task):
    if str(task) not in GEO_TASKS:
        raise ValueError(f"geometry mode is built for {GEO_TASKS} only (got {task!r})")


def geo_task_spec(task):
    """the goal in words; no number."""
    _geo_check_task(task)
    return GEO_GOAL


GEO_REPLY_FORMAT = (
    'Reply with ONE JSON object and nothing else:\n'
    '{"entities": [{"name": str, "kind": "object"|"support"|"obstacle", "roles": ["carried"|"goal_support", ...],\n'
    '               "priors": {"cx": [lo, hi], "cy": [lo, hi], "cz": [lo, hi], "sx": [lo, hi], "sy": [lo, hi], "sz": [lo, hi], "yaw": [lo, hi]},\n'
    '               "why": {"cx": str, ...},\n'
    '               "boxes": {"room_front": [u0, v0, u1, v1], "room_left": [...], "room_back": [...], "room_right": [...]}}, ...],\n'
    ' "probes": [{"probe": "measure_box"|"measure_support", "entity": "<an entity name above>"}, ...],\n'
    ' "why": str}\n'
    "boxes: for every entity and every photo that shows it, the 2D box [u0, v0, u1, v1] in pixels around it (omit a photo that does not show it). "
    "Priors are guesses with a reason each; the checker never uses them, only probe readings and the robot model. A reading exists only for a probe you request.")


def geo_first_prompt(task):
    """the full text of the first geometry-mode prompt (deterministic; no scene number, no structure content: an empty structure)."""
    from world_model.v2.stack import geometry as GM
    from world_model.v2.stack.skills import catalog as CAT
    parts = [f"TASK_ID: {task}", f"TASK: {geo_task_spec(task)}", GEO_PHOTOS,
             "ROBOT CARD (JSON):\n" + json.dumps(robot_limits(), sort_keys=True),
             "GEOMETRY SCHEMA:\n" + GM.schema_for_prompt(),
             "PROBE AND QUERY CARDS (JSON):\n" + json.dumps(CAT.geometry_cards(task), sort_keys=True),
             "GEOMETRY STRUCTURE SO FAR (empty):\n" + json.dumps(GM.GeometrySet().codex_view(), sort_keys=True),
             GEO_REPLY_FORMAT]
    return "\n\n".join(parts) + "\n"


def geo_plan_prompt(task, gs):
    """second round: the established geometry (priors, readings, sets, status, contradictions), the robot card, the phenomenon / measuring-skill cards and the step / recovery cards (the
    plan format of the system prompt refers to them), and the ask for the plan in the existing plan schema."""
    _geo_check_task(task)
    from world_model.v2.stack.skills import catalog as CAT
    c = CAT.cards(task)
    return (f"TASK_ID: {task}\nTASK: {geo_task_spec(task)}\n\n"
            "ROBOT CARD (JSON):\n" + json.dumps(robot_limits(), sort_keys=True) + "\n\n"
            "PHENOMENON CARDS (JSON):\n" + json.dumps(c["phenomena"], sort_keys=True) + "\n\n"
            "MEASURING SKILL CARDS (JSON):\n" + json.dumps(c["skills"], sort_keys=True) + "\n\n"
            "STEP AND RECOVERY CARDS (JSON):\n" + json.dumps(CAT.skill_cards(task, ("step", "recovery")), sort_keys=True) + "\n\n"
            "GEOMETRY STRUCTURE (JSON; 'set' = what the probes and the robot model established; a field with status 'missing' or 'contradiction' is unusable by the checker):\n"
            + json.dumps(gs.codex_view(), sort_keys=True) + "\n\n"
            "Give the plan in the plan format of the system prompt (phenomena, probes, steps, recoveries, fallback). " + RETURN_MARK)


# ----------------------------------------------------------------------------------------------------------------------- run-time call-back (USER 11-20, D3)
CALLBACK_MARK = "RUN-TIME CALL-BACK"      # the prompt's block label


def callback_prompt(task, plan_dict, state, evidence, facts=None, adopt_step=None, world=None):
    """The call-back sent while the robot runs: the running plan, the robot's state at send time, the evidence (checker numbers, the new reading), the step the new plan is adopted at.
    The reply is a COMPLETE plan from rest in the existing reply format.  State and evidence lose belief-box corners and the contents COM (_scrub, as the re-ask).  Deterministic text."""
    f = facts if facts is not None else scene_facts(task, world)
    ev = _scrub(dict(evidence or {}))
    adopt = adopt_step if adopt_step is not None else (evidence or {}).get("adopt_step", (state or {}).get("adopt_step"))
    return (f"TASK_ID: {task}\n"
            f"TASK: {f['task']['instruction']}\n\n"
            f"SCENE FACTS (JSON):\n{json.dumps(f, sort_keys=True)}\n\n"
            f"{CALLBACK_MARK}\n"
            "YOUR RUNNING PLAN (JSON):\n" + json.dumps(S.reply_of(plan_dict), sort_keys=True) + "\n\n"
            "ROBOT STATE AT SEND TIME (JSON):\n" + json.dumps(_scrub(dict(state or {})), sort_keys=True, default=str) + "\n\n"
            "EVIDENCE (JSON):\n" + json.dumps(ev, sort_keys=True, default=str) + "\n\n"
            f"ADOPT STEP: {adopt}\n\n"
            "Return a COMPLETE plan, to be started from rest, in the same JSON format (phenomena, probes, steps, recoveries, fallback). Return the JSON object now.")
