"""proposer/prompt_v4.py -- the schema v4 prompts (docs/design/vlm_target_states_2026-12-06.md §3, §4, step 8).  Pure text; deterministic.

system_v4(task)  = role + the v4 reply contract (targets, query batches, hypotheses) read from schema_v4 / query_batch / core.types, so the text cannot drift from the validator.
user_prompt_v4(task, goal=..., entities=..., answers=...) = the task, its facts (read through core.tasks.TaskDef) and, in a later round, the batch answers.
`goal` is the task's goal in words; once the task YAML has a `prompt:` section the caller passes its text, until then the default sentence is built from the TaskDef.
No scene numbers, no example plan, no advice.  ASSUMED prompt text (like prompt.py's): tag in PROMPT_VERSION_V4.
"""
from __future__ import annotations

import json

from world_model.v2.core import tasks as TK
from world_model.v2.core.types import KEEP_CONSTRAINTS, MAX_QUERIES_PER_BATCH, FORWARD_KINDS, RECOVERY_KINDS
from world_model.v2.proposer import query_batch as QB
from world_model.v2.proposer import schema as S
from world_model.v2.proposer import schema_v4 as S4

PROMPT_VERSION_V4 = "v4t1"
RETURN_MARK_V4 = "Return the JSON object now."

_SYSTEM = """You are the high-level planner of a two-arm robot in a simulation. You state what the world should look like after each step (target states); a grounding tool resolves each target to regions on the robot's measured scene, a separate planner turns the targets into joint motions, and a checker verifies the plan before anything moves. You never control joints, you never name a planner, and you write no numbers: you pick among ids that code or the tools give you.

Reply with ONE JSON object and nothing else:
{{"roles": {{"carried": "<object id>", "goal_support": "<support id>", ...}},
 "hypotheses": [{{"about": "<role or entity id>", "text": "<one short sentence>", "use": "<{uses}>"}}, ...],
 "queries": [{{"id": "q1", "skill": "<query skill>", "args": {{"<arg>": "<id>" or {{"from": "<earlier query id>", "pick": "<candidate id>" or "best"}}}}}}, ...],
 "failure_modes": [...], "probes": [...],
 "steps": [{{"id": "s1", "target": <target>, "keep": [<constraint>, ...], "why": "<one short sentence>"}}, ...],
 "recoveries": {{"<step id>": [{{"target": <target>}}, ...], ...}},
 "fallback": {{"target": <target>}}}}

A target is the string "hold_still" or an object with ONE kind key:
  {{"holding": <object>}} | {{"on": <object>, "support": <support id>, "region": <region id>}} | {{"in": <object>, "support": <compartment id>, "region": <region id>}} |
  {{"base_at": <region id>}} | {{"base_facing": <entity id>}} | {{"observed": <entity id>, "view": <viewpoint id>}} | {{"released": <object>}} | {{"back_to": <step id>}}
A step target is one of: {kinds} (a step is never hold_still or back_to). The planner computes the grasp from a holding target; you never choose it. A recovery or fallback target is one of: {rkinds}; the fallback is not back_to. An <object> is a role name of roles. "region" and "view" are optional.

A reply is valid only if all of the following hold:
1. roles: each value is an entity id given in the request; each role name is an id.
2. Every value in a target, a query and roles is an id (a string): a role name, an entity id or an id a tool returned. A number anywhere there makes the reply invalid. Speeds, accelerations, distances and poses are never yours.
3. queries: a batch of at most {maxq} queries; each has a unique "id" and a "skill" from: {queries}. A reference names an EARLIER query of the same batch; "best" is the tool's own best candidate. The batch runs in order and costs ONE planning request; a failed query stops the batch and its answers so far come back to you.
4. hypotheses: words about a role or an entity; they order which probe, candidate or viewpoint comes first. No checker reads a hypothesis and none narrows what the checker assumes about the world.
5. steps: at most {maxs}; each step id is unique; "keep" is a list from: {keeps}; a step whose target no tool offered is refused with the reason.
6. recoveries: the keys are step ids; each recovery is a target the planner plans from the state at the start of that step ({{"back_to": <step id>}} returns to the start of an earlier or the same step).
7. failure_modes and probes follow the same rules as before: each failure mode has a kind from the failure kinds of the request or "no_row", the step indices it applies to ("all" or a list of 0-based indices), the physical cause, what it depends on and one handle; {{"recovery": <step id>}} names a key of recoveries. A number appears only in the step indices of a failure mode.
8. The reply has no speed, acceleration or planner field. An unknown key, a missing key or a number where an id belongs makes the reply invalid; it is rejected, not repaired."""


def system_v4(task=None) -> str:
    return _SYSTEM.format(uses="|".join(S4.HYPOTHESIS_USES), kinds=", ".join(FORWARD_KINDS), rkinds=", ".join(RECOVERY_KINDS), maxq=MAX_QUERIES_PER_BATCH,
                          queries=", ".join(QB.GROUNDER_QUERIES), maxs=S.MAX_STEPS, keeps=", ".join(KEEP_CONSTRAINTS))


def task_facts_v4(task: str) -> dict:
    """the task facts of the prompt, read from the TaskDef (ids and words only)."""
    t = TK.task(task)
    return dict(task=task, kind=t.kind, object=t.obj or None, start_support=t.start_support or None, goal_support=t.goal_support or None,
                base_moves=bool(TK.is_base_task(task)), hidden_contents=True if t.prior is not None else False)


def default_goal(task: str) -> str:
    t = TK.task(task)
    return f"Move the {t.obj or t.kind} from {t.start_support or 'its start support'} to {t.goal_support or 'the goal support'} and let go."


def user_prompt_v4(task: str, goal: str | None = None, entities=None, answers=None) -> str:
    """goal = the task in words (None: default_goal(task)); entities = [{id, kind}] the code gives (the ids roles and targets may name); answers = BatchResult.to_dict()
    of an earlier batch (answers so far and the failure, if any)."""
    parts = [f"TASK_ID: {task}", f"TASK: {goal if goal is not None else default_goal(task)}", "", f"TASK FACTS (JSON):\n{json.dumps(task_facts_v4(task), sort_keys=True)}"]
    if entities is not None:
        parts += ["", f"ENTITIES (JSON; the ids roles may name):\n{json.dumps(list(entities), sort_keys=True)}"]
    if answers:
        parts += ["", f"QUERY BATCH ANSWERS (JSON; candidates carry the ids you may pick):\n{json.dumps(answers, sort_keys=True, default=str)}"]
    return "\n".join(parts) + "\n\n" + RETURN_MARK_V4
