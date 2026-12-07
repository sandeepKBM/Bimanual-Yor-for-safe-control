"""No library module holds a task name or a support name as a string literal (user 2026-12-06: "make it general and easy to add in any new task").

Per-task facts live in envs/<task>/task.yaml (core/task_load.py -> core/tasks.TASKS); library code reads TaskDef fields or predicates derived from them.
AST scan of the string constants (docstrings and comments excluded) of core, checks, backends, perception, proposer, planners and executor for every
registered task name (core.tasks.TASKS) and every support name a TaskDef lists (start_support / goal_support).

ALLOW is a RATCHET: {path (relative to world_model/v2): (max literal count today, "removed by step 3.x")}.  A file may not exceed its count and no file
outside ALLOW may hit.  Later steps lower the counts and delete entries; nothing is added.
"""
from __future__ import annotations

import ast
import pathlib

from world_model.v2.core import tasks as TK

ROOT = pathlib.Path(__file__).resolve().parents[2]            # world_model/v2
DIRS = ("core", "checks", "backends", "perception", "proposer", "planners", "executor")

ALLOW: dict = {
    "core/task_load.py": (1, "SUPPORT_TYPES: the type name counter (a builder type, not a support id)"),
    "proposer/mock_v4.py": (6, "box_bookcase v4 oracle fixture; step 3.6 moves fixtures into the task YAML"),
    "proposer/schema_v4.py": (4, "default support ids of validate_v4; step 3.6 passes the task's supports"),
    "backends/agentchord_probe/nero/env.py": (4, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/base_envelope.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/base_route.py": (8, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/base_sweep.py": (8, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/base_tip_model.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/carry.py": (24, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/carry_cert.py": (15, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/envelope.py": (9, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/nyu_hold.py": (4, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/probe.py": (8, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/thresholds.py": (4, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/tilt_measure.py": (4, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/tilt_sweep.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/contents_specs.py": (6, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/geom_bind.py": (1, "owned by a parallel agent (step 3.x removes it)"),
    "backends/geom_probe_run.py": (8, "scene entity names of the box_bookcase study; step 3.5 reads them from the task scene"),
    "backends/geom_world.py": (17, "owned by a parallel agent (step 3.x removes it)"),
    "backends/grasp_rows.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/house/flagship/perception.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/house/office/scene.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/house/pick/props.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/house/tamp/world.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/house/zono_rows/flagship_place.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/hpp_problem.py": (1, "owned by a parallel agent (step 3.x removes it)"),
    "backends/hpp_scene.py": (6, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/hpp_static.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/pan/segments.py": (13, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/payload_envelope.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/rule1_contents.py": (6, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/rule4_contents.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/run_recorder.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/scenes/base_scene.py": (1, "owned by a parallel agent (step 3.x removes it)"),
    "backends/scenes/contents.py": (4, "owned by a parallel agent (step 3.x removes it)"),
    "backends/scenes/pan.py": (1, "owned by a parallel agent (step 3.x removes it)"),
    "backends/state_carry.py": (8, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/state_pan.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "checks/plan_shape.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "core/registry.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "core/tasks.py": (27, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "core/worlds/contents.py": (5, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "core/worlds/objects.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "core/worlds/pan.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "executor/executor.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "executor/house/tamp/executor.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "perception/carry/geom_probe.py": (2, "default scene entity names; step 3.5 reads them from the task scene"),
    "perception/carry/plan_images.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "perception/perception_zono/geometry.py": (21, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "planners/approach.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "planners/closed_chain.py": (18, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "planners/hpp_planner.py": (1, "owned by a parallel agent (step 3.x removes it)"),
    "planners/z3_oracle_contents.py": (14, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/atoms.py": (4, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/behind.py": (14, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/canned.py": (5, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/coffee.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/tasks.py": (10, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/coffee_proposer.py": (7, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/compile.py": (7, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/house/lang/grounding.py": (11, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/house/lang/hooks.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/mock.py": (12, "owned by a parallel agent (step 3.x removes it)"),
    "proposer/prompt.py": (10, "owned by a parallel agent (step 3.x removes it)"),
    "proposer/schema.py": (14, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/skills/catalog.py": (14, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/vlm/contents_eval.py": (6, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/vlm/grounding/make_tabletop.py": (11, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
}


def _docstring_ids(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                ids.add(id(b.value))
    return ids


def _banned():
    sup = {s for t in TK.TASKS.values() for s in (t.start_support, t.goal_support) if s}
    return set(TK.TASKS) | sup


def scan():
    banned = _banned()
    hits = {}
    for d in DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            rel = p.relative_to(ROOT).as_posix()
            if "/tests/" in "/" + rel or "__pycache__" in rel:
                continue
            tree = ast.parse(p.read_text(), filename=rel)
            doc = _docstring_ids(tree)
            n = [x.lineno for x in ast.walk(tree)
                 if isinstance(x, ast.Constant) and isinstance(x.value, str) and id(x) not in doc and x.value in banned]
            if n:
                hits[rel] = n
    return hits


def test_no_task_or_support_literals_outside_allow():
    hits = scan()
    bad = {f: len(n) for f, n in hits.items() if f not in ALLOW or len(n) > ALLOW[f][0]}
    assert not bad, f"task / support name literals (read a TaskDef field instead; see core/tasks.py): {bad}"


def test_allow_entries_are_current():
    """an ALLOW entry that is no longer needed (fewer hits, or none) must be lowered / deleted: the ratchet only goes down."""
    hits = scan()
    stale = {f: (len(hits.get(f, [])), c) for f, (c, _why) in ALLOW.items() if len(hits.get(f, [])) < c}
    assert not stale, f"lower these ALLOW counts (now, allowed): {stale}"
