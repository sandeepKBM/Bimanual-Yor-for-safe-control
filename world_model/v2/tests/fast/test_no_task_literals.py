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
    "backends/base_route.py": (6, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/base_sweep.py": (6, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/base_tip_model.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/carry.py": (16, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/carry_cert.py": (7, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/envelope.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/probe.py": (6, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/tilt_measure.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/carry/tilt_sweep.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/geom_probe_run.py": (6, "scene entity names of the box_bookcase study; step 3.5 reads them from the task scene"),
    "backends/geom_world.py": (16, "owned by a parallel agent (step 3.x removes it)"),
    "backends/house/flagship/perception.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/house/office/scene.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/house/tamp/world.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/house/zono_rows/flagship_place.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/hpp_problem.py": (1, "owned by a parallel agent (step 3.x removes it)"),
    "backends/hpp_scene.py": (4, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/rule1_contents.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/scenes/base_scene.py": (1, "owned by a parallel agent (step 3.x removes it)"),
    "backends/scenes/contents.py": (3, "owned by a parallel agent (step 3.x removes it)"),
    "backends/state_carry.py": (8, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "backends/state_pan.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "checks/plan_shape.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "core/tasks.py": (22, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "core/worlds/contents.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "core/worlds/objects.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "executor/house/tamp/executor.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "perception/carry/geom_probe.py": (2, "default scene entity names; step 3.5 reads them from the task scene"),
    "perception/carry/plan_images.py": (1, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "planners/approach.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "planners/closed_chain.py": (14, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "planners/hpp_planner.py": (1, "owned by a parallel agent (step 3.x removes it)"),
    "planners/z3_oracle_contents.py": (7, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/atoms.py": (4, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/behind.py": (12, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/canned.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/coffee.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/agentchord_probe/nero/tasks.py": (7, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/coffee_proposer.py": (7, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/compile.py": (7, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/house/lang/grounding.py": (7, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/house/lang/hooks.py": (2, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/mock.py": (12, "owned by a parallel agent (step 3.x removes it)"),
    "proposer/prompt.py": (8, "owned by a parallel agent (step 3.x removes it)"),
    "proposer/schema.py": (14, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
    "proposer/vlm/contents_eval.py": (3, "library literal outside step 3.2's name-tuple scope; removed by step 3.x"),
}


def _docstring_ids(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                ids.add(id(b.value))
    return ids


# Kind words: a registered task is also named after its object kind ("box", "pot").  A bare "box" / "pot" is the generic object-kind word everywhere
# (ObjectSpec kinds, dict keys by kind, geom names), so it is NOT flagged by itself.  It is flagged only where it is used as a TASK name:
#   (a) next to another banned task / support name in one tuple / list / set / dict-key literal,
#   (b) compared (==, !=, in, not in) with a name or attribute that contains "task",
#   (c) passed as the `task=` keyword, or as an argument of a call whose function is called `task`, `is_base_task`, `prior_box`, `oracle_plan`, `fixture_plan`, `scene_of`.
KIND_WORDS = frozenset({"box", "pot"})
TASK_ARG_FUNCS = frozenset({"task", "is_base_task", "prior_box", "oracle_plan", "fixture_plan", "scene_of"})


def _banned():
    sup = {s for t in TK.TASKS.values() for s in (t.start_support, t.goal_support) if s}
    return set(TK.TASKS) | sup


def _name_of(n):
    return n.id if isinstance(n, ast.Name) else (n.attr if isinstance(n, ast.Attribute) else "")


def _task_use_ids(tree, banned):
    """ids of the KIND_WORDS constants used as a task name (rules a-c above)."""
    ids = set()

    def is_kw(x):
        return isinstance(x, ast.Constant) and isinstance(x.value, str) and x.value in KIND_WORDS

    for n in ast.walk(tree):
        if isinstance(n, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
            els = n.keys if isinstance(n, ast.Dict) else n.elts
            els = [e for e in els if e is not None]
            if any(isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value in banned and e.value not in KIND_WORDS for e in els):
                ids |= {id(e) for e in els if is_kw(e)}
        elif isinstance(n, ast.Compare):
            parts = [n.left] + list(n.comparators)
            if any("task" in _name_of(x).lower() for x in parts):
                for x in parts:
                    ids |= {id(e) for e in ([x] + (list(x.elts) if isinstance(x, (ast.Tuple, ast.List, ast.Set)) else [])) if is_kw(e)}
        elif isinstance(n, ast.Call):
            ids |= {id(k.value) for k in n.keywords if k.arg == "task" and is_kw(k.value)}
            if _name_of(n.func) in TASK_ARG_FUNCS:
                ids |= {id(a) for a in n.args if is_kw(a)}
    return ids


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
            uses = _task_use_ids(tree, banned)
            n = [x.lineno for x in ast.walk(tree)
                 if isinstance(x, ast.Constant) and isinstance(x.value, str) and id(x) not in doc and x.value in banned
                 and (x.value not in KIND_WORDS or id(x) in uses)]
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
