"""Step 3.4: the proposer's task wording is the task YAML's `prompt:` section.  Loader strictness, geometry-mode goal sentences for every carry task.  SIMULATION ONLY, CPU."""
import pytest

from world_model.v2.core import task_load as TL
from world_model.v2.core import tasks as TK
from world_model.v2.proposer import prompt as PR

CARRY = ("box", "tray2", "tray4", "tray6", "pot", "tray6_behind", "box_behind", "box_bookcase", "box_bookcase_v2")
OK = "kind: box\nbackend: carry\n"
BOOKCASE_GOAL = ("Put the closed crate (it holds hidden contents) from the counter in front of the robot into the lower compartment of the two-level bookcase behind the robot, "
                 "and let go.")
GOALS = {
    "box": "Put the closed crate (it holds hidden contents) from the counter in front of the robot onto the wall shelf above the counter, and let go.",
    "tray2": "Move the serving tray with 2 mugs of coffee (the fill of each mug is hidden) 10 cm toward the robot on the counter in front of it, set it down, and let go. Do not spill.",
    "tray4": "Move the serving tray with 4 mugs of coffee (the fill of each mug is hidden) 10 cm toward the robot on the counter in front of it, set it down, and let go. Do not spill.",
    "tray6": "Move the serving tray with 6 mugs of coffee (the fill of each mug is hidden) 10 cm toward the robot on the counter in front of it, set it down, and let go. Do not spill.",
    "pot": "Move the covered pot (it holds hidden contents; the lid is loose) 10 cm toward the robot on the counter in front of it, set it down, and let go. Do not let the lid slide off.",
    "box_behind": "Put the closed crate (it holds hidden contents) from the counter in front of the robot onto the second counter behind the robot, and let go.",
    "tray6_behind": "Put the serving tray with 6 mugs of coffee (the fill of each mug is hidden) from the counter in front of the robot onto the second counter behind the robot, and let go. Do not spill.",
    "box_bookcase": BOOKCASE_GOAL,
    "box_bookcase_v2": BOOKCASE_GOAL,
}


def _tree(tmp_path, monkeypatch, files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    monkeypatch.setattr(TL, "ENVS_DIR", tmp_path)
    return TL.load_tasks()


def test_prompt_unknown_key_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"prompt\.bogus.*unknown key"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + "prompt:\n  bogus: x\n"})


def test_goal_text_needs_src(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="goal_text.*src"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + "prompt:\n  goal_text:\n    text: hello\n"})


def test_alias_role_checked(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="support_aliases"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + "prompt:\n  support_aliases:\n    - counter: middle\n"})


def test_lists_replace_mappings_merge(tmp_path, monkeypatch):
    t = _tree(tmp_path, monkeypatch, {
        "p/task.yaml": OK + "prompt:\n  object_name: a\n  support_aliases:\n    - x: start_support\n    - y: goal_support\n",
        "c/task.yaml": "extends: p\nprompt:\n  support_aliases:\n    - z: goal_support\n"})
    assert dict(t["c"].prompt)["object_name"] == "a" and dict(t["c"].prompt)["support_aliases"] == (("z", "goal_support"),)


@pytest.mark.parametrize("task", CARRY)
def test_goal_text_has_src_and_every_task_has_one(task):
    g = PR.prompt_map(TK.task(task))["goal_text"]
    assert g["src"] == "USER 2026-12-06 approved"


@pytest.mark.parametrize("task", CARRY)
def test_geometry_prompts_contain_goal_text(task):
    from world_model.v2.core import geometry as GM
    assert PR.geo_task_spec(task) == GOALS[task]
    first = PR.geo_first_prompt(task)
    assert f"TASK: {GOALS[task]}\n" in first and f"TASK_ID: {task}" in first
    plan = PR.geo_plan_prompt(task, GM.GeometrySet())
    assert f"TASK: {GOALS[task]}\n" in plan


def test_bookcase_goal_is_todays_text():
    assert PR.GEO_GOAL == BOOKCASE_GOAL


def test_geometry_gate_needs_goal_text():
    with pytest.raises(ValueError, match="goal_text"):
        PR.geo_task_spec("pan_pinch")


def test_support_aliases_per_task():
    assert PR.support_aliases("box_bookcase") == [("counter", "start_support"), ("bookcase_l1", "goal_support")]
    assert PR.support_aliases("box_behind") == [("counter", "start_support"), ("counter2", "goal_support")]
