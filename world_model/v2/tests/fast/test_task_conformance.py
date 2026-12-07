"""tests/fast/test_task_conformance.py -- step 3.7: items 1 (the YAML loads) and 3 (the prompts build) of runs/task_check.py for every registered carry task
(core.tasks.task_set("proposer")), plus the no-silent-{} guard of nero/base/geom_prior.draw.  Fast, no physics.  Items 2 (scene) and 4 (mock plan compiles): tests/sim/test_task_conformance_sim.py."""
import pytest

from world_model.v2.core import tasks as TK
from world_model.v2.runs import task_check as TC

CARRY = tuple(TK.task_set("proposer"))


def test_nine_carry_tasks():
    assert set(CARRY) == {"box", "tray2", "tray4", "tray6", "pot", "box_behind", "tray6_behind", "box_bookcase", "box_bookcase_v2"}


@pytest.mark.parametrize("task", CARRY)
def test_yaml_loads(task):
    st, why = TC.check_yaml(task)
    assert st == TC.PASS, why


@pytest.mark.parametrize("task", CARRY)
def test_prompts_build(task):
    st, why = TC.check_prompts(task)
    assert st == TC.PASS, why


def test_geometry_prompt_follows_goal_text():
    from world_model.v2.proposer import prompt as PR
    for t in CARRY:
        if TC.has_goal_text(t):
            assert PR.geo_first_prompt(t)
        else:
            with pytest.raises(ValueError):
                PR.geo_first_prompt(t)


def test_geom_prior_draw_without_draws_raises():
    """a task without scene.draws: ValueError, never a silent {} (step 3.3)."""
    from world_model.v2.nero.base import geom_prior as GP
    no = [t for t in TK.TASKS if t not in GP.GEOM_PRIOR]
    assert no, "every task has draws: the guard cannot be exercised"
    for t in no:
        with pytest.raises(ValueError, match="no scene.draws"):
            GP.draw(t, 0)
    st, why = TC.check_draw_guard()
    assert st == TC.PASS, why


def test_task_check_reports_unknown_task_as_fail():
    st, why = TC.check_yaml("no_such_task")
    assert st == TC.FAIL and "no_such_task" in why
