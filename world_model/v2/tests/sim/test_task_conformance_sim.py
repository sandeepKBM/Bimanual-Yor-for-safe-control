"""tests/sim/test_task_conformance_sim.py -- step 3.7: items 2 (the MuJoCo scene of world 0 compiles) and 4 (the mock fixture plan compiles through proposer/compile.py)
of runs/task_check.py for every registered carry task.  CPU only.  The mock-compile failures below are KNOWN (the chain does not support the task yet): each is xfail(strict=True)
with its exact reason, so the step that fixes one turns it into an XPASS failure here and the mark must then be deleted.  Items 1 and 3: tests/fast/test_task_conformance.py."""
import pytest

from world_model.v2.core import tasks as TK
from world_model.v2.runs import task_check as TC

CARRY = tuple(TK.task_set("proposer"))

# task -> the reason item 4 fails today (world 0, base tasks at command 0.25), measured 2026-12-07 at 2a33011
KNOWN_MOCK_FAILS = {
    "tray6_behind": "PlanRejected plan_rejected[compile] reason=missing_card: no MEASURED path deviation for loaded:tray6_behind/0.25 in the end-error card (CARD_end_error.json)",
    "box_behind": "PlanRejected plan_rejected[compile] reason=missing_card: no MEASURED path deviation for loaded:box_behind/0.25 in the end-error card (CARD_end_error.json)",
    "box_bookcase": "PlanRejected plan_rejected[compile]: the plan ends 0.125 m from the goal (tolerance 0.05 m; +0.8161 m MEASURED base end-error) with the fixture plan in world 0",
    "box_bookcase_v2": "PlanRejected plan_rejected[compile] reason=missing_card: no MEASURED path deviation for loaded:box_bookcase_v2/0.25 in the end-error card (CARD_end_error.json)",
}


@pytest.mark.parametrize("task", CARRY)
def test_scene_builds(task):
    st, why = TC.check_scene(task)
    assert st == TC.PASS, why


def _mock_params():
    for t in CARRY:
        if t in KNOWN_MOCK_FAILS:
            yield pytest.param(t, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=KNOWN_MOCK_FAILS[t]))
        else:
            yield pytest.param(t)


@pytest.mark.parametrize("task", list(_mock_params()))
def test_mock_plan_compiles(task):
    st, why = TC.check_mock(task)
    assert st == TC.PASS, why


def test_known_failures_are_registered_tasks():
    assert set(KNOWN_MOCK_FAILS) <= set(CARRY)
