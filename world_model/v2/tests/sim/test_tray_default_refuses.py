"""11-21 (user ruling): the claw-vs-mug 5 mm rule (nero/clearance.py cup category) stays; the DEFAULT hold of the nominal tray (tray6, tray6_behind) therefore refuses.
Pins the refusal and its evidence.  SIMULATION ONLY, CPU, no network.  Tests that need a welded behind task use box_behind."""
import pytest

from world_model.v2.planners import closed_chain as CCP

CLEAR_MIN_M = 0.005          # nero/clearance.py cup category (user 11-21)


def assert_cup_refusal(exc):
    """the evidence of a nominal-tray default-hold refusal: category 'cup', a cup geom in the pair, best clearance below 5 mm."""
    ev = exc.evidence
    assert exc.info["reason"] == "grasp_unreachable" and "5 mm" in str(exc)
    assert ev["step"] == "clearance_hold" and ev["category"] == "cup" and any("cup" in g for g in ev["pair"])
    assert ev["clear_best_m"] < CLEAR_MIN_M and ev["clear_min_required_m"] == CLEAR_MIN_M


@pytest.mark.parametrize("task", ["tray6_behind", "tray6"])
def test_nominal_tray_default_hold_refuses_with_cup_evidence(task):
    with pytest.raises(CCP.PlanRefused) as ei:
        CCP._nominal_inputs(task)
    assert_cup_refusal(ei.value)


def test_welded_default_task_is_unaffected():
    inp = CCP._nominal_inputs("box_behind")
    assert inp.task_name == "box_behind"


# 11-21: the carry compile reads the measured `loaded:<task>/<level>` key of the END card (base_route.carry_tracking_margin); none is measured yet for this task.  SYNTHETIC TEST FIXTURE card
# (stack/tests/synthetic_card.py: margin 0, tagged SYNTHETIC) so this file tests its own logic; it asserts no production card value.  No production fallback.
from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    return synthetic_loaded_card_module

from world_model.v2.stack.tests.synthetic_card import default_plan_cmd_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _default_plan_cmd(default_plan_cmd_module):
    """step 5: the default plan carries no base command; stand-in command 0.25 (test data, see stack/tests/synthetic_card.py)."""
    return default_plan_cmd_module
