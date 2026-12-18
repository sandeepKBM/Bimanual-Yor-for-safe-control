"""tests/fast/test_recovery_part_check.py -- the steps of one HPP carry part must name one recovery skill, asked at the COMPILE stage (before HPP), not in the run phase
(hpp_recovery_not_covered: "the steps of P2 name different recovery skills").  Shape = the S6 smoke world 2 plan (actor_critic_ab_2026-12-15 text__stand_fixed__r0): grasp, lift, base_move,
move, place, release with recoveries retrace, retrace, retrace, set_down, hold.  SIMULATION ONLY, no sim here (the real set-world compile is in tests/sim/test_geo_prompts.py)."""
import types

import pytest

from world_model.v2.backends import failure_record as FR
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import hpp_recovery as HR
from world_model.v2.proposer import compile as PC
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as S
from world_model.v2.runs.carry import hpp_carry as HC


def _steps(*pairs, grasp=("retrace",)):
    """compiled step dicts as proposer/compile builds them for a grasp task: the pre-grasp base_move and the grasp (phase-tagged), then the given (skill, backup) pairs."""
    out = [dict(index=0, skill="grasp", backup=grasp[0], phase="grasp")]
    out += [dict(index=1 + i, skill=sk, backup=b) for i, (sk, b) in enumerate(pairs)]
    return out


S6_W02 = _steps(("lift", "retrace"), ("base_move", "retrace"), ("move", "set_down"), ("place", "hold"))


def test_the_s6_plan_shape_names_the_steps_the_part_and_the_fix():
    errs = PC.recovery_part_errors(S6_W02)
    assert len(errs) == 1
    e = errs[0]
    assert "steps[2] (base_move) names recovery 'retrace'" in e and "steps[3] (move) names recovery 'set_down'" in e
    assert "carry part P2" in e and "one carry part has one recovery" in e and "give them the same recovery" in e
    assert "recoveries[2]" in e and "recoveries[3]" in e and "reason=recovery_per_part part=P2" in e
    assert "steps[1]" not in e and "steps[4]" not in e               # lift (P1) and place (P3) are alone in their parts


def test_matching_recoveries_pass_and_the_grasp_phase_is_free():
    assert PC.recovery_part_errors(_steps(("lift", "retrace"), ("base_move", "set_down"), ("move", "set_down"), ("place", "hold"))) == []
    pre = [dict(index=0, skill="base_move", backup="let_go", phase="pre_grasp"), dict(index=1, skill="grasp", backup="hold", phase="grasp"), dict(index=2, skill="base_move", backup="retrace")]
    assert PC.recovery_part_errors(pre) == []                          # the pre-grasp base_move is not a carry part


def test_the_compile_rule_is_the_run_rule():
    """the same steps: the compile check lists the part the run-phase refusal (hpp_carry.recovery_backups) names."""
    assert [c["part"] for c in HR.recovery_conflicts(S6_W02)] == ["P2"]
    cp = types.SimpleNamespace(steps=_steps(("base_move", "retrace"), ("move", "set_down")))          # the P2 steps of it (P1 would need an HppPlan to dry-run its recovery)
    with pytest.raises(PlanRefused) as ei:
        HC.recovery_backups(cp, None, ("retreat",))
    assert ei.value.info["reason"] == "hpp_recovery_not_covered" and ei.value.info["part"] == "P2"
    assert HR.recovery_conflicts(_steps(("lift", "retrace"), ("base_move", "set_down"), ("move", "set_down"))) == []


def test_two_conflicting_parts_give_two_reasons():
    errs = PC.recovery_part_errors(_steps(("lift", "retrace"), ("lift", "hold"), ("move", "retrace"), ("move", "hold")))
    assert [("part=P1" in e, "part=P2" in e) for e in errs] == [(True, False), (False, True)]


def test_failure_record_of_the_compile_rejection():
    reasons = PC.recovery_part_errors(S6_W02)
    plan = dict(steps=[dict(skill="grasp", args={}), dict(skill="lift", args={}), dict(skill="base_move", args={}), dict(skill="move", args={}), dict(skill="place", args={})])
    rec = FR.record_from(S.PlanRejected("compile", reasons), plan, None, "box_stand")
    assert rec["stage"] == "compile" and rec["kind"] in FR.KINDS and rec["kind"] == "schema" and rec["part"] == "P2"
    assert rec["plan_field"] == ["recoveries[2]", "recoveries[3]"]
    assert "carry part P2" in rec["summary"] and rec["raw"] == reasons


def test_the_actor_prompt_says_it_in_one_sentence():
    s = PR.SYSTEM_V3
    assert "Steps of one carry part share one recovery" in s and "different recoveries is rejected" in s
    assert PR.SYSTEM_V3_GRASP.count("Steps of one carry part share one recovery") == 1
