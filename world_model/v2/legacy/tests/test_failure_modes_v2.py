"""moved from tests/fast/test_failure_modes.py: v2 reply parse + reply format (legacy/proposer/schema_v2.py), and the v2 reply round trip of test_phenomena_roundtrip."""
import pytest

from world_model.v2.legacy.proposer import schema_v2 as V2
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import schema as S
from world_model.v2.proposer import prompt as PR


def _sup(task):
    return tuple(PR.task_spec(task)["supports"])


def test_v2_still_parses_and_reply_of_keeps_format():
    d = MK.fixture_plan_v2("box")
    tp = V2.validate_v2(d, "box", _sup("box"))
    assert tp.schema == "v2" and set(V2.reply_of_v2(tp.to_dict())) == set(V2.V2_KEYS)
    assert S.reply_keys() == S.V3_KEYS


@pytest.mark.parametrize("variant", ["fixture", "omit_ph1", "new_phenomenon"])
def test_v2_reply_validates_to_its_phenomena(variant):
    v2 = MK.fixture_plan_v2("box", variant)
    assert V2.validate_v2(v2, "box", _sup("box")).phenomena == v2["phenomena"]      # the v2 reply itself validates to the same list


def test_dispatcher_rejects_a_v2_reply_naming_the_legacy_module():
    with pytest.raises(S.PlanRejected) as e:
        S.validate(MK.fixture_plan_v2("box"), "box", _sup("box"))
    assert e.value.stage == "schema" and "legacy/proposer/schema_v2" in " ".join(e.value.reasons)
