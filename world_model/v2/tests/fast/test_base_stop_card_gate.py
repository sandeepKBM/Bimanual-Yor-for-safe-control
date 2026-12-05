"""Owner gate (11-17): the MEASURED base-stop card is read only when it is valid for the command (USER 11-17: MISSING unless the command matches;
the card is a property of the base per command, no plan match).  No physics run.
PYTHONPATH=. python -m pytest -q world_model/v2/adapters/tests/test_base_stop_card_gate.py"""
import json

import pytest

from world_model.v2.backends import rule1_contents as RC

GOOD = dict(n=10, commands=[0.5], extra_overshoot_m=0.006, extra_overshoot_rad=0.009, settle_s=0.31, n_not_at_rest=0, U_kinds=[],
            extra_lateral_m=0.002, extra_yaw_rad=0.001)


def _card(tmp_path, **kw):
    c = dict(GOOD, **kw)
    c = {k: v for k, v in c.items() if v is not ...}
    p = tmp_path / "CARD.json"
    p.write_text(json.dumps(c))
    return p


def test_valid_card_for_its_command(tmp_path):
    c = RC.base_stop_card(_card(tmp_path), cmd=0.5)
    assert c is not None and c["card_cmd"] == 0.5 and c["extra_overshoot"] == dict(line=0.006, turn=0.009)
    assert c["extra_lateral_m"] == 0.002 and c["extra_yaw_rad"] == 0.001


@pytest.mark.parametrize("bad", [dict(commands=[0.25]), dict(n_not_at_rest=1), dict(U_kinds=["wheel_liftoff"]), dict(extra_overshoot_m=float("nan")),
                                 dict(settle_s=-0.1), dict(extra_lateral_m=-0.01), dict(extra_overshoot_rad=...)])
def test_invalid_card_is_missing(tmp_path, bad):
    assert RC.base_stop_card(_card(tmp_path, **bad), cmd=0.5) is None


def test_no_command_or_no_file_is_missing(tmp_path):
    assert RC.base_stop_card(_card(tmp_path), cmd=None) is None
    assert RC.base_stop_card(tmp_path / "nope.json", cmd=0.5) is None


def test_old_card_without_drift_gives_none_drift(tmp_path):
    c = RC.base_stop_card(_card(tmp_path, extra_lateral_m=..., extra_yaw_rad=...), cmd=0.5)
    assert c is not None and c["extra_lateral_m"] is None and c["extra_yaw_rad"] is None


def test_per_command_values_are_used(tmp_path):
    per = {"0.25": dict(GOOD, extra_lateral_m=0.0028), "0.5": dict(GOOD, extra_lateral_m=0.0052)}
    p = _card(tmp_path, commands=[0.25, 0.5], extra_lateral_m=0.0052, per_cmd=per)
    assert RC.base_stop_card(p, cmd=0.25)["extra_lateral_m"] == 0.0028
    assert RC.base_stop_card(p, cmd=0.5)["extra_lateral_m"] == 0.0052
    bad = dict(per, **{"0.25": dict(GOOD, n_not_at_rest=2)})                       # (overwrites the same CARD.json)
    assert RC.base_stop_card(_card(tmp_path, commands=[0.25, 0.5], per_cmd=bad), cmd=0.25) is None


def test_no_card_path_is_missing(monkeypatch):
    monkeypatch.setattr(RC, "BASE_STOP_CARD", None)
    assert RC.base_stop_card(cmd=0.5) is None
