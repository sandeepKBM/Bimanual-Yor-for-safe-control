"""GraspSpec (stack/types.py): defaults, validation, key()."""
import dataclasses

import pytest

from world_model.v2.stack.types import GraspSpec


def test_default():
    g = GraspSpec()
    assert (g.side, g.roll_deg, g.pitch_deg) == ("same", None, 0.0)
    assert g.is_default() and g.key() == "default"


def test_frozen_and_hashable():
    g = GraspSpec()
    with pytest.raises(dataclasses.FrozenInstanceError):
        g.side = "swap"
    assert len({GraspSpec(), GraspSpec("same", None, 0.0), GraspSpec("swap")}) == 2


@pytest.mark.parametrize("kw,key", [
    (dict(side="swap"), "swap:auto:0"),
    (dict(side="same", roll_deg=180, pitch_deg=-10), "same:180:-10"),
    (dict(roll_deg=0), "same:0:0"),
    (dict(pitch_deg=15.5), "same:auto:15.5"),
    (dict(side="swap", roll_deg=180.0), "swap:180:0"),
])
def test_key(kw, key):
    g = GraspSpec(**kw)
    assert not g.is_default() and g.key() == key


@pytest.mark.parametrize("kw", [dict(side="left"), dict(side=""), dict(roll_deg=90), dict(roll_deg=-180), dict(roll_deg="auto")])
def test_validation(kw):
    with pytest.raises(ValueError):
        GraspSpec(**kw)
