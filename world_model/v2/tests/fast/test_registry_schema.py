"""registry lookups and the eval record validator."""
import pytest

from world_model.v2.core import registry
from world_model.v2.runs.eval import schema


def test_registry():
    from world_model.v2.envs.universes.pot import PotUniverse
    assert registry.get("universes", "pot") is PotUniverse
    with pytest.raises(NotImplementedError):
        registry.get("universes", "house")
    with pytest.raises(KeyError):
        registry.get("universes", "nope")


def test_schema_validator():
    rec = schema.build_record(universe="pot", world_id="w", seed=1, theta={}, task="pot", planner="hpp", outcome="ok")
    assert set(schema.KEYS) <= set(rec)
    bad = dict(rec, outcome="maybe")
    with pytest.raises(ValueError):
        schema.validate(bad)
    with pytest.raises(ValueError):
        schema.validate({k: v for k, v in rec.items() if k != "code_rev"})
