"""F3/PR10 (11-13): probe.l_admit_max does not raise for the table-behind tasks and returns a finite load above the empty mass."""
import math

import pytest

from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.backends.carry import probe as PR
from world_model.v2.core.types import PlanRefused


def test_l_admit_max_tray6_behind_and_box_behind(monkeypatch):
    """scripted rest pose: finite limits.  closed_chain (the default, 3ad9bb8): tray6_behind has no hold pose and box_behind has no MEASURED loaded
    end-error key (loaded:box_behind/<cmd>, stop card deferred by the USER 2026-12-04): both are refused at planning, never given a number."""
    monkeypatch.setenv("BIMANUAL_PLANNER", "scripted")
    for task in ("tray6_behind", "box_behind"):
        v = PR.l_admit_max(task)
        assert math.isfinite(v) and v >= PR.empty_mass(task)
    monkeypatch.setenv("BIMANUAL_PLANNER", "closed_chain")
    with pytest.raises(NH.GraspUnreachable):
        PR.l_admit_max("tray6_behind")
    with pytest.raises(PlanRefused, match="missing_card"):
        PR.l_admit_max("box_behind")
