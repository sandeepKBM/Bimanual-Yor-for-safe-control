"""SYNTHETIC TEST FIXTURE (11-21): an end-error card with loaded keys for tasks that have no measured `loaded:<task>/<level>` key yet, so a test of a carry compile / run tests its own logic.
Not a measurement: path_dev.dev_max_m = DEV_M (0 = the old margin-less behaviour), tag "SYNTHETIC TEST FIXTURE".  The real card is read for every other key; there is NO production fallback."""
import json

import pytest

from world_model.v2.stack.planners import base_route as BR

TASKS = ("box_bookcase", "box_behind", "tray6_behind")
DEV_M = 0.0
FULL = dict(n_segments_max=BR.MAX_SEGMENTS, line_m_max=BR.MAX_LINE_M, turn_deg_max=BR.MAX_TURN_DEG)


def synthetic_card(tasks=TASKS, dev_m=DEV_M) -> dict:
    card = json.loads(BR._card_file(BR.END_CARD).read_text())
    for t in tasks:
        for lv in ("L1", "L2", "L3"):
            card["per"].setdefault(f"loaded:{t}/{lv}", dict(valid=True, covered=dict(FULL), U_kinds=[], n=0, path_dev=dict(dev_max_m=dev_m, n=0, tag="SYNTHETIC TEST FIXTURE", statistic="none: not measured")))
    for arms in ("tucked", "pregrasp"):                       # pre-grasp keys the real card has not measured yet: a path_dev only (the real box / validity stay as they are, or an empty key)
        for lv in ("L1", "L2", "L3"):
            e = card["per"].setdefault(f"{arms}/{lv}", {})
            e.setdefault("path_dev", dict(dev_max_m=dev_m, n=0, tag="SYNTHETIC TEST FIXTURE", statistic="none: not measured"))
    card["synthetic"] = "SYNTHETIC TEST FIXTURE: loaded keys added for tests"
    return card


@pytest.fixture
def synthetic_loaded_card(monkeypatch, tmp_path):
    p = tmp_path / "SYNTHETIC_CARD.json"
    p.write_text(json.dumps(synthetic_card()))
    monkeypatch.setattr(BR, "END_CARD", str(p))
    return str(p)


@pytest.fixture(scope="module")
def synthetic_loaded_card_module(tmp_path_factory):
    """module-scoped twin of `synthetic_loaded_card` (for module-scoped fixtures)."""
    p = tmp_path_factory.mktemp("synthetic_card") / "SYNTHETIC_CARD.json"
    p.write_text(json.dumps(synthetic_card()))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BR, "END_CARD", str(p))
        yield str(p)
