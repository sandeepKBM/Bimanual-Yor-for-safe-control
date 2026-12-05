"""Golden of geom_prior.draw(task, i): the draw depends on the dict key order of GEOM_PRIOR (one rng stream, keys drawn in order), so a reorder or a
new key silently changes every world.  Fast, no sim.  Regenerate on an INTENDED change only:
  PYTHONPATH=. python -m world_model.v2.tests.fast.test_geom_prior_draw_golden --write"""
import json
import sys
from pathlib import Path

import pytest

from world_model.v2.nero.base import geom_prior as GPR

TASKS = ("box_bookcase", "box_bookcase_v2", "tray6_behind", "box_behind")
N_WORLDS = 50
DATA = Path(__file__).parent / "geom_prior_draw_golden.json"            # beside the other baselines (a data/ folder is git-ignored)


def _live():
    return {t: [{k: round(float(v), 12) for k, v in GPR.draw(t, i).items()} for i in range(N_WORLDS)] for t in TASKS}


def write():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(_live(), indent=1) + "\n")
    print("wrote", DATA)


@pytest.mark.parametrize("task", TASKS)
def test_draw_matches_golden(task):
    gold = json.loads(DATA.read_text())[task]
    live = _live()[task]
    assert len(gold) == len(live) == N_WORLDS
    for i, (g, d) in enumerate(zip(gold, live)):
        assert list(g) == list(d), (task, i, "key order changed")
        for k in g:
            assert abs(g[k] - d[k]) <= 1e-12, (task, i, k, g[k], d[k])


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
