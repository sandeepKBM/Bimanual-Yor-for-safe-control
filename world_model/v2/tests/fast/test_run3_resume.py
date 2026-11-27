"""runs/carry/run3_geo.py --resume: which worlds count as done.

  test_error_record_runs_again        a record with outcome "error" (a crashed world) is not done; a finished record is
  test_other_configuration_refused    a finished record of another task / spec / noise / review clearance stops --resume (one --out = one configuration)
  test_review_clearance_must_match    a DIAGNOSTIC review record is done only for the same clearance; a plain run refuses it
"""
import json

import pytest

from world_model.v2.runs.carry import geom_loop as GL
from world_model.v2.runs.carry import run3_geo as R3

CFG = ("box_bookcase", "mock:geo:oracle", "clean")


def _rec(out, i, outcome="refused", task="box_bookcase", spec="mock:geo:oracle", noise="clean", assumptions=()):
    d = out / "worlds"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"w{i:02d}.json").write_text(json.dumps(dict(schema=GL.SCHEMA, task=task, world=i, outcome=outcome, proposer=dict(spec=spec),
                                                      geometry=dict(noise=noise), assumptions=list(assumptions))))


def test_error_record_runs_again(tmp_path):
    _rec(tmp_path, 0)
    _rec(tmp_path, 1, outcome="error")
    assert R3.done_worlds(tmp_path, *CFG) == {0}
    assert R3.done_worlds(tmp_path) == {0}


@pytest.mark.parametrize("kw", [dict(task="tray6_behind"), dict(spec="mock:geo:ok"), dict(noise="table")])
def test_other_configuration_refused(tmp_path, kw):
    _rec(tmp_path, 0)
    _rec(tmp_path, 3, **kw)
    with pytest.raises(SystemExit, match="another configuration"):
        R3.done_worlds(tmp_path, *CFG)


def test_review_clearance_must_match(tmp_path):
    _rec(tmp_path, 0, assumptions=["DIAGNOSTIC review: base-move sweep clearance 20 mm in place of CLEARANCE_MIN (ASSUMED 5 mm); not the adopted value"])
    assert R3.done_worlds(tmp_path, *CFG, review_base_clearance_m=0.02) == {0}
    for v in (None, 0.01):
        with pytest.raises(SystemExit, match="another configuration"):
            R3.done_worlds(tmp_path, *CFG, review_base_clearance_m=v)
