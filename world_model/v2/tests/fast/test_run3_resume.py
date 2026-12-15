"""runs/carry/run3_geo.py --resume: which worlds count as done.

  test_error_record_runs_again        a record with outcome "error" (a crashed world) is not done; a finished record is
  test_other_configuration_refused    a finished record of another task / spec / noise / review clearance stops --resume (one --out = one configuration)
  test_review_clearance_must_match    a DIAGNOSTIC review record is done only for the same clearance; a plain run refuses it
  test_fixed_and_drawn_scenes_...     a drawn record is refused by --nominal --resume
  test_nominal_reaches_...            --nominal builds the fixed scene and is written into the record
"""
import json

import pytest

from world_model.v2.runs.carry import geom_loop as GL
from world_model.v2.runs.carry import run3_geo as R3

CFG = ("box_stand", "mock:geo:oracle", "clean")


def _rec(out, i, outcome="refused", task="box_stand", spec="mock:geo:oracle", noise="clean", assumptions=()):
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


def test_fixed_and_drawn_scenes_do_not_mix(tmp_path):
    _rec(tmp_path, 0)
    with pytest.raises(SystemExit, match="drawn scene"):
        R3.done_worlds(tmp_path, *CFG, nominal=True)


def test_nominal_reaches_the_scene_builder_and_the_record(tmp_path, monkeypatch):
    from world_model.v2.envs.table_behind import worlds as SM
    seen = []
    monkeypatch.setattr(SM, "behind_world", lambda task, i, nominal=False: (seen.append(nominal), "W"))
    monkeypatch.setattr(GL, "run_world_geo", lambda task, i, world, g: dict(schema=GL.SCHEMA, task=task, world=i, outcome="refused", wall_s=0.0))
    monkeypatch.setattr(R3, "add_scoring", lambda rec, world: None)
    (tmp_path / "worlds").mkdir()
    for nom in (True, False):
        R3.job(("box_stand", 0, dict(spec=CFG[1], noise="clean", cache_dir=str(tmp_path), out_dir=str(tmp_path), task="box_stand", noise_seed=1000, nominal=nom)))
        assert json.loads((tmp_path / "worlds" / "w00.json").read_text())["nominal_scene"] is nom
    assert seen == [True, False]


def test_the_scripted_proposer_aims_at_the_scene_that_is_run(tmp_path, monkeypatch):
    """the oracle plan of --nominal ends at the fixed scene's goal, not at the drawn one (world 2: the two goals are about 10 cm apart)."""
    from world_model.v2.proposer import mock as MK
    plans = []
    monkeypatch.setattr(GL, "run_world_geo", lambda task, i, world, g: (plans.append(MK.oracle_plan(task, i)), dict(schema=GL.SCHEMA, task=task, world=i, outcome="refused", wall_s=0.0))[1])
    monkeypatch.setattr(R3, "add_scoring", lambda rec, world: None)
    (tmp_path / "worlds").mkdir()
    for nom in (True, False, True):
        R3.job(("box_stand", 2, dict(spec=CFG[1], noise="clean", cache_dir=str(tmp_path), out_dir=str(tmp_path), task="box_stand", noise_seed=1000, nominal=nom)))
    route = lambda p: next(s["args"]["route"] for s in p["steps"] if s["skill"] == "base_move")
    assert len(plans) == 3 and route(plans[0]) == route(plans[2]) != route(plans[1])
