"""planners/hpp_planner.check_solution_world: a saved HPP solution is refused (reason solution_world_mismatch) when the world it is run in is not the one it was planned for.

The case: stela_sol_copy/w2 was planned for the fixed scene (crate x 0.3799, counter2 x -1.4006) and run in drawn world 2 (crate x 0.3317, counter2 x -1.4962, yaw -3 deg): the box was
put over the stand edge and fell.  Synthetic files with those numbers, no sim."""
import json
import math
import pathlib

import numpy as np

import pytest

from world_model.v2.core.types import PlanRefused
from world_model.v2.core import results as R
from world_model.v2.planners import hpp_planner as HPL
from world_model.v2.runs import hpp_wb_smoke as WB


def _write(tmp, crate=(0.3799, -0.22, 0.0), c1=(0.4, -0.22, 0.0), c2=(-1.4006, -0.2, 0.0)):
    (tmp / "env").mkdir()
    q = (0.0, 0.0, math.sin(crate[2] / 2), math.cos(crate[2] / 2))
    (tmp / "problem.json").write_text(json.dumps(dict(crate_pose=[crate[0], crate[1], 0.72, *q], files=dict(env_still_urdf=str(tmp / "env" / "env.urdf")))))
    link = lambda n, p: (f'<joint name="{n}_fix" type="fixed"><parent link="env_root"/><child link="{n}"/><origin xyz="{p[0]} {p[1]} 0.36" rpy="0 0 {p[2]}"/></joint>'
                         f'<link name="{n}"><collision><geometry><box size="0.35 1.0 0.72"/></geometry></collision></link>')
    (tmp / "env" / "env.urdf").write_text('<robot name="env"><link name="env_root"/>' + link("counter", c1) + link("counter2", c2) + "</robot>")
    return tmp


def _world(crate=(0.3799, -0.22, 0.0), c1=(0.4, -0.22, 0.0), c2=(-1.4006, -0.2, math.pi)):
    return dict(crate=crate, counter=c1, counter2=c2)          # the sim's counter2 geom is the half-turn mirror of the planner's link


# a measured table (same format as geom_noise_stand_*/halfwidth_clean.json: {"stand:<entity>": {field: {"max": half-width, "n": n}}}); numbers = the stand study's
HT = ("counter", "counter2")        # the stand: symmetric under a half turn (decided from the model, test_half_turn_symmetric_is_read_from_the_model)
TABLE = {"stand:counter": dict(cx=0.0006521554541370489, cy=0.0007793626475225135, yaw=0.004692945967253448), "stand:counter2": dict(cx=0.0006494169358421953, cy=0.0007350003446077724, yaw=0.0025498755294327546), "stand:crate": dict(cx=0.0003150936366759227, cy=0.000847948348007499, yaw=0.0006768027151096145)}


def _table(tmp, drop=None):
    root = tmp / "tbl"
    root.mkdir()
    t = {k: {f: dict(max=v, n=50) for f, v in d.items()} for k, d in TABLE.items() if k != drop}
    (root / "halfwidth_clean.json").write_text(json.dumps(t))
    return root


def _tol(tmp, monkeypatch, drop=None):
    monkeypatch.setattr(R, "GEOM_NOISE_STAND", str(_table(tmp, drop)))
    return WB.derive_tol("box_stand", "clean")


def test_tolerance_is_derived_from_the_measured_table(tmp_path, monkeypatch):
    tol = _tol(tmp_path, monkeypatch)
    assert tol["counter"]["m"] == pytest.approx(math.hypot(0.0006521554541370489, 0.0007793626475225135)) and tol["counter"]["rad"] == pytest.approx(0.004692945967253448)
    assert tol["crate"]["m"] == pytest.approx(math.hypot(0.0003150936366759227, 0.000847948348007499)) and tol["counter2"]["rad"] == pytest.approx(0.0025498755294327546)
    assert "MEASURED" in tol["crate"]["src"] and "n=50" in tol["crate"]["src"]


def test_missing_table_or_entity_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "GEOM_NOISE_STAND", str(tmp_path / "nowhere"))
    with pytest.raises(PlanRefused) as e:
        WB.derive_tol("box_stand", "clean")
    assert e.value.info["reason"] == "err_table_missing"
    with pytest.raises(PlanRefused) as e:
        _tol(tmp_path, monkeypatch, drop="stand:counter2")
    assert e.value.info["reason"] == "err_table_missing"
    with pytest.raises(PlanRefused) as e:                      # a tolerance dict without an entity of the world: refused, not passed
        HPL.check_solution_world(_write(tmp_path / "s"), _world(), tol={"crate": dict(m=1.0, rad=1.0)}, half_turn=HT) if (tmp_path / "s").mkdir() is None else None
    assert e.value.info["reason"] == "err_table_missing"


def test_same_world_passes(tmp_path, monkeypatch):
    tol = _tol(tmp_path, monkeypatch)
    r = HPL.check_solution_world(_write(tmp_path / "w"), _world(), tol=tol, half_turn=HT) if (tmp_path / "w").mkdir() is None else None
    assert r["max_pos_m"] == pytest.approx(0.0, abs=1e-9) and r["max_yaw_deg"] == pytest.approx(0.0, abs=1e-6)     # half turn of a support is no mismatch


def test_world_3_style_measurement_error_passes(tmp_path, monkeypatch):
    """world 3's own plan (planned on the MEASURED scene): counter 0.5 mm / 0.269 deg off the sim, crate 0.14 mm, counter2 0.61 mm -> inside the measured error of the stand table."""
    tol = _tol(tmp_path, monkeypatch)
    w = _world(crate=(0.3799 + 0.00014, -0.22, math.radians(0.012)), c1=(0.4 + 0.0005, -0.22, 0.004693001007165298), c2=(-1.4006 + 0.0006, -0.2, math.pi + math.radians(0.011)))
    HPL.check_solution_world(_write(tmp_path / "w3") if (tmp_path / "w3").mkdir() is None else None, w, tol=tol, half_turn=HT)


def test_drawn_world_2_against_the_fixed_scene_plan_is_refused(tmp_path, monkeypatch):
    tol = _tol(tmp_path, monkeypatch)
    w = _world(crate=(0.3317, -0.2235, math.radians(-5.84)), c2=(-1.4962, -0.2399, math.pi - 0.0523))
    (tmp_path / "s2").mkdir()
    with pytest.raises(PlanRefused) as e:
        HPL.check_solution_world(_write(tmp_path / "s2"), w, tol=tol, half_turn=HT)
    assert e.value.info["reason"] == HPL.SOLUTION_WORLD_MISMATCH == "solution_world_mismatch"
    rows = {r["entity"]: r for r in e.value.info["rows"]}
    assert rows["crate"]["d_pos_m"] == pytest.approx(0.0483, abs=2e-3) and rows["counter2"]["d_pos_m"] > 0.09
    assert "crate" in str(e.value) and "counter2" in str(e.value) and "counter:" not in str(e.value)


def test_just_over_the_measured_error_is_refused(tmp_path, monkeypatch):
    tol = _tol(tmp_path, monkeypatch)
    (tmp_path / "a").mkdir()
    d = _write(tmp_path / "a")
    with pytest.raises(PlanRefused):
        HPL.check_solution_world(d, _world(c1=(0.4, -0.22, math.radians(0.28))), tol=tol, half_turn=HT)                    # counter yaw 0.28 deg > 0.00469 rad = 0.2687 deg
    with pytest.raises(PlanRefused):
        HPL.check_solution_world(d, _world(crate=(0.3799 + 0.0011, -0.22 + 0.0008, 0.0)), tol=tol, half_turn=HT)        # crate 1.36 mm > hypot(0.32, 0.85) = 0.91 mm
    HPL.check_solution_world(d, _world(crate=(0.3799 + 0.0003, -0.22, 0.0)), tol=tol, half_turn=HT)


def test_the_override_is_one_tolerance_for_tests(tmp_path):
    d = _write(tmp_path)
    HPL.check_solution_world(d, _world(crate=(0.3799 + 0.002, -0.22, 0.0)), tol_m=0.003, tol_deg=1.0, half_turn=HT)
    with pytest.raises(PlanRefused):
        HPL.check_solution_world(d, _world(crate=(0.3799 + 0.002, -0.22, 0.0)), tol_m=0.001, tol_deg=1.0, half_turn=HT)


@pytest.mark.skipif(not (pathlib.Path(R.GEOM_NOISE_STAND) / "halfwidth_clean.json").exists(), reason="the stand noise study is not on this machine")
def test_the_real_stand_and_shelf_tables_give_a_tolerance_for_every_entity():
    for task in ("box_stand", "box_shelf"):
        tol = WB.derive_tol(task, "clean")
        assert set(tol) == {"crate", "counter", "counter2"} and all(t["m"] > 0 and t["rad"] > 0 for t in tol.values())


def test_a_shelf_turned_180_deg_is_refused_a_stand_is_not(tmp_path, monkeypatch):
    """the shelf (back panel, side walls) is not symmetric under a half turn: its yaw is compared in full, so the goal shelf turned by pi is a mismatch; the stand turned by pi is the same stand."""
    tol = _tol(tmp_path, monkeypatch)
    (tmp_path / "t").mkdir()
    d = _write(tmp_path / "t")
    turned = _world(c2=(-1.4006, -0.2, math.pi))
    HPL.check_solution_world(d, turned, tol=tol, half_turn=("counter", "counter2"))              # stand: symmetric
    with pytest.raises(PlanRefused) as e:
        HPL.check_solution_world(d, turned, tol=tol, half_turn=("counter",))                       # shelf goal board: not symmetric
    assert e.value.info["reason"] == "solution_world_mismatch" and "counter2" in str(e.value) and "180.00" in str(e.value)
    with pytest.raises(PlanRefused):
        HPL.check_solution_world(d, turned, tol=tol)                                               # default: nothing is assumed symmetric


_XML = """<mujoco><worldbody>
<geom name="counter" type="box" size="0.2 0.5 0.05" pos="0 0 0.7"/>
{parts}
</worldbody></mujoco>"""


def _symmetric(parts):
    import mujoco
    m = mujoco.MjModel.from_xml_string(_XML.format(parts=parts))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return WB.half_turn_symmetric(m, d, "counter")


def test_half_turn_symmetric_is_read_from_the_model():
    legs = '<geom name="counter_part0" type="box" size="0.01 0.02 0.3" pos="0.15 0.4 0.35"/><geom name="counter_part1" type="box" size="0.01 0.02 0.3" pos="-0.15 -0.4 0.35"/>'
    assert _symmetric("")                                                 # a bare slab
    assert _symmetric(legs)                                               # legs in mirrored pairs (the stand)
    back = '<geom name="counter_part0" type="box" size="0.2 0.01 0.3" pos="0 0.49 0.4"/>'
    assert not _symmetric(back)                                           # a back panel on one side only (the shelf)
    assert not _symmetric('<geom name="counter_part0" type="cylinder" size="0.05 0.3" pos="0 0 0.4"/>')     # not a box: compare the full yaw


def _meta(d, noise="zed2i_lab", name="plan_meta.json"):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(dict(noise=noise)))


def test_the_noise_level_is_the_plans_own(tmp_path):
    sol = tmp_path / "run" / "hpp" / "w"
    sol.mkdir(parents=True)
    with pytest.raises(PlanRefused) as e:                              # no record, nothing declared: fail closed
        WB.plan_record(sol, "box_stand")
    assert e.value.info["reason"] == "err_table_missing"
    assert WB.plan_record(sol, "box_stand", noise="clean")["noise"] == "clean"       # declared for a folder with no record
    _meta(tmp_path / "run", noise="clean", name="CONFIG.json")           # the run's CONFIG.json, two levels up
    assert WB.plan_record(sol, "box_stand")["noise"] == "clean"
    _meta(sol, noise="zed2i_lab")                                       # plan_meta.json written at build time wins
    r = WB.plan_record(sol, "box_stand")
    assert r["noise"] == "zed2i_lab" and r["src"].endswith("plan_meta.json")
    with pytest.raises(PlanRefused):                                    # a declaration that disagrees with the record
        WB.plan_record(sol, "box_stand", noise="clean")


def test_config_json_err_table_repr_is_read(tmp_path):
    sol = tmp_path / "run" / "hpp" / "w"
    sol.mkdir(parents=True)
    (tmp_path / "run" / "CONFIG.json").write_text(json.dumps(dict(noise="clean", err_table=str(dict(path="/x/halfwidth_clean.json", sha256="ab")))))
    assert WB.plan_record(sol, "box_stand")["err_table"] == "/x/halfwidth_clean.json"
