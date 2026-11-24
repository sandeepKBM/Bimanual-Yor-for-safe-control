"""grasp_search.py (11-20, step 12 S12-1): the port of the 11-20 box search, generalised to the tray; claw-vs-mug row.  SIMULATION ONLY, CPU, no network.

Fresh plan cache per run (BIMANUAL_PLAN_CACHE).  The 11-20 box per-world JSONs (downloads/bimanual/2026-11-20_grasp_alternatives/02_per_world_json) are the reference of
test_box_table_reproduced; the test skips when they are absent.  Slow tests are marked `slow`."""
import json
import pathlib

import mujoco
import numpy as np
import pytest

from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.runs.carry import grasp_search as GS
from world_model.v2.backends.scenes import contents as SC

REF = pathlib.Path("/common/users/ss5772/downloads/bimanual/2026-11-20_grasp_alternatives/02_per_world_json")


def test_world_info_tray_and_box():
    wt = SM.behind_world("tray6_behind", 0)[1]
    it = GS.world_info(0, wt, "tray6_behind")
    assert it["n_cups"] == 6 and abs(it["crate_size"][0] - wt.tray_lx) < 1e-12 and abs(it["crate_size"][2] - (wt.base_t + wt.rim_h)) < 1e-12
    wb = SM.behind_world("box_bookcase", 0)[1]
    ib = GS.world_info(0, wb, "box_bookcase")
    assert ib["n_cups"] == 0 and ib["crate_size"] == [float(v) for v in wb.box_outer]
    assert abs(ib["crate_yaw_deg"] - 3.7858) < 1e-3                      # 11-20 table, world 0


def test_grasp_specs_are_the_29_non_default():
    sp = GS.grasp_specs()
    assert len(sp) == 29 and len({GS.spec_name(s) for s in sp}) == 29
    assert all(NH._grasp_norm(s) is not None for s in sp)
    assert GS.PITCH_LIST_DEG == (-10, -5, 0, 5, 10)


def test_cup_geoms_tray_only():
    mt, _ = NH._model(SM.behind_world("tray6_behind", 0)[1])
    assert len(CL.cup_geoms(mt)) == 6
    mb, _ = NH._model(SM.behind_world("box_bookcase", 0)[1])
    assert CL.cup_geoms(mb) == []


def test_report_claw_vs_mug_row():
    """a mug moved into a claw: the report has a `cup` key < 0 and the min falls below the 5 mm threshold; box worlds have no `cup` key."""
    w = SC.TrayWorld()
    m, d = NH._model(w)
    NH.set_grip(m, d, shift=NH.SHIFT_M, world=w)
    q = NH.hold_pose(w)
    from world_model.v2.nero.ik import ArmIK
    for s in C.SIDES:
        d.qpos[ArmIK(m, s).qa] = q[s]
    mujoco.mj_forward(m, d)
    base = CL.report(m, d, "obj", welded=C.SIDES, detail=True)
    assert "cup" in base and base["cup"] >= CL.CLEARANCE_MIN, base                   # the nominal hold: mugs clear of the claws
    claw = next(g for g in CL.classify(m, "obj")[0]["left"] if CL._is_grip(m, g))
    cup_body = m.geom(CL.cup_geoms(m)[0]).bodyid[0]
    adr = m.jnt_qposadr[m.body_jntadr[cup_body]]
    d.qpos[adr:adr + 3] = d.geom_xpos[claw]
    mujoco.mj_forward(m, d)
    r = CL.report(m, d, "obj", welded=C.SIDES, detail=True)
    assert r["cup"] < 0 and r["min"] < CL.CLEARANCE_MIN and "cup" in NH._CATS
    assert NH._min_cat(dict(r, pairs=r["pairs"]))[1] == "cup" or r["min"] < 0
    mb, db = NH._model(SC.BoxWorld())
    assert "cup" not in CL.report(mb, db, "obj", welded=C.SIDES)


def test_default_repro_tray_world0():
    """the decomposition's default verdict equals nyu_hold: both refuse (tray world 0, smoke 11-20: J7 over the limit)."""
    w = SM.behind_world("tray6_behind", 0)[1]
    ctx = GS.Ctx(w)
    de = GS.evaluate(ctx, {"left": "left", "right": "right"}, 80, diag=True, check_base=True)
    assert de["ok"] == NH.hold_report(w)["ok"] and de["ok"] is False
    assert de["step"] == "IK (joint limit)"


@pytest.mark.slow
def test_smoke_max_cells(tmp_path):
    r = GS.run_world(0, "tray6_behind", stages=(0, 2), max_cells=3)
    assert r["repro_match"] is True and len(r["grid"]["base_grid"]) == 3 and r["verdict_full"] and r["cpu_tag"] == NH._cpu_tag()
    GS._one((0, "tray6_behind", str(tmp_path), dict(stages=(0,), grid=False)))
    f = tmp_path / "w00.json"
    assert f.exists() and json.loads(f.read_text())["world"] == 0
    assert GS._one((0, "tray6_behind", str(tmp_path), dict(stages=(0,), grid=False)))[1] == "exists"      # resume
    assert "worlds read: 1" in GS.summarize(tmp_path)


@pytest.mark.slow
@pytest.mark.skipif(not REF.exists(), reason="11-20 per-world JSONs missing")
@pytest.mark.parametrize("i", [0, 4, 5])
def test_box_table_reproduced(i):
    """stage 0 on box worlds of the 11-20 table: default verdict, failing step and candidate counts equal the 11-20 JSON; world 5's passing cell (0, 0, -5) passes."""
    ref = json.loads((REF / f"w{i:02d}.json").read_text())
    w = SM.behind_world("box_bookcase", i)[1]
    ctx = GS.Ctx(w)
    de = GS.evaluate(ctx, {"left": "left", "right": "right"}, 80, diag=True, check_base=True)
    assert de["ok"] == ref["default"]["ok"] and de.get("step") == ref["default"].get("step") and de["n_cand"] == ref["default"]["n_cand"]
    if i == 5:
        cell = next(c for c in ref["grid"]["base_grid"] if c["off"] == [0.0, 0.0, -5])
        ctx.set_base((0.0, 0.0, -5))
        r = GS.evaluate(ctx, {"left": "left", "right": "right"}, 0)
        assert r["ok"] == cell["ok"] is True
