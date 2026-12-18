"""S2 observability (12-15), with the simulation: the failure renders, the scene digest, the reach map and the what-if queries on the box_stand scene (nominal world, truth boxes as a 2 mm set), and the
renders on the box_shelf scene at the saved shelf G1 configurations.  CPU only (MUJOCO_GL=osmesa).  SIMULATION ONLY, no network, no model call.

Examples are written to $AC_EXAMPLES (default: the pytest tmp dir).  Timings are printed (pytest -s).

  test_render_box_stand_config      a record with the 18 / 27-vector config: top + front images, numbers, no side_slot (no slot in box_stand)
  test_render_colours_a_collision   a configuration with arms inside the counter: pairs < CLEARANCE_MIN, red pixels in the image
  test_render_planned_poses         the plan's grasp / travel base pose
  test_render_box_shelf             the shelf scene at the saved G1 configs: side_slot camera exists; needs the box_shelf task (commit 88c9471b), skipped without it
  test_digest_box_stand             the digest of the set: supports, object, no slot, base free space, cards; JSON-able
  test_reach_map_small_grid         2 cells: structure, image, per-cell fields, cache re-read
  test_what_if_box_stand            the four what-if queries on the set backend (contract keys; guarantee types)
"""
import json
import os
import pathlib
import time

import numpy as np
import pytest

from world_model.v2.backends import config_pose as CP
from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends import geom_world as GW
from world_model.v2.backends import model_query as MQ
from world_model.v2.backends import reach_map as RM
from world_model.v2.backends import scene_digest as SD
from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.core import results as RES
from world_model.v2.perception.carry import failure_views as FV

SOL = pathlib.Path(RES.HPP_SOLUTION_STAND) / "solution.json"
SHELF_SOL = pathlib.Path("/data/local/ss5772/box_stand_work/tilt_gate3/s0/solution.json")


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = pathlib.Path(os.environ.get("AC_EXAMPLES", tmp_path_factory.mktemp("ac")))
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="module")
def gw():
    from world_model.v2.tests.sim.test_hpp_scene import _truth_set
    w = CS.build_world("box_stand")
    m = BS.build_spec(w, **BS.build_kw("box_stand")).compile()
    return GW.GeomWorld(_truth_set(m, w), "box_stand", base_world=w)


@pytest.fixture(scope="module")
def junction():
    if not SOL.exists():
        pytest.skip(f"no stored HPP solution at {SOL}")
    return json.loads(SOL.read_text())["junction_q"]


PLAN = dict(steps=[dict(skill="base_move", args=dict(route=[dict(line=-0.05)], arms="pregrasp")), dict(skill="grasp", args=dict(side="same")),
                   dict(skill="base_move", args=dict(route=[dict(line=-0.5), dict(turn=180), dict(line=0.5)]))])


def _png_size(path):
    from PIL import Image
    return Image.open(path).size


def test_render_box_stand_config(gw, junction, out):
    rec = dict(kind="no_path", config=junction["JG"], evidence=dict(colliding_pairs=dict(value=[["robot/left_arm_link5_0", "env/counter_part3_0", -0.003]], unit="m", tag="MODEL")))
    t = time.time()
    res = FV.render_failure("box_stand", gw, rec, PLAN, out / "box_stand_JG")
    print(f"\nrender_failure box_stand JG: {time.time() - t:.1f} s; {[r['path'] for r in res]}")
    assert [r["label"] for r in res] == ["top", "front"]
    for r in res:
        assert pathlib.Path(r["path"]).exists() and _png_size(r["path"]) == FV.SIZE
        assert "min clearance scene" in r["note"] and "failing configuration" in r["note"]
    an = FV.analyse_failure("box_stand", gw, rec, PLAN)
    assert an["unresolved"] == [] and an["hit"]["red"] and an["hit"]["orange"]           # the record's pair resolves in the measured model (stand = one block: counter_part3 -> counter)
    assert an["pairs"]["world"] and an["pairs"]["world"][0][2] > 0.0                     # JG is a valid hold: the nearest scene part is clear
    an2 = FV.analyse_failure("box_stand", gw, dict(config=junction["JG"]), PLAN)
    assert an2["hit"]["red"] == set()
    assert len(junction["JG"]) == 27                                                     # the HPP layout with the crate pose [x y z qx qy qz qw]: placed, quaternion order converted
    m, d = an2["m"], an2["d"]
    oid = m.body("obj").id
    assert np.allclose(d.xpos[oid], junction["JG"][20:23], atol=1e-9) and abs(abs(d.xquat[oid][0]) - 1.0) < 1e-9


def test_render_colours_a_collision(gw, junction, out):
    cfg = np.array(junction["JG"], float)
    cfg[0] += 0.30                                                                     # the base 0.3 m toward the counter: arms inside it
    rec = dict(config=cfg.tolist())
    an = FV.analyse_failure("box_stand", gw, rec, PLAN)
    bad = [p for p in an["pairs"]["world"] + an["pairs"]["arm_arm"] if p[2] < FV.CL.CLEARANCE_MIN]
    assert bad and an["hit"]["red"] and an["hit"]["orange"]
    res = FV.render_failure("box_stand", gw, rec, PLAN, out / "box_stand_collision")
    from PIL import Image
    px = np.asarray(Image.open(res[0]["path"]).convert("RGB")).astype(int)
    red = (px[:, :, 0] > 200) & (px[:, :, 1] < 60) & (px[:, :, 2] < 60)
    assert red[130:].sum() > 50, "no red link pixels in the top view"                    # below the text band
    assert "mm" in res[0]["note"] and "(" in res[0]["note"]


def test_render_planned_poses(gw, out):
    for pose in ("grasp", "travel"):
        res = FV.render_failure("box_stand", gw, dict(), PLAN, out / f"box_stand_{pose}", pose=pose)
        assert [r["label"] for r in res] == ["top", "front"] and f"planned {pose}" in res[0]["note"]
    an = FV.analyse_failure("box_stand", gw, dict(), PLAN, pose="travel")
    nb = CP.nominal_base(gw)
    assert np.allclose(an["base"], (nb[0] - 1.05, nb[1], nb[2] + np.pi), atol=1e-9)         # back 0.05 (pre-grasp), back 0.5, turn 180, 0.5 along the new heading


def test_render_box_shelf(out):
    from world_model.v2.core import tasks as TK
    try:
        TK.task("box_shelf")
    except Exception:
        pytest.skip("the box_shelf task is not registered (needs commit 88c9471b from box-shelf-1214)")
    if not SHELF_SOL.exists():
        pytest.skip(f"no saved shelf solution at {SHELF_SOL}")
    from world_model.v2.envs.table_behind.worlds import behind_world
    w = behind_world("box_shelf", 0, nominal=True)[1]
    scene = CP.PointScene("box_shelf", w)                                                # no measured set of the shelf yet (S0): the nominal scene stands in
    jq = json.loads(SHELF_SOL.read_text())["junction_q"]
    for name in ("JB", "JG"):
        rec = dict(kind="no_path", config=jq[name])
        t = time.time()
        res = FV.render_failure("box_shelf", scene, rec, dict(steps=[]), out / f"box_shelf_{name}")
        print(f"\nbox_shelf {name}: {time.time() - t:.1f} s {[(r['label'], r['path']) for r in res]}")
        assert [r["label"] for r in res] == ["top", "front", "side_slot"]
        an = FV.analyse_failure("box_shelf", scene, rec, dict(steps=[]))
        print(name, "pairs", {k: [(a, b, round(c, 4)) for a, b, c, _, _ in v[:3]] for k, v in an["pairs"].items()})


def test_digest_box_stand(gw):
    t = time.time()
    dg = SD.scene_digest("box_stand", gw)
    print(f"\ndigest: {time.time() - t:.1f} s\n" + "\n".join(dg["lines"]))
    json.dumps(dg)
    assert [s["name"] for s in dg["supports"]] == ["counter", "counter2"] and dg["object"]["name"] == "crate" and dg["slots"] == []
    txt = "\n".join(dg["lines"])
    assert "MEASURED" in txt and "MODEL" in txt and "ASSUMED" in txt and "slots: none" in txt
    assert dg["base"]["free_space"]["+x"]["value"] is not None and 0.0 < dg["base"]["free_space"]["+x"]["value"] < 0.5          # the counter is just in front of the base
    assert dg["cards"]["base_card"]["tracking_margin"]["tag"].startswith("MEASURED")


def test_reach_map_small_grid(gw, out):
    grid = dict(dx_m=(0.0, 0.1), dy_m=(0.0, 0.0), dyaw_deg=(0.0, 0.0), dxy_m=0.1)
    t = time.time()
    rm = RM.reach_map("box_stand", gw, PLAN, grid=grid, out_dir=out)
    print(f"\nreach_map 2 cells: {time.time() - t:.1f} s, solve_s {rm['solve_s']}, cached {rm['n_cached']}")
    assert rm["n"] == 2 and rm["tag"] == "SAMPLED" and pathlib.Path(rm["image"]).exists()
    c0 = next(c for c in rm["grid"] if c["dx"] == 0.0)
    assert c0["ok"] and c0["left_ik"] and c0["right_ik"] and c0["margin_min"] > 0.0 and c0["clear_min_m"] > CP.CL.CLEARANCE_MIN
    assert rm["best"] and rm["best"][0]["dx"] == 0.0 and rm["plan_cell"]["ok"]                    # the plan's pre-grasp pose (dx = -0.05) holds
    t = time.time()
    rm2 = RM.reach_map("box_stand", gw, PLAN, grid=grid, out_dir=out)
    assert rm2["n_cached"] == 2 and rm2["grid"] == rm["grid"] and time.time() - t < 30


def test_what_if_box_stand(gw):
    be = GW
    res = {}
    for name, q in (("shift0", {"skill": "base_shift", "args": {"dx": 0.0}}), ("shift_far", {"skill": "base_shift", "args": {"dx": 0.3}}), ("lead_l", {"skill": "lead_arm", "args": {"arm": "left"}}),
                    ("roll", {"skill": "roll_flip", "args": {}}), ("front", {"skill": "approach_from", "args": {"dir": "front"}}), ("back", {"skill": "approach_from", "args": {"dir": "back"}})):
        t = time.time()
        a = MQ.answer(q, "box_stand", be, gw, geometry_mode=True)
        res[name] = a
        print(f"\n{name}: {time.time() - t:.1f} s status={a['status']} verdict={a.get('verdict')} guarantee={a.get('guarantee')} why={a['why'][:150]}")
        assert set(a) >= {"query", "status", "verdict", "evidence", "guarantee", "why"} and a["status"] in ("ok", "refused")
    assert res["shift0"]["status"] == "ok" and res["shift0"]["verdict"] is True and res["shift0"]["guarantee"] == "sampled" and res["shift0"]["evidence"]["n_members"] >= 1
    assert res["shift_far"]["verdict"] is False and res["shift_far"]["guarantee"] == "refuted"
    assert res["lead_l"]["status"] == "ok" and set(res["lead_l"]["evidence"]["margin_by_arm"]) == {"left", "right"}
    assert res["roll"]["status"] == "ok" and set(res["roll"]["evidence"]) >= {"roll_0", "roll_180", "rolls_that_hold"}
    assert res["front"]["status"] == "ok" and np.allclose(res["front"]["evidence"]["base_offset"], [0.0, 0.0, 0.0], atol=1e-9)
    assert res["back"]["status"] in ("ok", "refused") and (res["back"]["status"] == "refused" or res["back"]["verdict"] in (True, False))
