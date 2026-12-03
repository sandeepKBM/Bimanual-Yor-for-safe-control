"""end_error_card path deviation (11-21): deviation math on a synthetic straight + turn route, R from a tiny MuJoCo model, per-key aggregation, install merge.  SIMULATION ONLY, CPU."""
import json
import math

import mujoco
import numpy as np
import pytest

from world_model.v2.runs import end_error_card as E
from world_model.v2.backends import base_route as BR
from world_model.v2.backends import base_route as BR

R_STUB = 0.8


def _dev(p0, route, series, R=R_STUB):
    return E.path_deviation(BR.route_poses(p0, route), route, series, R)


def test_straight_lateral_and_yaw():
    route = (("line", 0.5),)
    plan = BR.route_poses((0.0, 0.0, 0.0), route)
    ser = np.array([[x + 0.003, y + 0.01, yaw + 0.02] for _, x, y, yaw in plan])      # 10 mm left, 20 mrad CCW, 3 mm along (along is not counted as lateral)
    r = _dev((0.0, 0.0, 0.0), route, ser)
    assert r["path_lat_max_m"] == pytest.approx(0.01, abs=1e-9) and r["path_yaw_max_deg"] == pytest.approx(math.degrees(0.02), abs=1e-9)
    assert r["path_dev_max_m"] == pytest.approx(0.01 + 0.02 * R_STUB, abs=1e-9) and r["path_R_m"] == R_STUB and r["n_path_steps"] == len(ser)


def test_straight_rotated_heading_and_zero():
    route = (("line", 0.4),)
    p0 = (1.0, 2.0, math.pi / 2)                                                       # drives along +y: lateral = world x
    plan = BR.route_poses(p0, route)
    on = np.array([[x, y, yaw] for _, x, y, yaw in plan])
    assert _dev(p0, route, on)["path_dev_max_m"] == pytest.approx(0.0, abs=1e-12)
    off = on + np.array([-0.007, 0.0, 0.0])
    assert _dev(p0, route, off)["path_lat_max_m"] == pytest.approx(0.007, abs=1e-9)


def test_turn_uses_full_xy_and_yaw():
    route = (("line", 0.3), ("turn", 90.0))
    plan = BR.route_poses((0.0, 0.0, 0.0), route)
    k = [i for i, p in enumerate(plan) if p[0] == 1][20]                               # a sample inside the turn
    _, x, y, yaw = plan[k]
    r = _dev((0.0, 0.0, 0.0), route, [[x + 0.005, y, yaw]])                            # 5 mm off in x during the in-place turn: full xy counts
    assert r["path_lat_max_m"] == pytest.approx(0.005, abs=1e-9) and r["path_yaw_max_deg"] == pytest.approx(0.0, abs=1e-9)
    r = _dev((0.0, 0.0, 0.0), route, [[x, y, yaw + 0.01]])                             # yaw 10 mrad off a sample (step is 2 deg = 35 mrad): the nearest sample is this one
    assert r["path_yaw_max_deg"] == pytest.approx(math.degrees(0.01), abs=1e-9) and r["path_dev_max_m"] == pytest.approx(0.01 * R_STUB, abs=1e-9)


def test_overshoot_counts_in_off_not_lat():
    route = (("line", 0.2),)
    r = _dev((0.0, 0.0, 0.0), route, [[0.2 + 0.03, 0.0, 0.0]])                         # 30 mm past the planned end, on the line
    assert r["path_lat_max_m"] == pytest.approx(0.0, abs=1e-12) and r["path_off_max_m"] == pytest.approx(0.03, abs=1e-9)


def test_robot_radius_tiny_model():
    xml = """<mujoco><worldbody><geom name="floor" type="plane" size="5 5 .1"/>
      <body name="base" pos="1 2 0"><freejoint/><geom type="box" pos="0.3 0 0.1" size="0.1 0.05 0.05"/>
        <body name="arm" pos="0 0.4 0.5"><geom type="box" size="0.05 0.05 0.05"/></body></body>
      <body name="other" pos="3 3 0"><geom type="box" size="1 1 1"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    from world_model.v2.robots.nero_arm import clearance as CL
    E.CL = CL
    R = E.robot_radius(m, d, (1.0, 2.0))
    assert R == pytest.approx(max(math.hypot(0.4, 0.05), math.hypot(0.05, 0.45)), abs=1e-9)   # base box far corner (0.4, .05), arm box far corner (.05, .45); the floor and `other` are not robot
    assert R == pytest.approx(math.hypot(0.05, 0.45), abs=1e-9) or R == pytest.approx(math.hypot(0.4, 0.05), abs=1e-9)


def _rec(arms, lv, dev=None, fam="G"):
    r = dict(job_id="j", family=fam, world=5, cell=[0, 0, 0], route=[["line", 0.1]], arms=arms, base_cmd=lv, open=True, status="ok", U_kinds=[],
             err=dict(dx_m=0.001, dy_m=0.001, dyaw_deg=0.1, along_m=0.001, lat_m=0.001), a_lin_route=0.1, alpha_route=0.1, tilt_max_deg=0.0, wheels_off_max=0, stops=[])
    if dev is not None:
        r.update(path_lat_max_m=dev / 2, path_yaw_max_deg=0.5, path_dev_max_m=dev, path_off_max_m=dev * 2, path_R_m=0.7 + dev, n_path_steps=10)
    return r


def test_aggregate_path_dev_and_old_records():
    recs = [_rec("tucked", 0.25, d) for d in (0.01, 0.02, 0.03, 0.04)] + [_rec("tucked", 0.5)]
    end, _ = E.aggregate(recs, card_dir="nero/results/X")
    pd = end["per"]["tucked/0.25"]["path_dev"]
    assert pd["dev_max_m"] == 0.04 and pd["n"] == 4 and pd["lat_max_m"] == 0.02 and pd["yaw_max_deg"] == 0.5 and pd["R_m"] == pytest.approx(0.74)
    assert pd["p50_dev_m"] == pytest.approx(0.025) and pd["p95_dev_m"] == pytest.approx(np.percentile([.01, .02, .03, .04], 95))
    assert pd["statistic"] == "max over n" and pd["tag"] == "MEASURED nero/results/X"
    assert "path_dev" not in end["per"]["tucked/0.5"]                                    # an old record set (no path_* fields): the card keeps its format
    assert set(end["per"]["tucked/0.5"]) >= {"n", "valid", "box", "signed", "covered", "max_along_lat_m", "by_family"}


def test_install_path_dev_merges_only_path_dev(tmp_path):
    recs = [_rec("tucked", 0.25, 0.03)]
    end, _ = E.aggregate(recs, card_dir="new")
    out = tmp_path / "new"
    out.mkdir()
    (out / "CARD_end_error.json").write_text(json.dumps(end))
    old, _ = E.aggregate([_rec("tucked", 0.25), _rec("tucked", 0.5)])
    old["marker"] = 7
    card = tmp_path / "CARD.json"
    card.write_text(json.dumps(old))
    assert E.install_path_dev(out, card) == ["tucked/0.25"]
    got = json.loads(card.read_text())
    assert got["per"]["tucked/0.25"]["path_dev"]["dev_max_m"] == 0.03 and got["marker"] == 7 and "path_dev" not in got["per"]["tucked/0.5"]
    assert {k: v for k, v in got["per"]["tucked/0.25"].items() if k != "path_dev"} == old["per"]["tucked/0.25"]
    bad = json.loads(card.read_text())
    bad["per"]["tucked/0.25"]["box"]["dx_m"] = [-0.5, 0.5]
    card.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        E.install_path_dev(out, card)


def test_robot_radius_includes_load_geoms_only_when_asked():
    xml = """<mujoco><worldbody><geom name="floor" type="plane" size="5 5 .1"/>
      <body name="base" pos="1 2 0"><freejoint/><geom type="box" pos="0.3 0 0.1" size="0.1 0.05 0.05"/></body>
      <body name="obj" pos="1.9 2 0.3"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body>
      <body name="static" pos="3 3 0"><geom type="box" size="1 1 1"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    from world_model.v2.robots.nero_arm import clearance as CL
    E.CL = CL
    r0 = E.robot_radius(m, d, (1.0, 2.0))
    r1 = E.robot_radius(m, d, (1.0, 2.0), with_load=True)
    assert r0 == pytest.approx(math.hypot(0.4, 0.05), abs=1e-9)
    assert r1 == pytest.approx(math.hypot(1.0, 0.1), abs=1e-9) and r1 > r0               # the held crate's far corner (x 2.0, y +-0.1); the static body is neither


def test_covers_copies_equal():
    from world_model.v2.backends import grasp_rows as GR
    cov = dict(n_segments_max=2, line_m_max=0.5, turn_deg_max=90.0)
    for route in ([("line", 0.4)], [("line", 0.6)], [("turn", -91.0)], [("line", 0.1)] * 3, [("shift", 0.6)], [("turn", 90.0), ("line", -0.5)]):
        assert BR.covers(cov, route) == GR.covers(cov, route) == E.covers(cov, route)
    assert BR.covers({}, [("line", 0.1)]) == GR.covers({}, [("line", 0.1)]) == "covered malformed"


def test_loaded_jobs_and_keys():
    J = E.jobs(("T", "R", "G"), ("loaded",), E.CMDS)
    LW = E.loaded_worlds()
    assert len(J) == len(LW) * 5 + 200 + 200 and len({j["job_id"] for j in J}) == len(J)          # T all, R / G = seeded subsamples of 200 (default for loaded)
    allG = E.jobs(("G",), ("loaded",), E.CMDS, g_sample=0)
    assert len(allG) == 566 * 5 and E.jobs(("G",), ("loaded",), E.CMDS) == [g for g in allG if g["job_id"] in {j["job_id"] for j in J}] and len(E.jobs(("G",), ("loaded",), E.CMDS, g_sample=50)) == 50 and len(E.jobs(("R",), ("loaded",), E.CMDS, r_sample=0)) == 500
    assert E.jobs(("G",), ("loaded",), E.CMDS) == E.jobs(("G",), ("loaded",), E.CMDS)              # deterministic
    assert all(j["arms"] == "loaded" and j["open"] and set(j["cmds"]) == set(E.CMDS) for j in J) and {j["variant"] for j in J} == set(E.LOADED_VARIANTS)
    assert all(j["stops"] == (j["family"] == "T") for j in J)
    assert E.key_of("loaded", 0.5) == "loaded:box_bookcase/0.5" and E.key_of("tucked", 0.25) == "tucked/0.25"
    assert not any(j["arms"] == "loaded" for j in E.jobs()) and len(E.jobs()) == 1378                  # the default (E1) job list is unchanged


def test_path_dev_finished_and_not_admitted_counts():
    fin, unf = _rec("loaded", 0.25, 0.02), _rec("loaded", 0.25, 0.20)
    unf["U_kinds"] = ["route_unfinished"]
    for r, v in ((fin, "m4.5"), (unf, "m0.5")):
        r["variant"] = v
    na = dict(job_id="x", family="R", arms="loaded", base_cmd=0.25, status="not_admitted", variant="m4.5++", row="base_tip", margin=-0.01, why="w")
    end, _ = E.aggregate([fin, unf, na], card_dir="d")
    e = end["per"]["loaded:box_bookcase/0.25"]
    pd = e["path_dev"]
    assert pd["dev_max_m"] == 0.20 and pd["dev_max_finished_m"] == 0.02 and pd["n"] == 2 and pd["n_finished"] == 1          # the margin the code reads (dev_max_m) covers the unfinished run
    assert e["n"] == 2 and e["n_not_admitted"] == {"m4.5++": 1} and e["n_admitted"] == {"m0.5": 1, "m4.5": 1} and e["n_not_admitted_by_row"] == {"base_tip": 1}


def test_loaded_contents_variants():
    import types
    w = types.SimpleNamespace(box_outer=(0.20, 0.30, 0.15), wall_t=0.005)
    assert E.LOADED_VARIANTS == ("m0.5", "m2.5", "m4.5", "m4.5++", "m4.5--")
    hx, hy = 0.1 - 0.005 - 0.04, 0.15 - 0.005 - 0.06
    assert E.loaded_contents(w, "m0.5") == (0.5, (0.0, 0.0)) and E.loaded_contents(w, "m2.5") == (2.5, (0.0, 0.0)) and E.loaded_contents(w, "m4.5") == (4.5, (0.0, 0.0))
    assert E.loaded_contents(w, "m4.5++") == (4.5, (hx, hy)) and E.loaded_contents(w, "m4.5--") == (4.5, (-hx, -hy))


def test_admission_filter_is_claw_only_and_tip_is_recorded():
    """claw payload row refuses a heavy variant (not_admitted data); a world whose tip row refuses a LIGHT variant is still admitted by the filter and its tip verdict is recorded."""
    import dataclasses
    E._lazy()
    LW = E.loaded_worlds()
    w0 = E.SMW.behind_world(E.TASK, LW[2][0])[1]
    mk = lambda kg, xy: dataclasses.replace(w0, contents_kg=kg, contents_xy=xy, base_dpose=tuple(float(v) for v in LW[2][1]))
    hx, hy = E.loaded_contents(w0, "m4.5++")[1]
    assert E.admission(mk(0.5, (0.0, 0.0))) is None and E.admission(mk(4.5, (0.0, 0.0))) is None                    # 23 N per claw < the cap
    bad = E.admission(mk(4.5, (hx, hy)))
    assert bad["row"] == "claw_payload" and bad["margin"] < 0 and "MODEL lever split" in bad["why"]                   # COM corner: one claw over the cap
    assert E.admission(mk(5.0, (0.0, 0.0)))["row"] == "claw_payload"
    t = E.tip_info(mk(0.5, (0.0, 0.0)), 1.0)                                                                       # recorded verdict, whatever it is
    assert set(t) >= {"ok", "margin", "rows", "refusing"} and (t["ok"] == (not t["refusing"]))
    if not t["ok"]:                                                                                                 # the point of the owner rule: a tip refusal does not make it not_admitted
        assert E.admission(mk(0.5, (0.0, 0.0))) is None


def test_aggregate_loaded_keys_and_install_keys(tmp_path):
    recs = [_rec("loaded", 0.25, 0.03), _rec("tucked", 0.25, 0.01)]
    end, unl = E.aggregate(recs, card_dir="d")
    e = end["per"]["loaded:box_bookcase/0.25"]
    assert e["valid"] and e["path_dev"]["dev_max_m"] == 0.03 and "covered" in e and "box" in e
    assert "loaded" not in unl["arms"] and "box" in end and end["n"] == 1               # the unloaded card and the pre-grasp top-level box are not touched by loaded runs
    out = tmp_path / "o"
    out.mkdir()
    (out / "CARD_end_error.json").write_text(json.dumps(end))
    old, _ = E.aggregate([_rec("tucked", 0.25)])
    card = tmp_path / "C.json"
    card.write_text(json.dumps(old))
    assert E.install_keys(out, card) == ["loaded:box_bookcase/0.25"]
    got = json.loads(card.read_text())
    assert got["per"]["tucked/0.25"] == old["per"]["tucked/0.25"] and "path_dev" in got["per"]["loaded:box_bookcase/0.25"]      # existing key untouched, new key added
    assert E.install_keys(out, card) == []                                                # idempotent: nothing absent


def test_rel_dir_and_tags_are_repo_relative(tmp_path):
    assert E.rel_dir("/x/y/worktrees/g9/world_model/v2/nero/results/d") == "world_model/v2/nero/results/d" and E.rel_dir("plain/dir") == "plain/dir"
    out = tmp_path / "world_model/v2/nero/results/new"
    out.mkdir(parents=True)
    E.write_cards.__globals__["load_records"]                                              # exists
    end, _ = E.aggregate([_rec("tucked", 0.25, 0.03)], card_dir=E.rel_dir(out))
    assert end["per"]["tucked/0.25"]["path_dev"]["tag"] == "MEASURED world_model/v2/nero/results/new"
    end["per"]["tucked/0.25"]["path_dev"]["tag"] = "MEASURED /abs/worktree/world_model/v2/nero/results/new"      # an old absolute tag is rewritten on install
    (out / "CARD_end_error.json").write_text(json.dumps(end))
    old, _ = E.aggregate([_rec("tucked", 0.25)])
    card = tmp_path / "C.json"
    card.write_text(json.dumps(old))
    E.install_path_dev(out, card)
    assert json.loads(card.read_text())["per"]["tucked/0.25"]["path_dev"]["tag"] == "MEASURED world_model/v2/nero/results/new"


def test_base_tilt_deg_ignores_yaw_with_horizontal_body_z():
    """regression (11-21): the base body frame's z axis is horizontal, so R0^T R read a yaw as a tilt (tilt_max_deg = the turn angle, 71.6 / 90.6 deg in the loaded run)."""
    E._lazy()
    R0 = np.array([[0.0, 0.2588, 0.9659], [0.0, 0.9659, -0.2588], [-1.0, 0.0, 0.0]])      # the measured base R0 shape: third row = -x
    R0, _ = np.linalg.qr(R0)
    c, s = np.cos(np.radians(75.0)), np.sin(np.radians(75.0))
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    assert E.base_tilt_deg(R0, Rz @ R0) < 1e-6                                        # pure yaw: no tilt
    assert abs(E.CR._tilt_deg(R0.T @ (Rz @ R0)) - 75.0) < 1.0                          # the old formula (documents the bug)
    c, s = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    assert abs(E.base_tilt_deg(R0, Rx @ Rz @ R0) - 3.0) < 1e-6                         # a real 3 deg roll about a world axis is read as 3 deg


def test_hover_is_not_a_failure_but_other_kinds_are():
    """USER 11-22: wheel_liftoff (a back-wheel hover, base level) keeps the key valid and is counted (n_hover); claw_payload / a contact still invalidates."""
    assert E.OK_KINDS == frozenset({"route_unfinished", "wheel_liftoff"})
    hov = _rec("loaded", 0.25, 0.02)
    hov["U_kinds"] = ["route_unfinished", "wheel_liftoff"]
    ok = _rec("loaded", 0.25, 0.03)
    end, _ = E.aggregate([hov, ok], card_dir="d")
    e = end["per"]["loaded:box_bookcase/0.25"]
    assert e["valid"] and e["n_hover"] == 1 and e["U_kinds"] == ["route_unfinished", "wheel_liftoff"] and "tip_recorded" in e
    bad = _rec("loaded", 0.25, 0.03)
    bad["U_kinds"] = ["wheel_liftoff", "claw_payload"]
    e2 = E.aggregate([hov, bad], card_dir="d")[0]["per"]["loaded:box_bookcase/0.25"]
    assert not e2["valid"] and e2["n_hover"] == 2 and "claw_payload" in e2["U_kinds"]
    col = _rec("tucked", 0.25)
    col["U_kinds"] = ["wheel_liftoff", "collision"]
    assert not E.aggregate([col], card_dir="d")[0]["per"]["tucked/0.25"]["valid"]


def test_admission_adds_claw_dynamic_at_the_command():
    """USER 11-22: admission(world, cmd=x) = static claw row AND claw_dynamic at x; cmd=None = the static row only (unchanged); a statically refused variant keeps row claw_payload."""
    import dataclasses
    E._lazy()
    LW = E.loaded_worlds()
    w0 = E.SMW.behind_world(E.TASK, LW[2][0])[1]
    mk = lambda kg, xy: dataclasses.replace(w0, contents_kg=kg, contents_xy=xy, base_dpose=tuple(float(v) for v in LW[2][1]))
    hx, hy = E.loaded_contents(w0, "m4.5++")[1]
    assert E.admission(mk(4.5, (hx, hy)), cmd=0.25)["row"] == "claw_payload"
    assert E.admission(mk(0.5, (0.0, 0.0)), cmd=0.25) is None and E.admission(mk(2.5, (0.0, 0.0)), cmd=0.25) is None
    d = E.admission(mk(4.5, (0.0, 0.0)), cmd=0.25)
    assert E.admission(mk(4.5, (0.0, 0.0))) is None                                    # static row alone passes (23.3 N)
    assert d is not None and d["row"] == "claw_dynamic" and d["margin"] < 0 and "MEASURED base card" in d["why"]
