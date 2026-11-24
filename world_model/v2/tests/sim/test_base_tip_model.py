"""adapters/base_tip_model vs the compiled swerve scene (SIMULATION ONLY, CPU)."""
import numpy as np
import pytest

from world_model.v2.backends import base_tip_model as BT
from world_model.v2.backends import rule1_contents as RC
from world_model.v2.backends import contents_specs as CS
from world_model.v2.core import tasks as TK
from world_model.v2.checks import base_tip as T


def _assert_cup_refusal(exc):
    """11-21 (user ruling, claw-vs-mug 5 mm kept): the nominal tray's default hold refuses; evidence = category 'cup', a cup geom in the pair, best clearance < 5 mm."""
    ev = exc.evidence
    assert ev["category"] == "cup" and any("cup" in g for g in ev["pair"]) and ev["clear_best_m"] < 0.005


def test_polygon_from_pivots_and_offsets():
    """11-13 (c37b7a6): the wheel offset is measured from the tyre-mesh centre (about 1.1 mm), not the hub origin (21.3 mm); the wheel-floor contacts
    sit at |y| about 0.1556 m in the sim."""
    P = BT.polygons()
    assert P["line"].x_hi == pytest.approx(0.105, abs=2e-3) and P["line"].y_hi == pytest.approx(0.1556 - 0.0011, abs=2e-3)
    assert P["turn"].x_hi < P["line"].x_hi and P["turn"].y_hi > P["line"].y_hi


def test_mass_model_matches_sim_truth():
    from world_model.v2.backends.scenes import contents as SC
    from world_model.v2.backends.carry.nyu_hold import GraspUnreachable
    with pytest.raises(GraspUnreachable) as e:                                             # 11-21: the nominal tray's default hold refuses (claw-vs-mug 5 mm)
        BT.mass_model("tray6_behind")
    _assert_cup_refusal(e.value)
    for task in ("box_behind",):
        mm = BT.mass_model(task)
        w = CS.build_world(task)
        ep = BT._episode(w)
        t = SC.object_truth(ep.m, ep.d)
        spec = CS.spec_from_cell(task, *TK.prior_box(task))
        assert mm.m[-1] == pytest.approx(t["empty_mass"], rel=0.05)                        # spec empty mass = the sim shell
        assert np.allclose(mm.obj_R.T @ (mm.p[-1] - mm.obj_p), spec.empty_com) and mm.labels["robot_mass"] > 30


def test_measured_row_refuses_heavy_tray_hold_on_the_nominal_tray():
    """11-21: was 'G0b 11-09: heaviest tray6 world lifted the back axle at L2 (and tipped at L3), level at L1' (best == L1).  The default hold of the nominal tray refuses
    (claw-vs-mug 5 mm), so pick_level cannot build the tray model; pinned as the refusal."""
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.backends.carry.nyu_hold import GraspUnreachable
    w = SM.task_world("tray6", SM.heaviest_seed(task="tray6")[1])
    with pytest.raises(GraspUnreachable) as e:
        BT.pick_level("tray6_behind", type("S", (), {"contents": BT.true_contents("tray6_behind", w)})(), world=w)
    _assert_cup_refusal(e.value)


def test_measured_row_levels_for_the_heaviest_box():
    from world_model.v2.envs.table_behind import worlds as SM
    w = SM.task_world("box", SM.heaviest_seed(task="box")[1])
    best, rows = BT.pick_level("box_behind", type("S", (), {"contents": BT.true_contents("box_behind", w)})(), world=w)
    assert set(rows) == {"L1", "L2", "L3"} and (best is None or rows[best].ok)
    assert rows["L1"].assumptions["accel"]["line"]["source"] == "measured"
    assert rows["L1"].guarantee == "sampled" and rows["L1"].n == BT.card()["levels"]["L1"]["n"]        # max over n runs, not a bound (rules 6-7)
    assert "base_tip" in TK.task("box_behind").rows and "base_tip" not in TK.task("box").rows


def _unloaded_card(tmp_path, **over):
    import json
    e = dict(n=12, n_stops=5, a_lin=0.31, alpha=0.52, extra_overshoot_m=0.004, extra_overshoot_rad=0.002, settle_s=0.4, T_s_max=1.1, n_not_at_rest=0, extra_lateral_m=0.001, extra_yaw_rad=0.002, U_kinds=[])
    e.update(over)
    c = dict(tag="MEASURED", filter="test filter", src="test", arms=dict(tucked=dict(levels=["L1"], per_level=dict(L1=e))))
    p = tmp_path / "UNLOADED.json"
    p.write_text(json.dumps(c))
    return str(p)


def test_accels_unloaded_reads_the_unloaded_card(tmp_path):
    """E1 (11-20): the unloaded tip row reads the UNLOADED card per arms / level; no entry = None (the row is MISSING), never the loaded G0b card."""
    p = _unloaded_card(tmp_path)
    acc = BT.accels_unloaded("L1", "tucked", p)
    assert acc["line"].a_lin == 0.31 and acc["turn"].alpha == 0.52 and acc["line"].source == "measured" and acc["line"].n == 12 and "5 stops" in acc["line"].src
    assert acc["turn"].w == 0.5                                                   # w = the level's command (smoke.LEVELS)
    assert BT.accels_unloaded("L2", "tucked", p) is None and BT.accels_unloaded("L1", "pregrasp", p) is None     # absent level / arms
    assert BT.accels_unloaded("L1", "tucked", str(tmp_path / "nope.json")) is None
    assert BT.accels_unloaded("L1", "tucked", _unloaded_card(tmp_path, a_lin=0.0)) is None and BT.accels_unloaded("L1", "tucked", _unloaded_card(tmp_path, alpha=float("nan"))) is None
    assert BT.unloaded_card(str(tmp_path / "nope.json")) is None


def test_unloaded_stop_card_through_the_loaded_validator(tmp_path):
    s = RC.unloaded_stop_card("L1", "tucked", _unloaded_card(tmp_path))
    assert s["extra_overshoot"] == dict(line=0.004, turn=0.002) and s["settle_s"] == 0.4 and s["extra_lateral_m"] == 0.001 and s["card_level"] == "L1"
    assert RC.unloaded_stop_card("L1", "tucked", _unloaded_card(tmp_path, n_not_at_rest=1)) is None            # a stop that did not come to rest
    assert RC.unloaded_stop_card("L1", "tucked", _unloaded_card(tmp_path, U_kinds=["wheel_liftoff"])) is None
    assert RC.unloaded_stop_card("L2", "tucked", _unloaded_card(tmp_path)) is None
