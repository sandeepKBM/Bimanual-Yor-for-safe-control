"""Fast test of the aggregate step of runs/base_stop_card.py: synthetic stop records -> CARD.json -> read back by rule1_contents.base_stop_card.  No physics."""
import json

import pytest

from world_model.v2.backends import rule1_contents as RC
from world_model.v2.runs import base_stop_card as SC


def _stop(cmd, world=0, task="box_behind", extra_lin=0.01, extra_ang=0.02, settle=0.3, drift=True, **kw):
    s = dict(task=task, world=world, cmd=cmd, v_cmd=[0.1, 0.0, 0.0], v_ref=0.1, T_s=1.0, at_rest=True, in_R=True, U=[], acc_peak=0.5, alpha_peak=0.4,
             extra_lin=extra_lin, extra_ang=extra_ang, extra_lin_old=extra_lin + 0.001, extra_ang_old=extra_ang + 0.001, settle_s=settle)
    if drift:
        s.update(lat_drift_m=0.003, yaw_drift_rad=0.004)
    s.update(kw)
    return s


def _write(tmp_path, recs):
    for r in recs:
        (tmp_path / SC._fname(r["task"], r["cmd"], r["world"])).write_text(json.dumps(r))
    SC.aggregate(tmp_path)
    return tmp_path / "CARD.json"


def _rec(cmd, stops, world=0, task="box_behind"):
    return dict(task=task, world=world, cmd=cmd, M_true=1.0, outcome="carried", base_cmd=cmd, n_stops=len(stops), stops=stops)


def test_aggregate_reads_back(tmp_path):
    recs = [_rec(0.25, [_stop(0.25, extra_lin=0.01, settle=0.3), _stop(0.25, extra_lin=-0.5, extra_ang=0.05, settle=0.6)]),
            _rec(0.5, [_stop(0.5, extra_lin=0.02)], world=1)]
    p = _write(tmp_path, recs)
    card = json.loads(p.read_text())
    assert card["commands"] == [0.25, 0.5] and set(card["per_cmd"]) == {"0.25", "0.5"} and card["per_cmd"]["0.25"]["n"] == 2
    c = RC.base_stop_card(p, 0.25)
    assert c["extra_overshoot"] == dict(line=0.01, turn=0.05) and c["settle_s"] == 0.6 and c["n"] == 2
    assert c["extra_lateral_m"] == 0.003 and c["extra_yaw_rad"] == 0.004 and c["card_cmd"] == 0.25
    assert RC.base_stop_card(p, 0.5)["extra_overshoot"]["line"] == 0.02
    assert RC.base_stop_card(p, 1.0) is None and RC.base_stop_card(p, None) is None


def test_negative_extra_clamped(tmp_path):
    p = _write(tmp_path, [_rec(0.25, [_stop(0.25, extra_lin=-0.2, extra_ang=-0.1, settle=-0.1)])])
    assert RC.base_stop_card(p, 0.25)["extra_overshoot"] == dict(line=0.0, turn=0.0)


def test_missing_drift_is_none(tmp_path):
    p = _write(tmp_path, [_rec(0.25, [_stop(0.25), _stop(0.25, drift=False)])])
    c = RC.base_stop_card(p, 0.25)
    assert c is not None and c["extra_lateral_m"] is None and c["extra_yaw_rad"] is None


def test_not_at_rest_or_U_gives_none(tmp_path):
    p = _write(tmp_path, [_rec(0.25, [_stop(0.25, at_rest=False)])])
    assert RC.base_stop_card(p, 0.25) is None
    p2 = tmp_path / "b"
    p2.mkdir()
    p = _write(p2, [_rec(0.25, [_stop(0.25, U=["claw_payload"])])])
    assert RC.base_stop_card(p, 0.25) is None


def test_no_stops_raises(tmp_path):
    (tmp_path / SC._fname("box_behind", 0.25, 0)).write_text(json.dumps(_rec(0.25, [])))
    with pytest.raises(SystemExit):
        SC.aggregate(tmp_path)


def test_row_model_matches_rows():
    from world_model.v2.checks import base_stop as BS
    from world_model.v2.core import base_box as BX
    box = BX.box_of(0.25)
    segs = BS.segment_table((("line", 0.5), ("turn", 90.0)), box, 0.5)
    t = segs[0]["t0"] + 0.3                                                   # t0 = the pre-steer rest before the line (BS.PRE_STEER_KINDS)
    kind, v, am, d = SC.row_model(segs, t)
    sg, _s, v0 = BS.stop_state(segs, t)
    assert kind == "line" and v == v0 > 0 and am == sg["amax"] and d == pytest.approx(v0 ** 2 / (2 * sg["amax"]))
    assert SC.row_model(segs, None)[3] == 0.0
    assert SC.row_model(segs, segs[0]["t1"] + 0.25)[:2] == (None, 0.0)       # rest gap
    assert SC.row_model(segs, 0.5 * segs[0]["t0"])[:2] == (None, 0.0)         # the pre-steer rest before the line


def test_per_cmd_is_max_over_tasks_and_by_task_kept(tmp_path):
    recs = [_rec(0.25, [_stop(0.25, extra_lin=0.01)], task="box_behind"),
            _rec(0.25, [_stop(0.25, task="tray6_behind", extra_lin=0.03)], task="tray6_behind")]
    p = _write(tmp_path, recs)
    card = json.loads(p.read_text())
    assert RC.base_stop_card(p, 0.25)["extra_overshoot"]["line"] == 0.03
    bt = card["by_task"]["0.25"]
    assert bt["box_behind"]["extra_overshoot_m"] == 0.01 and bt["tray6_behind"]["extra_overshoot_m"] == 0.03
    assert {(w["task"], w["world"]) for w in card["worlds"]} == {("box_behind", 0), ("tray6_behind", 0)}
