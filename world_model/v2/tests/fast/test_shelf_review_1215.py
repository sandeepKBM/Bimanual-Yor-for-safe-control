"""2026-12-15 shelf review items 26-30, fast (tmp files, stubs, no sim): the lift-reachability row (backends/lift_reach), the end-error card's refusal count / inputs / job ids, the calibration-file and
card-file error handling (probe._calib_tasks, base_route._loaded_entry), the weigh residuals of the card, the pi cover refusal.  The sim equivalence of the lift row is tests/sim/test_lift_reach.py."""
import json
import os
import types

import numpy as np
import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends import lift_reach as LR
from world_model.v2.backends.carry import probe as P
from world_model.v2.core import results as RS
from world_model.v2.runs import end_error_card as E


# ------------------------------------------------------------------------------------------------------ 26 lift reachability row
def _stub(monkeypatch, results, zc=0.1):
    """check() with canned per-arm ik_path results {side: dict(err_max, margin_min, joint)}."""
    from world_model.v2.backends import base_sweep as BSW
    monkeypatch.setattr(BSW, "_episode", lambda w: types.SimpleNamespace(m=None, d=types.SimpleNamespace(qpos=None), base="fixed"))
    monkeypatch.setattr(LR, "ik_path", lambda m, s, q0, delta, qpos=None, n=60: dict(results[s], q_end=None))
    return {s: np.zeros(7) for s in LR.SIDES}


def test_lift_row_names_arm_joint_and_margin(monkeypatch):
    q = _stub(monkeypatch, dict(left=dict(err_max=1e-9, margin_min=0.2, joint=3), right=dict(err_max=0.012, margin_min=0.0, joint=5)))
    r = LR.check("box_shelf", object(), q, 0.1)
    assert not r.ok and r.side == "right" and r.joint == 5 and r.margin_min == 0.0 and r.guarantee == "sampled"
    assert r.why.startswith("lift_unreachable") and "right arm" in r.why and "joint 5" in r.why and "0.0000 rad" in r.why


def test_lift_row_admits_a_reachable_lift(monkeypatch):
    q = _stub(monkeypatch, dict(left=dict(err_max=1e-9, margin_min=0.2, joint=3), right=dict(err_max=2e-9, margin_min=0.15, joint=6)))
    r = LR.check("box_shelf", object(), q, 0.1)
    assert r.ok and r.side == "right" and r.joint == 6 and r.margin_min == pytest.approx(0.15) and "reachable" in r.why


def test_lift_row_tolerance_is_the_carrys(monkeypatch):
    from world_model.v2.backends.carry import carry as CR
    q = _stub(monkeypatch, dict(left=dict(err_max=CR.PATH_IK_TOL * 0.99, margin_min=0.01, joint=1), right=dict(err_max=0.0, margin_min=0.3, joint=2)))
    assert LR.check("box_shelf", object(), q, 0.1).ok
    q = _stub(monkeypatch, dict(left=dict(err_max=CR.PATH_IK_TOL * 1.01, margin_min=0.01, joint=1), right=dict(err_max=0.0, margin_min=0.3, joint=2)))
    assert not LR.check("box_shelf", object(), q, 0.1).ok


def test_hpp_carry_refuses_before_the_base_rows():
    """the row sits ahead of the base command rows in runs/carry/hpp_carry.run_world and refuses with the code lift_unreachable (text check: the sim path is tests/sim)."""
    src = open(os.path.join(os.path.dirname(E.__file__), "carry", "hpp_carry.py")).read()
    i, j, k = src.index("lr = lift_reach_row(parts)"), src.index('refusal("lift_unreachable"'), src.index('best, bad = base_rows(lo, hi, "prior")')
    assert i < j < k


# ------------------------------------------------------------------------------------------------------ 27 end_error_card
def _rec(fam, st, world=5, arms="loaded", cmd=0.1):
    return dict(job_id=f"{fam}-x", family=fam, world=world, cell=[0, 0, 0], route=[["line", 0.1]], arms=arms, base_cmd=cmd, open=True, status=st, variant="m2.5",
                err=dict(dx_m=0.001, dy_m=0.0, dyaw_deg=0.1, along_m=0.001, lat_m=0.0), U_kinds=[], a_lin_route=0.1, alpha_route=0.1, tilt_max_deg=0.1, wheels_off_max=0, stops=[],
                path_dev=None)


def test_aggregate_counts_lift_unreachable_and_print_table_agrees(capsys):
    recs = [_rec("G", "ok", world=2), _rec("G", "lift_unreachable", world=9), _rec("R", "lift_unreachable", world=9), _rec("R", "sweep_refused", world=2), _rec("G", "range_refused", world=2)]
    for r in recs:
        if r["status"] != "ok":
            r.pop("err")
    E.set_task("box_shelf")
    try:
        end, _ = E.aggregate(recs)
    finally:
        E.set_task("box_stand")
    e = end["per"]["loaded:box_shelf/0.1"]
    assert e["n_lift_unreachable"] == {"G": 1, "R": 1} and e["counts"]["n_refused"] == 4 and not e["valid"]
    assert e["inputs"]["task"] == "box_shelf" and e["inputs"]["worlds"] == list(E.WORLDS_BY_TASK["box_shelf"]) and e["inputs"]["worlds_in_records"] == [2, 9]
    end["position_check"] = dict(n_pairs=0, max_abs_diff=0.0)
    E.print_table(end, dict(arms={}))
    row = [l for l in capsys.readouterr().out.splitlines() if l.startswith("loaded:box_shelf/0.1")][0].split()
    assert int(row[3]) == 4                                                           # n_ref column = every kind aggregate counted


def test_job_ids_carry_the_world():
    E.set_task("box_shelf")
    try:
        J = E.jobs(families=("G", "R"), arms=("tucked", "loaded"), cmds=(0.1,))
    finally:
        E.set_task("box_stand")
    assert J and all(f"-w{j['world']:02d}-" in j["job_id"] for j in J if j["family"] in ("G", "R")), [j["job_id"] for j in J][:3]
    assert len({j["job_id"] for j in J}) == len(J)
    ids = {j["job_id"] for j in J}
    # a changed world list changes the ids, so old run files are not reused
    old = E.WORLDS_BY_TASK["box_shelf"]
    E.WORLDS_BY_TASK["box_shelf"] = (1,) * len(old)
    E.set_task("box_shelf")
    try:
        ids2 = {j["job_id"] for j in E.jobs(families=("G", "R"), arms=("tucked", "loaded"), cmds=(0.1,))}
    finally:
        E.WORLDS_BY_TASK["box_shelf"] = old
        E.set_task("box_stand")
    assert not (ids & ids2)


# ------------------------------------------------------------------------------------------------------ 28 calibration / card files
def test_calib_tasks_corrupt_raises_missing_serves_none(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(P.CalibFileError, match="bad.json"):
        P._calib_tasks(bad)
    notobj = tmp_path / "list.json"
    notobj.write_text(json.dumps(dict(per_task=[1, 2])))
    with pytest.raises(P.CalibFileError, match="list.json"):
        P._calib_tasks(notobj)
    assert P._calib_tasks(tmp_path / "absent.json") == frozenset()                     # documented: a file that does not exist serves no task


def test_calib_tasks_cache_follows_the_file(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps(dict(per_task=dict(box_a=dict(n=1)))))
    assert P._calib_tasks(f) == {"box_a"}
    f.write_text(json.dumps(dict(per_task=dict(box_a=dict(n=1), box_b=dict(n=2)))))     # rewritten (size changes): read again
    assert P._calib_tasks(f) == {"box_a", "box_b"}
    f.write_text("{broken")
    with pytest.raises(P.CalibFileError):
        P._calib_tasks(f)


def test_claw_calib_file_refuses_on_a_corrupt_extra_file(tmp_path, monkeypatch):
    monkeypatch.delenv("PL_CLAW_CALIB", raising=False)
    bad = tmp_path / "CALIB.json"
    bad.write_text("")
    monkeypatch.setattr(RS, "PROBE_CALIB_CLAW_GUARD_EXTRA", (str(bad),))
    with pytest.raises(P.CalibFileError):
        P.claw_calib_file("box_shelf")


COV = dict(n_segments_max=4, line_m_max=1.0, turn_deg_max=180.0)
ROUTE = (("line", 0.5), ("turn", 180.0))


def _pd(dev):
    return dict(lat_max_m=0.01, yaw_max_deg=1.0, R_m=0.7, dev_max_m=dev, n=10, statistic="max over n", tag="MEASURED test fixture")


def _card(path, per):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(per=per)))
    return str(path)


def test_corrupt_card_moves_on_to_the_next_card(tmp_path, monkeypatch):
    bad = tmp_path / "bad" / "C.json"
    bad.parent.mkdir()
    bad.write_text("{truncated")
    good = _card(tmp_path / "good" / "C.json", {"loaded:box_shelf/0.1": dict(valid=True, covered=COV, path_dev=_pd(0.07))})
    monkeypatch.setattr(BR, "END_CARD", None)
    monkeypatch.setattr(BR, "END_CARDS_EXTRA", (str(bad), good))
    m, tag, src = BR.carry_tracking_margin(0.1, "box_shelf", ROUTE)
    assert m == 0.07 and src == good


def test_corrupt_card_alone_is_named_in_the_refusal(tmp_path, monkeypatch):
    bad = tmp_path / "bad" / "C.json"
    bad.parent.mkdir()
    bad.write_text("{truncated")
    other = _card(tmp_path / "o" / "C.json", {"loaded:box_stand/0.1": dict(valid=True, covered=COV, path_dev=_pd(0.02))})
    monkeypatch.setattr(BR, "END_CARD", None)
    monkeypatch.setattr(BR, "END_CARDS_EXTRA", (str(bad), other))
    m, why, _ = BR.carry_tracking_margin(0.1, "box_shelf", ROUTE)
    assert m is None and why.startswith("missing_card") and str(bad) in why and "loaded:box_shelf/0.1" in why
    monkeypatch.setattr(BR, "END_CARDS_EXTRA", (str(bad),))
    m, why, _ = BR.carry_end_error(0.1, "box_shelf", ROUTE)
    assert m is None and str(bad) in why


def test_invalid_key_in_a_readable_card_still_ends_the_lookup(tmp_path, monkeypatch):
    first = _card(tmp_path / "a" / "C.json", {"loaded:box_shelf/0.1": dict(valid=False, U_kinds=["contact"], covered=COV, path_dev=_pd(0.07))})
    second = _card(tmp_path / "b" / "C.json", {"loaded:box_shelf/0.1": dict(valid=True, covered=COV, path_dev=_pd(0.01))})
    monkeypatch.setattr(BR, "END_CARD", None)
    monkeypatch.setattr(BR, "END_CARDS_EXTRA", (first, second))
    m, why, _ = BR.carry_tracking_margin(0.1, "box_shelf", ROUTE)
    assert m is None and "invalid" in why                                              # unchanged: a card that has the key and says invalid is the answer


# ------------------------------------------------------------------------------------------------------ 29 weigh residuals of the card
def test_weigh_card_residuals_come_from_the_tasks_calibration_file(monkeypatch):
    from world_model.v2.proposer.skills import catalog as CAT
    monkeypatch.delenv("PL_CLAW_CALIB", raising=False)
    monkeypatch.setattr(P, "PROBE_METHOD", "claw_guard")
    f = P.claw_calib_file("box_shelf")
    if not os.path.exists(f) or not os.path.exists(P.NEW_CALIB["claw_guard"]):
        pytest.skip("calibration files not readable here")
    for task in ("box_shelf", "box_stand"):
        eps = json.loads(open(P.claw_calib_file(task)).read())["eps"]
        lim = {x["name"]: x for c in CAT.skill_cards(task, ("probe",)) if c["id"] == "weigh" for x in c["limits"]}
        assert lim["weigh_residual_lower_bound"]["value"] == [0.0, pytest.approx(eps["EPS_LO"])] and lim["weigh_residual_free_interval"]["value"] == [0.0, pytest.approx(eps["EPS_FREE"])]
        assert str(P.claw_calib_file(task)) in lim["weigh_residual_lower_bound"]["src"]
    shelf = {x["name"]: x for c in CAT.skill_cards("box_shelf", ("probe",)) if c["id"] == "weigh" for x in c["limits"]}
    assert shelf["weigh_residual_lower_bound"]["value"][1] != 0.0766 and shelf["weigh_residual_free_interval"]["value"][1] != 0.0316        # not the 11-09 poslift constants


# ------------------------------------------------------------------------------------------------------ 30 pi cover
def test_pi_cover_with_no_same_height_partner_is_named():
    from world_model.v2.backends import geom_world as GW
    rows = [("head",), ("board", (0.1, 0.1, 0.01), (0.0, 0.0, 0.5)), ("post", (0.01, 0.01, 0.2), (0.3, 0.1, float("nan")))]
    with pytest.raises(GW.GeometryMissing, match="post"):
        GW._pi_cover(rows)


# ------------------------------------------------------------------------------------------------------ 26b the HPP P1 path row (JOINT_MARGIN_MIN)
def _q(n=5, lo_margin=None):
    """(n, 7) joint samples at the middle of the limits; lo_margin = (sample, joint 0-based, margin): that joint sits `margin` above its lower limit."""
    from world_model.v2.robots.nero_arm import config as C
    q = np.tile(0.5 * (C.URDF_LIMITS[:, 0] + C.URDF_LIMITS[:, 1]), (n, 1))
    if lo_margin is not None:
        k, j, m = lo_margin
        q[k, j] = C.URDF_LIMITS[j, 0] + m
    return q


def test_margin_floor_is_named_assumed():
    assert LR.JOINT_MARGIN_MIN == 0.01
    src = open(LR.__file__).read()
    assert "JOINT_MARGIN_MIN = 0.01" in src and "ASSUMED" in src.split("JOINT_MARGIN_MIN = 0.01")[1].split("\n")[0]


def test_path_row_refuses_below_the_floor_and_names_arm_joint_sample():
    r = LR.check_path(dict(left=_q(), right=_q(lo_margin=(3, 4, 0.004))))
    assert not r.ok and r.side == "right" and r.joint == 5 and r.index == 3 and r.margin_min == pytest.approx(0.004)
    assert r.why.startswith("lift_unreachable") and "right arm" in r.why and "joint 5" in r.why and "sample 3" in r.why and "ASSUMED" in r.why


def test_path_row_admits_at_the_floor_and_above_and_judges_the_upper_limit_too():
    from world_model.v2.robots.nero_arm import config as C
    assert LR.check_path(dict(left=_q(lo_margin=(0, 0, 0.0100001)), right=_q())).ok
    assert not LR.check_path(dict(left=_q(lo_margin=(0, 0, 0.0099)), right=_q())).ok
    q = _q()
    q[2, 5] = C.URDF_LIMITS[5, 1] - 0.002                                       # the UPPER limit of joint 6
    r = LR.check_path(dict(left=q, right=_q()))
    assert not r.ok and r.side == "left" and r.joint == 6 and r.index == 2
    assert LR.check_path(dict(left=q, right=_q()), margin_min=0.001).ok          # an explicit floor overrides


def test_path_row_rejects_malformed_samples():
    with pytest.raises(ValueError):
        LR.check_path(dict(left=np.zeros((4, 6)), right=_q()))
    bad = _q()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        LR.check_path(dict(left=bad, right=_q()))


def test_hpp_carry_row_reads_every_p1_sample_of_both_arms():
    from world_model.v2.runs.carry import hpp_carry as HC
    from world_model.v2.backends import hpp_static as HS
    n = 6
    full = np.zeros((n, 18))
    full[:, HS.COL["left"]] = _q(n)
    full[:, HS.COL["right"]] = _q(n)
    assert HC.lift_reach_row(dict(P1=dict(q=full))).ok
    full[4, HS.COL["right"].start + 2] = -2.75 + 0.003                           # right joint 3, sample 4
    r = HC.lift_reach_row(dict(P1=dict(q=full)))
    assert not r.ok and (r.side, r.joint, r.index) == ("right", 3, 4)


def test_lift_unreachable_is_a_refusal_code_and_an_admission_record():
    from world_model.v2.backends import failure_record as FR
    from world_model.v2.runs.carry import geom_loop as GL
    assert "lift_unreachable" in GL.REFUSAL_CODES and "lift_unreachable" in FR._ADMISSION
    rec = dict(outcome="refused", refusal=dict(code="lift_unreachable", why="x"), rows=[],
               run=dict(lift_reach=dict(ok=False, side="right", joint=5, margin_min=0.004, index=3, margin_floor_rad=0.01)))
    out = FR.record_from_run(rec, dict(steps=[]), None, "box_shelf")
    ev = out["evidence"]["lift_reach"]["value"]
    assert out["stage"] == "admission" and out["kind"] == "joint_limit" and ev == dict(arm="right", joint=5, margin_rad=0.004, sample=3, margin_floor_rad=0.01)
