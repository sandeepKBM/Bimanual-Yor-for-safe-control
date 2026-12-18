"""box_shelf has its own parking card and claw_guard calibration (2026-12-15): the lookups read box_shelf's own entry, never box_stand's; box_stand and pot keep reading their 2026-12-14 files;
a missing file or key fails closed (missing_card / ValueError).  Fast: tmp cards, no sim.  The pointers are in core/results.py."""
import json
import os

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.backends.carry import probe as P
from world_model.v2.core import results as RS

ROUTE = (("line", 0.5), ("turn", 180.0))
COV = dict(n_segments_max=4, line_m_max=1.0, turn_deg_max=180.0)


def _pd(dev):
    return dict(lat_max_m=0.01, yaw_max_deg=1.0, R_m=0.7, dev_max_m=dev, n=10, statistic="max over n", tag="MEASURED test fixture")


def _card(path, per):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(per=per)))
    return str(path)


# ------------------------------------------------------------------------------------------------------ parking card
def test_pointers_are_distinct_files():
    assert RS.BASE_END_ERROR_SHELF_CARD != RS.BASE_END_ERROR_STAND_CARD
    assert "base_end_error_shelf_t6s4_v2_2026-12-15" in RS.BASE_END_ERROR_SHELF_CARD
    assert BR.END_CARDS_EXTRA == (RS.BASE_END_ERROR_STAND_CARD, RS.BASE_END_ERROR_SHELF_CARD)


def test_shelf_reads_its_own_key_stand_keeps_its_own(tmp_path, monkeypatch):
    stand = _card(tmp_path / "s" / "C.json", {"loaded:box_stand/0.1": dict(valid=True, covered=COV, path_dev=_pd(0.02))})
    shelf = _card(tmp_path / "h" / "C.json", {"loaded:box_shelf/0.1": dict(valid=True, covered=COV, path_dev=_pd(0.07))})
    monkeypatch.setattr(BR, "END_CARD", None)
    monkeypatch.setattr(BR, "END_CARDS_EXTRA", (stand, shelf))
    m, tag, src = BR.carry_tracking_margin(0.1, "box_shelf", ROUTE)
    assert m == 0.07 and src == shelf and "loaded:box_shelf/0.1" in tag
    m, tag, src = BR.carry_tracking_margin(0.1, "box_stand", ROUTE)
    assert m == 0.02 and src == stand


def test_shelf_never_takes_the_stand_key(tmp_path, monkeypatch):
    """only box_stand has the key: box_shelf is missing_card (no mapping onto box_stand), also when the shelf card file is absent."""
    stand = _card(tmp_path / "s" / "C.json", {"loaded:box_stand/0.1": dict(valid=True, covered=COV, path_dev=_pd(0.02))})
    monkeypatch.setattr(BR, "END_CARD", None)
    for extra in ((stand, str(tmp_path / "absent.json")), (str(tmp_path / "absent.json"), stand)):
        monkeypatch.setattr(BR, "END_CARDS_EXTRA", extra)
        m, why, _ = BR.carry_tracking_margin(0.1, "box_shelf", ROUTE)
        assert m is None and why.startswith("missing_card") and "loaded:box_shelf/0.1" in why
        assert BR.carry_end_error(0.1, "box_shelf", ROUTE)[0] is None


def test_shelf_invalid_key_fails_closed(tmp_path, monkeypatch):
    shelf = _card(tmp_path / "h" / "C.json", {"loaded:box_shelf/0.1": dict(valid=False, U_kinds=["contact"], covered=COV, path_dev=_pd(0.07))})
    monkeypatch.setattr(BR, "END_CARD", None)
    monkeypatch.setattr(BR, "END_CARDS_EXTRA", (shelf,))
    m, why, _ = BR.carry_tracking_margin(0.1, "box_shelf", ROUTE)
    assert m is None and why.startswith("missing_card") and "invalid" in why


def test_installed_stand_card_unchanged_by_the_shelf_pointer():
    """box_stand still reads the stand card of 2026-12-14 (the installed pointers, real files): same value as reading that file's key directly."""
    if not os.path.exists(RS.BASE_END_ERROR_STAND_CARD):
        pytest.skip("stand card not readable here")
    per = json.loads(open(RS.BASE_END_ERROR_STAND_CARD).read())["per"]
    m, tag, src = BR.carry_tracking_margin(0.1, "box_stand", ROUTE)
    assert m == pytest.approx(per["loaded:box_stand/0.1"]["path_dev"]["dev_max_m"]) and src == RS.BASE_END_ERROR_STAND_CARD
    assert not any(k.startswith("loaded:box_shelf") for k in per)


# ------------------------------------------------------------------------------------------------------ claw_guard calibration
def _claw(v):
    return {k: dict(value=v, n=20, n_worlds=20) for k in ("EPS_CLAW", "K_STEP_CLAW")}


def _calib(path, task, v):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(method="claw_guard", CLAW=dict(per_task={task: _claw(v)}), per_task={task: dict(n=20)}, eps=dict(EPS_LO=0.1, EPS_FREE=0.03))))
    return path


def test_calib_file_per_task(monkeypatch):
    monkeypatch.delenv("PL_CLAW_CALIB", raising=False)
    old = P.NEW_CALIB["claw_guard"]
    assert str(old) == RS.PROBE_CALIB_CLAW_GUARD and "probe_calib_claw_guard_2026-12-14" in str(old)
    for t in ("box_stand", "pot", None):
        assert P.claw_calib_file(t) == old
    own = P.claw_calib_file("box_shelf")
    assert str(own) == RS.PROBE_CALIB_CLAW_GUARD_EXTRA[0] and own != old and "claw_guard_shelf_2026-12-15" in str(own)
    assert P.default_calib("claw_guard") == str(old) and P.default_calib("claw_guard", "box_stand") == str(old) and P.default_calib("claw_guard", "box_shelf") == str(own)
    assert all(t not in P._calib_tasks(f) for f in RS.PROBE_CALIB_CLAW_GUARD_EXTRA for t in ("box_stand", "pot"))   # box_stand and pot are not remapped


def test_env_override_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("PL_CLAW_CALIB", str(tmp_path / "x.json"))
    assert P.claw_calib_file("box_shelf") == P.claw_calib_file("box_stand") == tmp_path / "x.json"


def test_shelf_calibration_missing_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("PL_CLAW_CALIB", raising=False)
    monkeypatch.setattr(RS, "PROBE_CALIB_CLAW_GUARD_EXTRA", (str(tmp_path / "absent" / "CALIB.json"),))
    with pytest.raises(ValueError, match="box_shelf"):                                   # no file serves it; the 12-14 file has no box_shelf entry
        P._claw_calib("box_shelf")
    from world_model.v2.backends import rule1_contents as R1
    with pytest.raises(R1.NoCalibration):
        R1.claw_read_spec("box_shelf", 0.01)


def test_shelf_reads_own_file_stand_and_pot_keep_theirs(tmp_path, monkeypatch):
    monkeypatch.delenv("PL_CLAW_CALIB", raising=False)
    own = _calib(tmp_path / "shelf" / "CALIB.json", "box_shelf", 7.0)
    monkeypatch.setattr(RS, "PROBE_CALIB_CLAW_GUARD_EXTRA", (str(own),))
    assert P._claw_calib("box_shelf")["EPS_CLAW"][0] == 7.0 and str(own) in P._claw_calib("box_shelf")["EPS_CLAW"][1]
    old = json.loads(open(P.NEW_CALIB["claw_guard"]).read())["CLAW"]["per_task"]
    for t in ("box_stand", "pot"):                                                         # the 2026-12-14 values, unchanged
        e = P._claw_calib(t)
        assert e["EPS_CLAW"][0] == pytest.approx(old[t]["EPS_CLAW"]["value"]) and e["K_STEP_CLAW"][0] == pytest.approx(old[t]["K_STEP_CLAW"]["value"])
        assert "probe_calib_claw_guard_2026-12-14" in e["EPS_CLAW"][1]
    assert "box_shelf" not in old                                                        # box_shelf is not in the 12-14 file: no stand-in from it


def test_installed_shelf_calibration_is_read_for_box_shelf(monkeypatch):
    """the real files: box_shelf reads probe_calib_claw_guard_shelf_2026-12-15, box_stand / pot the 2026-12-14 file; a task is not read from the other task's file."""
    monkeypatch.delenv("PL_CLAW_CALIB", raising=False)
    shelf_f = RS.PROBE_CALIB_CLAW_GUARD_EXTRA[0]
    if not os.path.exists(shelf_f):
        pytest.skip("shelf calibration not measured yet")
    new = json.loads(open(shelf_f).read())
    assert set(new["CLAW"]["per_task"]) == {"box_shelf"} and new["per_task"]["box_shelf"]["n"] == 20
    e = P._claw_calib("box_shelf")
    assert e["EPS_CLAW"][0] == pytest.approx(new["CLAW"]["per_task"]["box_shelf"]["EPS_CLAW"]["value"]) and "claw_guard_shelf_2026-12-15" in e["EPS_CLAW"][1]
    assert "claw_guard_shelf" not in P._claw_calib("box_stand")["EPS_CLAW"][1] and "claw_guard_shelf" not in P._claw_calib("pot")["EPS_CLAW"][1]
    cal = P.load_calib(P.default_calib("claw_guard", "box_shelf"), "claw_guard")["eps"]
    assert float(cal["EPS_FREE"]) == new["eps"]["EPS_FREE"]
