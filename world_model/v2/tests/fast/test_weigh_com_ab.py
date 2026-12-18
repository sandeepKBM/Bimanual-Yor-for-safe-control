"""runs/weigh_com_ab.py: the case list, the binomial interval, the record assembly, resume, the summary and the plan-reuse guard (no sim)."""
from __future__ import annotations

import json
import pathlib
import types

import numpy as np
import pytest

from world_model.v2.core import tasks as TK
from world_model.v2.runs import weigh_com_ab as AB


def _worlds():
    w = types.SimpleNamespace(box_outer=(0.29, 0.33, 0.1), wall_t=0.01, contents_half=(0.04, 0.06, 0.05))
    return {s[0]: w for s in AB.SCENES}


def test_cases_are_fixed_by_the_root_seed():
    a, b = AB.make_cases(worlds=_worlds()), AB.make_cases(worlds=_worlds())
    assert a == b
    assert len(a) == len(AB.SCENES) * (AB.N_DRAWS + AB.N_CORNER) == 144
    assert len({c["id"] for c in a}) == 144 and len({c["seed"] for c in a}) == 144 and len({c["probe_i"] for c in a}) == 144
    lo, hi = TK.prior_box(AB.TASK)
    for c in a:
        hx, hy = c["reach"]
        assert abs(c["xy"][0]) <= hx + 1e-9 and abs(c["xy"][1]) <= hy + 1e-9
        if c["kind"] == "draw":
            assert lo <= c["kg"] <= hi
        else:
            assert AB.CORNER_KG[0] <= c["kg"] <= AB.CORNER_KG[1]
            assert abs(abs(c["xy"][0]) - hx) < 1e-5 and abs(abs(c["xy"][1]) - hy) < 1e-5
    corners = {(np.sign(c["xy"][0]), np.sign(c["xy"][1])) for c in a if c["scene"] == "nominal" and c["kind"] == "corner"}
    assert len(corners) == 4


def test_probe_index_is_disjoint_from_the_e2e_worlds():
    assert min(c["probe_i"] for c in AB.make_cases(worlds=_worlds())) >= 1000


def test_binom_ci_known_values():
    lo, hi = AB.binom_ci(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1684, abs=1e-3)
    lo, hi = AB.binom_ci(20, 20)
    assert hi == 1.0 and lo == pytest.approx(0.8316, abs=1e-3)
    lo, hi = AB.binom_ci(5, 10)
    assert (lo, hi) == pytest.approx((0.1871, 0.8129), abs=1e-3)
    assert AB.binom_ci(0, 0) == (None, None)


def test_stats_and_bins():
    s = AB.stats([1.0, 2.0, 3.0, None, float("nan")])
    assert s["n"] == 3 and s["max"] == 3.0 and s["p50"] == 2.0
    assert AB.stats([]) is None
    assert [AB.mass_bin(x) for x in (0.5, 1.49, 1.5, 3.5, 5.0)] == [0, 0, 1, 3, 3]
    assert AB.mass_bin(5.5) is None


def _carry(**kw):
    return dict(dict(claw_Fz_max_N=10.0, claw_cap_N=20.0, tau_ratio_max=0.5, base_flags=[], viol=None, viol_all={}, contents_drift_mm=1.0, delivered=True), **kw)


def test_violation_reasons():
    assert AB.violation_reasons(_carry()) == []
    assert AB.violation_reasons(_carry(claw_Fz_max_N=21.0)) == ["claw_force"]
    assert AB.violation_reasons(_carry(tau_ratio_max=1.0)) == ["torque_sat"]
    assert AB.violation_reasons(_carry(base_flags=["wheel_liftoff"])) == ["wheel_liftoff"]
    assert "U:obj_tilt" in AB.violation_reasons(_carry(viol_all={"obj_tilt": 3}))
    assert AB.violation_reasons(dict(error="boom")) == [] and AB.violation_reasons(None) == []
    assert AB.violation_reasons(_carry(claw_cap_N=float("nan"), claw_Fz_max_N=99.0)) == []       # no cap known: not a verdict


def _com(**kw):
    com = dict(box=[[0, 1], [0, 1], [0, 1]], widths_m=[0.1, 0.1, 0.5], options={"xy": dict(box=[], widths_m=[0.1, 0.1, 0.5]), "xy_rungs": dict(box=[], widths_m=[0.09, 0.09, 0.5]),
               "xy_tilt": dict(box=[], widths_m=[0.1, 0.1, 0.3]), "xy_accel": dict(box=[], widths_m=[0.1, 0.1, 0.5])}, height=dict(z_by_kind=dict(tilt=[0.0, 0.1], accel=None), gate_failed=["accel/x: overshoot"]))
    com.update(kw)
    return com


def _res(com=None, admitted=("xy", "xy_rungs", "xy_tilt"), carries=None):
    ops = {}
    for n in AB.OPTIONS:
        ok = n in admitted
        ops[n] = dict(admitted=ok, **(dict(a_plan=0.5 if n != "xy_tilt" else 0.6, a_admit=1.0, u_nom=0.9) if ok else dict(refused_by="base_cmd", refused="tip")), meas=None)
    carries = carries if carries is not None else {"a_plan=0.500000000": dict(options=["xy", "xy_rungs"], **_carry(claw_Fz_max_N=30.0)), "a_plan=0.600000000": dict(options=["xy_tilt"], **_carry())}
    return dict(outcome="ab", ab=dict(options=ops, carries=carries, reads=[], c0_contents_pos_m=[0, 0, 0]), probe=dict(why="free", probe_time_s=12.0, com=com if com is not None else _com()), hpp={})


CASE = dict(id="nominal_c00", scene="nominal", kg=2.0, xy=[0.0, 0.0], k=0, kind="draw")


def test_assemble_record_maps_options_to_carries():
    r = AB.assemble_record(CASE, _res(), 10.0, "abc")
    assert r["status"] == "judged"
    o = r["options"]
    assert not o["prior"]["admitted"] and o["prior"]["fallback"] is None and o["prior"]["widths_m"] is None
    assert o["xy"]["violation"] and o["xy"]["violations"] == ["claw_force"] and o["xy_rungs"]["violation"]
    assert o["xy_tilt"]["admitted"] and not o["xy_tilt"]["violation"] and o["xy_tilt"]["carry_key"] == "a_plan=0.600000000" and o["xy_tilt"]["delivered"] is True
    assert o["xy_rungs"]["widths_m"] == [0.09, 0.09, 0.5]
    assert "height_dropped" in o["xy_accel"]["fallback"] and "overshoot" in o["xy_accel"]["fallback"]
    assert o["xy_tilt"]["fallback"] is None and o["xy"]["fallback"] is None
    json.dumps(r)


def test_assemble_record_not_judged_and_no_box_fallbacks():
    r = AB.assemble_record(CASE, dict(outcome="refused", refused_by="static", refused="inconsistent"), 3.0)
    assert r["status"] == "not_judged" and r["refused_by"] == "static"
    com = dict(box=None, reason="the ladder ended with 'jam', not free", options=None)
    r = AB.assemble_record(CASE, _res(com=com, admitted=("prior",), carries={}), 1.0)
    for n in AB.OPTIONS[1:]:
        assert r["options"][n]["fallback"].startswith("no_box")
    com = _com(options={"xy": dict(box=[], widths_m=[0.1, 0.1, 0.5]), "xy_rungs": None}, options_reason=dict(xy_rungs="the intervals do not intersect"))
    assert "do not intersect" in AB.option_fallback(com, "xy_rungs")


def test_carry_error_is_reported_apart():
    res = _res(carries={"a_plan=0.500000000": dict(options=["xy", "xy_rungs"], error="boom"), "a_plan=0.600000000": dict(options=["xy_tilt"], **_carry())})
    r = AB.assemble_record(CASE, res, 1.0)
    assert r["options"]["xy"]["carry_error"] and not r["options"]["xy"]["violation"] and r["options"]["xy"]["delivered"] is None


def test_done_ids_resume_and_torn_files(tmp_path):
    d = tmp_path / "cases"
    d.mkdir()
    (d / "a.jsonl").write_text(json.dumps(dict(schema=AB.SCHEMA, id="a")) + "\n")
    (d / "b.jsonl").write_text('{"schema": "weigh_com_ab/1", "id"')            # torn
    (d / "c.jsonl.tmp").write_text("x")
    (d / "d.jsonl").write_text(json.dumps(dict(schema="old", id="d")) + "\n")
    assert AB.done_ids(tmp_path) == {"a"}
    assert not (d / "c.jsonl.tmp").exists()
    AB.write_atomic(d / "e.jsonl", "{}\n")
    assert not list(d.glob("*.tmp"))


def test_init_writes_cases_before_runs_and_refuses_to_overwrite(tmp_path, monkeypatch):
    orig = AB.make_cases
    monkeypatch.setattr(AB, "make_cases", lambda *a, **k: orig(worlds=_worlds()))
    calib = tmp_path / "CALIB.json"
    calib.write_text(json.dumps(dict(COM=dict(per_task={AB.TASK: dict(EPS_COM_LAT=dict(value=0.002, n=20, tag="MEASURED"))}))))
    AB.init(tmp_path / "out", calib)
    assert (tmp_path / "out" / "PREREG.md").exists() and (tmp_path / "out" / "cases.json").exists()
    text = (tmp_path / "out" / "PREREG.md").read_text()
    assert "ASSUMED" in text and "MEASURED" in text and "Pass rule" in text and "EPS_COM_LAT" in text
    cfg = json.loads((tmp_path / "out" / "CONFIG.json").read_text())
    assert cfg["smoke"] and cfg["calib_sha256"]
    with pytest.raises(SystemExit):
        AB.init(tmp_path / "out", calib)


def test_summary_counts_and_pass_rule():
    cases = AB.make_cases(worlds=_worlds())[:3]
    recs = []
    for k, c in enumerate(cases):
        cc = dict(CASE, id=c["id"], scene=c["scene"], kg=c["kg"])
        res = _res(admitted=("xy",) if k == 0 else ("xy", "xy_tilt"), carries={"a_plan=0.500000000": dict(options=["xy"], **_carry(claw_Fz_max_N=30.0 if k == 0 else 5.0)),
                                                                            "a_plan=0.600000000": dict(options=["xy_tilt"], **_carry())})
        r = AB.assemble_record(cc, res, 5.0 + k)
        r["case"] = cc
        recs.append(r)
    recs.append(dict(schema=AB.SCHEMA, id="x", case=dict(CASE, id="x"), status="not_judged", refused_by="static", reason="r", wall_s=1))
    text, S = AB.summarize_records(recs, cases + [dict(CASE, id="x")], {"drawn_w04": dict(status="skipped", reason="no saved plan")})
    assert S["n_judged"] == 3 and S["n_not_judged"] == 1
    assert S["options"]["xy"]["admitted"] == 3 and S["options"]["xy"]["violations"] == 1 and not S["options"]["xy"]["pass"]
    assert S["options"]["xy_tilt"]["admitted"] == 2 and S["options"]["xy_tilt"]["violations"] == 0 and S["options"]["xy_tilt"]["pass"]
    assert S["options"]["prior"]["admitted"] == 0 and S["options"]["prior"]["pass"]
    assert "95% exact" in text and "Skipped scenes" in text and "max over n" in text and "<=" not in text.split("## Pass rule")[1].split("##")[0]
    assert S["options"]["xy"]["violation_ids"] == [cases[0]["id"]]


def test_solve_guard_refuses_a_problem_without_a_saved_solution(tmp_path, monkeypatch):
    HPL = AB.importlib.import_module("world_model.v2.planners.hpp_planner")
    pj = tmp_path / "problem.json"
    pj.write_text("{}")
    called = []
    monkeypatch.setattr(HPL, "run", lambda problem_json, timeout_s=None, cache_dir=None, hpp_python=None, parts=None, workers=1, tries=4: called.append(problem_json) or "solved")
    monkeypatch.setattr(HPL, "content_key", lambda pj_, parts=None: "k" * 8)
    with AB._SolveGuard():
        with pytest.raises(AB.NoSavedPlan):
            HPL.run(pj)
        assert not called
        (tmp_path / "cache").mkdir()
        (tmp_path / "cache" / f"{'k' * 8}.json").write_text("{}")
        assert HPL.run(pj, timeout_s=3) == "solved" and called
    assert HPL.run is not None and not isinstance(HPL.run, type(None))


def test_the_run_pins_the_card_of_official_run_2():
    from world_model.v2.core import results as RES
    assert "base_end_error_stand_2026-12-14" in RES.BASE_END_ERROR_STAND_CARD_RUN2 and "t6s4" not in RES.BASE_END_ERROR_STAND_CARD_RUN2
    assert RES.PROBE_CALIB_CLAW_GUARD_COM2.endswith("probe_calib_claw_guard_com2_2026-12-15/CALIB.json")
