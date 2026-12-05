"""Gate of nero/contents/assumed_sweep.py (P3, 11-21).  SIMULATION ONLY, CPU, no network.  Pure parts + the job machinery + two cheap 1-world smokes (heldout checks, redraw).

  test_parse_worlds / test_check_heldout            held-out = not in 0..49 and not an E1 world
  test_sample_set_*                                 N = 9 is grasp_rows.corners, 25 / 81 nested, inside the box, deterministic
  test_settle_table_*                               poll / max grid on a synthetic trace; the executor's check times
  test_class_of_route / test_box_of_errs            route classes and the symmetric max box
  test_perturb_roundtrip                            a measured relative edge error applied to the truth box returns the reply box
  test_redraw_counts_*                              the stress redraw rule
  test_run_jobs_resume_atomic                       one JSON per job, resume skips, leftover .tmp deleted, an exception is a record
  test_summarizers_synthetic                        grasp_settle / bind / plan_now summaries from synthetic records
  test_unloaded_tip_reads_unloaded_card_only        the pre-grasp unloaded tip row never reads the loaded G0b card
  test_heldout_report_100_101 / test_redraw_smoke   1-world smokes (cheap)
"""
import json
import os

import numpy as np
import pytest

from world_model.v2.runs.carry import assumed_sweep as AS


def test_parse_worlds():
    assert AS.parse_worlds("100-102,105") == [100, 101, 102, 105]
    assert AS.parse_worlds("7") == [7]


def test_check_heldout():
    assert AS.check_heldout([100, 149], e1_worlds=(5, 6)) == []
    assert "49" in AS.check_heldout([49, 100])[0]
    assert "E1" in AS.check_heldout([100, 101], e1_worlds=(101,))[0]


BOX = dict(dx_m=(-0.02, 0.02), dy_m=(-0.01, 0.01), dyaw_deg=(-3.0, 3.0))


def test_sample_set_nested_and_inside():
    from world_model.v2.backends import grasp_rows as GR
    s9, s25, s81 = (AS.sample_set(BOX, n) for n in (9, 25, 81))
    assert s9 == GR.corners(BOX) and len(s9) == 9 and len(s25) == 25 and len(s81) == 81
    assert s25[:9] == s9 and s81[:25] == s25                                   # nested
    for p in s81:
        assert BOX["dx_m"][0] <= p[0] <= BOX["dx_m"][1] and BOX["dy_m"][0] <= p[1] <= BOX["dy_m"][1] and BOX["dyaw_deg"][0] <= p[2] <= BOX["dyaw_deg"][1]
    assert len(set(s81)) == 81 and AS.sample_set(BOX, 81) == s81               # distinct, deterministic


def test_sample_set_degenerate_axis():
    b = dict(dx_m=(0.0, 0.0), dy_m=(-0.01, 0.01), dyaw_deg=(-1.0, 1.0))
    assert len(AS.sample_set(b, 9)) <= 9 and AS.sample_set(b, 9)[0] == (0.0, 0.0, 0.0)


def _trace(t_enter, t_end, dt=0.01, e0=5.0):
    n = int(round(t_end / dt)) + 1
    mm = [e0 * (1 - k * dt / t_enter) + 0.5 * (k * dt / t_enter) if k * dt < t_enter else 0.5 for k in range(n)]
    mm = [(e0 if k * dt < t_enter else 0.5) for k in range(n)]
    return mm, [0.1] * n


def test_settle_table_grid():
    mm, deg = _trace(3.2, 3.2 + AS.TRACE_POST_S)
    t = AS.settle_table(mm, deg)
    assert not t["2/0.05"]["reached"] and not t["2/0.01"]["reached"]
    assert t["4/0.05"]["reached"] and abs(t["4/0.05"]["settle_s"] - 3.2) < 1e-9
    assert t["4/0.1"]["settle_s"] == 3.2 and t["10/0.02"]["settle_s"] == 3.2
    mm2, deg2 = _trace(3.23, 3.23 + AS.TRACE_POST_S)
    t2 = AS.settle_table(mm2, deg2)
    assert abs(t2["10/0.1"]["settle_s"] - 3.3) < 1e-9 and abs(t2["10/0.05"]["settle_s"] - 3.25) < 1e-9 and abs(t2["10/0.01"]["settle_s"] - 3.23) < 1e-9     # a coarser poll enters later
    assert not t2["2/0.1"]["reached"]


def test_settle_table_never_enters_and_deg_gate():
    mm, deg = [5.0] * 100, [0.1] * 100
    t = AS.settle_table(mm, deg, complete=False)
    assert not any(v["reached"] for v in t.values())
    mm, deg = [0.5] * 100, [2.0] * 100                                        # angle outside
    assert not any(v["reached"] for v in AS.settle_table(mm, deg).values())


def test_class_of_route_and_box():
    c = AS.class_of_route([("turn", -10.0), ("line", 0.25), ("turn", 90.0)])
    assert c["key"] == "L1T2" and c["n_seg"] == 3 and abs(c["line_max_m"] - 0.25) < 1e-12 and c["turn_max_deg"] == 90.0
    assert AS.class_of_route([("line", 2.0)])["line_bin"] == 3
    assert AS.class_of_route([])["key"] == "L0T0"
    b = AS.box_of_errs([dict(dx_m=0.001, dy_m=-0.002, dyaw_deg=0.5), dict(dx_m=-0.003, dy_m=0.001, dyaw_deg=-0.2)])
    assert b["dx_m"] == [-0.003, 0.003] and b["dy_m"] == [-0.002, 0.002] and b["dyaw_deg"] == [-0.5, 0.5]


def test_perturb_roundtrip():
    truth, reply = [100, 200, 300, 260], [96, 205, 310, 250]
    e = AS.edge_errors(reply, truth)
    assert AS.perturb_box(truth, e, (2208, 1242)) == reply
    assert AS.perturb_box(truth, [0.0, 0.0, -2.0, 0.0], (2208, 1242)) is None          # empty after the shift
    assert AS.perturb_box([5, 5, 50, 50], [-1.0, 0, 0, 0], (2208, 1242))[0] == 0     # clipped to the image


def test_redraw_counts_rule():
    pos = {"crate": {"sx": (0.2, 0.3), "sy": (0.2, 0.3), "sz": (0.1, 0.2)}}
    assert AS.redraw_counts(pos, range(20)) == [0] * 20
    neg = {"crate": {"sx": (-0.3, 0.3), "sy": (-0.3, 0.3), "sz": (-0.2, 0.2)}}      # P(accept) = 1/8
    c = AS.redraw_counts(neg, range(300))
    assert c == AS.redraw_counts(neg, range(300)) and 3.0 < np.mean(c) < 12.0       # mean redraws (1-p)/p = 7
    capped = AS.redraw_counts({"c": {"sx": (-1e3, 1e-3), "sy": (-1e3, 1e-3), "sz": (-1e3, 1e-3)}}, [0, 1], cap=50)
    assert capped == [51, 51]


def _dummy_worker(p, ctx):
    if p.get("boom"):
        raise RuntimeError("boom")
    return dict(world=p["world"], value=p["world"] * 2)


def test_run_jobs_resume_atomic(tmp_path):
    AS.WORKERS["dummy"] = _dummy_worker
    try:
        jobs = [("a", dict(world=1)), ("b", dict(world=2)), ("c", dict(world=3, boom=True))]
        assert AS.run_jobs("dummy", jobs, tmp_path) == 3
        d = tmp_path / "dummy" / "jobs"
        assert sorted(p.name for p in d.glob("*.json")) == ["a.json", "b.json", "c.json"] and not list(d.glob("*.tmp"))
        c = json.loads((d / "c.json").read_text())
        assert c["schema"] == AS.SCHEMA and c["ok"] is False and "boom" in c["error"]["why"]
        assert json.loads((d / "a.json").read_text())["result"]["value"] == 2
        (d / "z.json.tmp").write_text("{")
        assert AS.run_jobs("dummy", jobs, tmp_path) == 0 and not (d / "z.json.tmp").exists()      # resume: nothing reruns; leftover tmp deleted
        (d / "b.json").write_text("{not json")
        assert AS.run_jobs("dummy", jobs, tmp_path) == 1                                           # a corrupt file is rerun
        assert AS.run_jobs("dummy", jobs, tmp_path, resume=False) == 3
    finally:
        del AS.WORKERS["dummy"]


def _rec(world, result, ok=True):
    return dict(schema=AS.SCHEMA, sub="x", key=f"w{world}", params=dict(world=world), ok=ok, error=None, result=result, wall_s=1.0)


def test_summarizers_synthetic():
    mm, deg = _trace(3.2, 3.2 + AS.TRACE_POST_S)
    gs = dict(cls="default_ok", table=AS.settle_table(mm, deg), first_entry_s=3.2, sim_s=3.7, wall_per_sim_s=2.0, e0=dict(mm=5.0, deg=0.1), final=dict(mm=0.5, deg=0.1), complete=True)
    d, md = AS.sum_grasp_settle([_rec(100, gs), _rec(101, dict(cls="none"))])
    assert d["n"] == 1 and d["table"]["4/0.05"]["reached"] == 1 and d["table"]["2/0.05"]["reached"] == 0 and "| 4/0.05 |" in md
    bd = dict(ok=7, wrong=1, refused=2, kinds={"ambiguous": 2})
    b = dict(n_draws=10, modes={m: {f"{f:g}": dict(bd) for f in AS.BIND_GRID} for m in AS.BIND_MODES})
    d, md = AS.sum_bind([_rec(100, b), _rec(101, b)])
    assert d["modes"]["crate_only"]["0.6"] == dict(ok=14, wrong=2, refused=4, n=20, kinds={"ambiguous": 4}) and "| 0.6 |" in md
    pn = dict(spec="mock:geo:oracle", runs={str(k): dict(k=k, outcome="admitted" if k else "refused", refused_by=None if k else "proposer_error", plan_used=3, wall_s=9.0) for k in AS.PLAN_NOW_GRID})
    d, md = AS.sum_plan_now([_rec(100, pn)])
    assert d["by_spec"]["mock:geo:oracle"]["0"]["outcomes"] == {"refused": 1} and d["by_spec"]["mock:geo:oracle"]["1"]["outcomes"] == {"admitted": 1}


def test_safety_report_synthetic(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for s in range(3):
        fl = {k: dict(error=e, truth=0.25) for k, e in dict(cx=0.001 * (s + 1), cy=-0.002, yaw=1.0 * (s + 1), sx=0.0, sy=0.0).items()}
        (runs / f"box_bookcase_w100_zed2i_lab_s{s}.json").write_text(json.dumps(dict(entities=dict(crate=dict(fields=fl)))))
    hw = tmp_path / "hw.json"
    hw.write_text(json.dumps(dict(crate={f: dict(max=0.01, n=160) for f in ("cx", "cy", "cz", "sx", "sy", "sz", "yaw")})))
    card = dict(per={"tucked/0.25": dict(n=702, valid=True, box=dict(dx_m=[-0.008, 0.008], dy_m=[-0.007, 0.007], dyaw_deg=[-3.0, 3.0]))})
    g = [dict(e0=dict(mm=2.0, deg=0.5), final=dict(mm=0.8, deg=0.2), r_claw_m=dict(left=0.5, right=0.6))]
    d, md = AS.safety_report(g, card, runs, hw)
    assert d["m7"]["n"] == 3 and abs(d["m7"]["yaw_abs_rad"]["max"] - np.radians(3.0)) < 1e-9
    assert abs(d["tucked/0.25"]["yaw_arc_m"] - 0.6 * np.radians(3.0)) < 1e-12 and "CAPTURE_MARGIN_M" in md and "double count" in md


def test_unloaded_tip_reads_unloaded_card_only(monkeypatch):
    """P3 audit: grasp_rows' unloaded tip row calls base_tip_model.accels_unloaded (the MEASURED unloaded card, core/results.BASE_UNLOADED_CARD) and never base_tip_model.accels / card (the loaded base card).
    With no unloaded card measured (path None) the row is MISSING, never a substitute."""
    import inspect
    from world_model.v2.backends import base_tip_model as BT
    from world_model.v2.backends import grasp_rows as GR
    from world_model.v2.core import results as RES
    src = inspect.getsource(GR._tip_unloaded)
    assert "accels_unloaded" in src and "BT.accels(" not in src and "BT.card" not in src

    def boom(*a, **k):
        raise AssertionError("the loaded base card was read for an unloaded move")
    monkeypatch.setattr(BT, "card", boom)
    monkeypatch.setattr(BT, "accels", boom)
    from world_model.v2.planners import approach as AP
    row = GR._tip_unloaded("box_bookcase", AP.tucked_q(), 0.25, "tucked")
    assert row.name == "pre_base_tip_unloaded"
    assert (RES.BASE_UNLOADED_CARD is not None) or row.guarantee == "missing"


def test_heldout_report_100_101():
    r = AS.heldout_report([100, 101])
    assert r["held_out"], r["problems"]
    assert r["worlds"] == [100, 101] and r["noise_study_worlds"][0] == 0 and r["noise_study_worlds"][1] <= 49
    bad = AS.heldout_report([3, 100])
    assert not bad["held_out"] and any("0..49" in p for p in bad["problems"])


def test_redraw_smoke(tmp_path):
    out = AS.w_redraw(dict(world=100, n_draws=3, seed=1), dict(work=str(tmp_path)))
    assert len(out["natural"]["counts"]) == 3 and set(out["stress"]) == {f"{a:g}" for a in AS.STRESS_A}
    assert all(c == 0 for c in out["natural"]["counts"]) and out["natural"]["size_lo_min"] > 0.0           # a measured set never has a size interval below 0
    assert out["stress"]["3"]["p_accept_model"] == pytest.approx(1 / 64)
