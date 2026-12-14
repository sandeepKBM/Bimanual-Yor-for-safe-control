"""pure parts of the validation harness (no server, no sockets): statistics, series checks, result schema, soak aggregation."""
import math

from world_model.v2.runs.house.teleop.validate import checks as K
from world_model.v2.runs.house.teleop.validate import scenarios as S
from world_model.v2.runs.house.teleop.validate import soak as SK


def test_percentile_and_stats():
    assert K.percentile([], 50) is None
    assert K.percentile([5], 95) == 5
    xs = list(range(101))
    assert K.percentile(xs, 50) == 50 and K.percentile(xs, 95) == 95 and K.percentile(xs, 100) == 100
    assert abs(K.percentile([0, 10], 25) - 2.5) < 1e-9
    st = K.stats([1, 2, 3, None, float("nan")])
    assert st["n"] == 3 and st["mean"] == 2 and st["max"] == 3 and st["min"] == 1
    assert K.stats([])["n"] == 0 and K.stats([])["p50"] is None


def test_slope_per_min():
    ts = [0, 10, 20, 30]
    assert abs(K.slope_per_min(ts, [100, 101, 102, 103]) - 6.0) < 1e-9      # 0.1 MB/s = 6 MB/min
    assert abs(K.slope_per_min(ts, [5, 5, 5, 5])) < 1e-12
    assert K.slope_per_min([1], [1]) is None and K.slope_per_min([2, 2], [1, 3]) is None


def test_resample_and_dedupe():
    t, v = K.dedupe_time([0, 0, 1, 1, 2], [0, 9, 1, 9, 2])
    assert t == [0, 1, 2] and v == [0, 1, 2]
    gt, gv = K.resample([0, 1, 2], [0, 1, 4], 0.5)
    assert len(gt) == 5 and abs(gv[1] - 0.5) < 1e-9 and abs(gv[3] - 2.5) < 1e-9


def test_monotone_and_jump_metrics():
    decay = [0.5 * math.exp(-0.1 * i / 0.2) for i in range(30)]
    assert K.violations(decay, "down", 0.01)[0] == 0
    assert K.max_relative_drop(decay) < 0.45                     # exp(-0.5) decay: 39 % per step
    snap = [0.5, 0.5, 0.0, 0.0]
    assert K.max_relative_drop(snap) == 1.0
    zig = [0.1, 0.3, 0.2, 0.4, 0.3, 0.5]
    n, worst = K.violations(zig, "up", 0.05)
    assert n == 2 and abs(worst - 0.1) < 1e-9
    assert K.flicker([0, 1, 2, 3]) == 1.0 and K.flicker(zig) > 1.5
    assert K.flicker([0.5, 0.5]) == 0.0
    assert K.max_step([0, 0.1, 0.5, 0.45]) == 0.4 or abs(K.max_step([0, 0.1, 0.5, 0.45]) - 0.4) < 1e-9
    assert K.strictly_increasing([0.1, 0.2, 0.35], 0.05) and not K.strictly_increasing([0.1, 0.12], 0.05)


def test_first_time_below():
    ts = [0, 1, 2, 3, 4]
    assert K.first_time_below(ts, [1, 0.5, 0.03, 0.01, 0.0], 0.02) == 3
    assert K.first_time_below(ts, [1, 0.5, 0.03, 0.01, 0.5], 0.02) is None
    assert K.first_time_below(ts, [0, 0, 0, 0, 0], 0.02) == 0


def test_result_schema():
    r = K.Result(1, "demo", "carry")
    assert r.passed is False                                      # no checks -> not passed
    r.check("a", 1.23456, "> 1", True)
    r.check("b", float("nan"), "finite", False)
    r.metric("m", [1.0, float("inf")])
    d = r.to_dict()
    assert K.validate_result(d) == [] and d["passed"] is False and d["id"] == "1"
    assert d["checks"][1]["value"] is None and d["metrics"]["m"] == [1.0, None]
    r2 = K.Result("2", "ok", "pick")
    r2.check("x", 1, "1", True)
    assert r2.passed and K.validate_result(r2.to_dict()) == []
    r2.force(False, "forced")
    assert not r2.to_dict()["passed"] and "forced" in r2.to_dict()["notes"]
    bad = dict(r2.to_dict())
    bad.pop("metrics")
    assert K.validate_result(bad)
    assert K.validate_result(dict(r2.to_dict(), passed=True, checks=[])) == ["passed without any check"]
    tbl = K.summary_table([r2.to_dict(), d])
    assert tbl.count("\n") == 4 and "FAIL" in tbl


def test_scenario_registry_and_helpers():
    ids = S.all_ids()
    assert len(ids) == len(set(ids))
    for want in [str(i) for i in range(1, 21)] + ["7b"]:
        assert want in ids, want
    assert S.parse_ghost("vx +0.54  vy -0.01  wz +0.00") == dict(vx=0.54, vy=-0.01, wz=0.0)
    assert S.parse_ghost("") is None
    tel = dict(viz=dict(base_t=dict(req=0.4, perm=0.2), lift=dict(req=0.0, perm=0.6)), cmd_twist=[0.5, 0, 0], safe_twist=[0.2, 0, 0])
    assert S.vmax(tel) == 0.6 and S.vch(tel, "base_t", "perm") == 0.2 and S.vch(tel, "arm_l") == 0.0
    assert abs(S.twist_gap(tel) - 0.3) < 1e-9


def test_failed_result_has_schema():
    rs = S.failed_result(["14", "17"], "pick", "boom")
    assert [r.id for r in rs] == ["14", "17"] and all(not r.passed and K.validate_result(r.to_dict()) == [] for r in rs)


def test_soak_window_and_overall():
    per_s = [dict(render_fps=10.0 + i, streamed_fps=9.0, tel_hz=20.0, rtf=0.5, render_ms=30.0, tick_ms=5.0) for i in range(10)]
    w = SK.window_record(0, 0, 10, per_s, [10, 20, 30], [5, 6], dict(total_mb=100.0))
    assert w["render_fps"]["p50"] == 14.5 and w["render_fps"]["max"] == 19.0 and w["ack_latency_ms"]["p95"] == 29.0
    ov = SK.overall([w], per_s, [10, 20, 30], [5, 6], [(0, dict(total_mb=100, main_mb=60, children_mb=40)), (60, dict(total_mb=106, main_mb=60, children_mb=46))],
                    dict(disconnects=0))
    assert abs(ov["rss_total_mb"]["slope_mb_per_min"] - 6.0) < 1e-9 and abs(ov["rss_main_mb"]["slope_mb_per_min"]) < 1e-9
    md = SK.summary_md(ov, [w])
    assert "slope MB/min" in md and "render_fps" in md


def test_soak_proc_helpers():
    import os
    assert SK.read_rss_kb(os.getpid()) > 0
    r = SK.rss_sample(os.getpid())
    assert r["total_mb"] >= r["main_mb"] > 0
    assert SK.rss_sample(2 ** 22 + 12345) is None
