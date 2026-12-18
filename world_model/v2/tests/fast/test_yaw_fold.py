"""A yaw reading is known modulo YAW_PERIOD (the noise study folds the yaw error AND the truth mod 90 deg into [-pi/4, pi/4)); its interval must cover the folded truth.

Before: Reading.interval was the linear [v - e, v + e] and missed the truth when it crossed the fold (pot clean w23: v = -0.755, truth 0.043, e = 0.773).
Replay: the raw records of the scene noise study (geom_noise_scenes_2026-12-07), the same error tables the loop reads; no new bound: err is the table's, only the interval's wrap changes.
"""
import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import pytest

from world_model.v2.core import geometry as G
from world_model.v2.core import results as R

P = G.YAW_PERIOD
STUDY = Path(R.GEOM_NOISE_SCENES)


def test_the_period_is_the_studys_fold():
    assert P == pytest.approx(math.pi / 2)


def test_a_crossing_reading_covers_the_whole_period():
    r = G.Reading("t", -0.755, 0.773, "sampled", "TEST", fold=P)
    iv = r.interval
    assert (iv.lo, iv.hi) == pytest.approx((-math.pi / 4, math.pi / 4)) and iv.lo <= 0.043 <= iv.hi          # the pot clean w23 truth
    assert G.Reading("t", -0.755, 0.773, "sampled", "TEST").interval.hi < 0.043                             # unfolded: the old linear interval misses it


def test_a_reading_that_stays_inside_is_unchanged():
    r = G.Reading("t", 0.1, 0.2, "sampled", "TEST", fold=P)
    assert (r.interval.lo, r.interval.hi) == pytest.approx((-0.1, 0.3))
    r0 = G.Reading("t", 0.1, 0.2, "sampled", "TEST")
    assert (r0.interval.lo, r0.interval.hi) == (r.interval.lo, r.interval.hi)


def test_error_of_half_a_period_or_more_covers_everything_and_the_value_is_read_modulo():
    assert G.Reading("t", 0.0, P / 2, "sampled", "TEST", fold=P).interval.hi == pytest.approx(math.pi / 4)
    big = G.Reading("t", 0.0, 1.0, "sampled", "TEST", fold=P).interval
    assert (big.lo, big.hi) == pytest.approx((-math.pi / 4, math.pi / 4))
    r = G.Reading("t", 0.1 + P, 0.05, "sampled", "TEST", fold=P)                                             # 0.1 + 90 deg is the same yaw as 0.1
    assert (r.interval.lo, r.interval.hi) == pytest.approx((0.05, 0.15))


def test_json_roundtrip_and_old_records():
    r = G.Reading("t", -0.7, 0.2, "sampled", "TEST", fold=P)
    assert G.Reading.from_json(r.to_json()).fold == P and G.Reading.from_json(r.to_json()).interval.hi == r.interval.hi
    inside = G.Reading("t", 0.1, 0.2, "sampled", "TEST", fold=P)
    assert "fold" not in inside.to_json() and G.Reading.from_json(inside.to_json()).interval == inside.interval          # no crossing: the record is the old one and means the same interval
    old = G.Reading("t", 0.1, 0.2, "sampled", "TEST").to_json()
    assert "fold" not in old and G.Reading.from_json(old).fold is None
    with pytest.raises(ValueError):
        G.Reading("t", 0.0, 0.1, "sampled", "TEST", fold=0.0)


def test_a_set_with_a_wide_yaw_goes_through_the_consumers():
    """the set's yaw interval is the whole period: members() corners, hull_box / inner_box and the point world take it without error."""
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.tests.fast.test_geom_loop_refusals import _gw_box
    gw = _gw_box((0.232, 0.004))
    e = gw.gs.entities["crate"]
    e.fields["yaw"] = G.Field()
    gw.gs.add_reading("crate", "yaw", G.Reading("t", -0.755, 0.773, "sampled", "TEST", fold=P))
    assert GW.field_bounds(gw, "crate")["yaw"] == pytest.approx((-math.pi / 4, math.pi / 4))
    ms = GW.members(gw)
    assert {round(m.obj_yaw, 6) for m in ms} >= {round(math.pi / 4, 6), round(-math.pi / 4, 6)}
    hb = GW.hull_box(gw, "crate")
    assert hb["yaw"] == pytest.approx(0.0, abs=1e-12) and min(hb["half"]) > 0
    assert GW.inner_box(gw, "crate")["yaw_halfwidth"] == pytest.approx(math.pi / 4)
    assert GW.point_world(gw).obj_yaw == pytest.approx(0.0, abs=1e-12) and GW.load_margin(gw) > 0


@pytest.mark.skipif(not (STUDY / "runs").is_dir(), reason="scene noise study records not found")
def test_replay_of_the_study_records_no_yaw_truth_outside_the_interval():
    from world_model.v2.backends import geom_probe_run as GPR
    from world_model.v2.runs.carry import geom_loop as GL
    from world_model.v2.core import tasks as TK
    recs = [json.load(open(p)) for p in sorted(glob.glob(str(STUDY / "runs" / "*.json")))]
    recs = [r for r in recs if r["task"] in TK.TASKS]                 # the stored study also holds records of tasks that no longer exist
    tabs = {}
    for nz in ("clean", "zed2i_lab"):
        for task in sorted({r["task"] for r in recs}):
            kind = GPR.scene_kind(task)
            errs, ns = GPR.err_table_from_study(GL.err_table_path(nz, kind))
            tabs[(nz, task)] = GPR.scene_tables(errs, ns, kind)
    n = defaultdict(int)
    out_linear, out_fold = defaultdict(int), defaultdict(int)
    for r in recs:
        errs, ns = tabs[(r["noise"], r["task"])]
        for e, fl in r["entities"].items():
            rec = fl.get("yaw")
            tab = errs.get(e, {})
            if rec is None or "yaw" not in tab:
                continue
            key = (r["noise"], r["kind"])
            n[key] += 1
            lin = G.Reading("x", rec["value"], tab["yaw"], "sampled", "x")
            fold = GPR.scene_reading("yaw", rec["value"], tab["yaw"], "x", None, "x")
            assert fold.fold == P
            out_linear[key] += not (lin.interval.lo - 1e-9 <= rec["truth"] <= lin.interval.hi + 1e-9)
            out_fold[key] += not (fold.interval.lo - 1e-9 <= rec["truth"] <= fold.interval.hi + 1e-9)
    print("\nyaw truth outside the reading interval (linear -> folded), by (noise, kind), n yaw readings:", {k: (out_linear[k], out_fold[k], n[k]) for k in sorted(n)})
    assert sum(n.values()) > 500 and sum(out_linear.values()) > 0                  # 736 yaw readings of the remaining study tasks (pot)
    assert sum(out_fold.values()) == 0, dict(out_fold)
