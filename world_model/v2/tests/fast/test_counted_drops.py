"""a dropped sample is never silent: errored world trials, skipped worlds, refused / errored drives are COUNTED and make the row / key not ok.  Synthetic inputs; no MuJoCo episode."""
from types import SimpleNamespace

import pytest

from world_model.v2.backends import rule1_contents as RC
from world_model.v2.checks import dynamic as DY
from world_model.v2.runs import end_error_card as E


def _rec(i, bad=0):
    return dict(tag=str(i), segments=[dict(seg="lift", nominal=dict(viol=None), family={0.0: dict(n=3, n_bad=bad, first_bad=None)})])


def test_family_row_counts_and_n_min():
    r = DY.family_row([_rec(i) for i in range(4)], "lift", (0.0,))
    assert r.ok and r.guarantee == "sampled" and r.worst["n_total"] == 4 and r.worst["n_used"] == 4 and r.worst["n_error"] == 0
    r = DY.family_row([_rec(i) for i in range(4)], "lift", (0.0,), n_min=5)                  # below n_min: not ok, why says so
    assert not r.ok and "n_min 5" in r.why and r.worst["n_used"] == 4
    r = DY.family_row([_rec(i) for i in range(4)], "lift", (0.0,), n_requested=6)             # default n_min = the worlds requested
    assert not r.ok and r.worst["n_total"] == 6 and r.assumptions["n_min"] == 6
    r = DY.family_row([_rec(0), _rec(1), dict(tag="x", error="boom", segments=[])], "lift", (0.0,), n_min=2)
    assert not r.ok and r.worst["n_error"] == 1 and "1 of 3" in r.why
    r = DY.family_row([_rec(0), _rec(1)], "lift", (0.0,), n_requested=3, n_skipped=1, n_min=2)
    assert not r.ok and r.worst["n_skipped"] == 1 and "never built" in r.why
    r = DY.family_row([_rec(0), dict(tag="x", refused=True, segments=[])], "lift", (0.0,))
    assert not r.ok and r.worst["n_refused"] == 1


def _ctx(n_sampled, errors=(), skip=()):
    c = object.__new__(RC.Ctx)
    c.task, c.td, c.em, c._recs, c.n_sampled, c.procs = "box", SimpleNamespace(base=False, n_cups=0), 0.25, {}, n_sampled, 1
    c._world_total = lambda w: (99.0 if w in skip else 1.0)          # a world outside the hull is rejected on every attempt
    return c


def test_rule1_sampled_row_counts_errors_and_skips(monkeypatch):
    calls = []

    def trial(job):
        i = job[2]
        calls.append(i)
        return job[0], tuple(job[1]), (dict(tag=str(i), error="boom", segments=[]) if i == 1 else _rec(i))
    monkeypatch.setattr(RC, "_hull", lambda th: (0.5, 2.0))
    monkeypatch.setattr(RC, "total_to_cell", lambda task, lo, hi: (lo, hi))
    monkeypatch.setattr(RC.CC.C, "carry_physics", lambda: dict(fric_comp=False, weld_solref=None))
    monkeypatch.setattr(RC.CC, "sample_world", lambda task, cell, rng: 1.0)
    monkeypatch.setattr(RC.CC, "_trial", trial)
    plan = SimpleNamespace(kind="stop_back")
    r = RC.Ctx.sampled_row(_ctx(3), SimpleNamespace(a=0.5), "lift", None, plan)
    assert not r.ok and r.worst["n_error"] == 1 and r.worst["n_used"] == 2 and r.worst["n_total"] == 3 and "errored" in r.why
    assert r.assumptions["n_error"] == 1 and r.assumptions["n_skipped"] == 0
    # a world that never lands in the hull is a counted skip
    monkeypatch.setattr(RC.CC, "_trial", lambda job: (job[0], tuple(job[1]), _rec(job[2])))
    ctx = _ctx(2)
    ctx._world_total = lambda w: 99.0
    r = RC.Ctx.sampled_row(ctx, SimpleNamespace(a=0.5), "lift", None, plan)
    assert not r.ok and r.worst["n_skipped"] == 2 and r.worst["n_total"] == 2
    # clean case still passes
    r = RC.Ctx.sampled_row(_ctx(3), SimpleNamespace(a=0.5), "lift", None, plan)
    assert r.ok and r.worst["n_used"] == 3 and r.worst["n_error"] == 0


def test_end_card_aggregate_error_invalidates_key():
    L = (("line", 0.5),)
    mk = lambda st, fam="C": dict(job_id=f"{fam}-{st}", family=fam, world=5, cell=[0, 0, 0], route=[list(s) for s in L], arms="tucked", base_cmd=0.25, status=st,
                                  **(dict(err=dict(dx_m=0.001, dy_m=0.0, dyaw_deg=0.0, along_m=0.001, lat_m=0.0), U_kinds=[], a_lin_route=0.3, alpha_route=0.4, tilt_max_deg=0.1, wheels_off_max=0, stops=[]) if st == "ok" else {}))
    end, unl = E.aggregate([mk("ok"), mk("ok", "G")])
    k = end["per"]["tucked/0.25"]
    assert k["valid"] and k["counts"] == dict(n_total=2, n_error=0, n_refused=0)
    for bad in ("error", "sweep_refused", "approach_refused", "range_refused"):
        end, unl = E.aggregate([mk("ok"), mk("ok", "G"), mk(bad, "R")])
        k = end["per"]["tucked/0.25"]
        assert not k["valid"] and k["n"] == 2 and "box" in k                                  # margins stay reported
        assert k["counts"]["n_total"] == 3 and k["counts"]["n_error"] + k["counts"]["n_refused"] == 1
        assert end["n_valid_keys"] == 0 and "box" not in end
        assert unl["arms"]["tucked"]["per_cmd"]["0.25"]["valid"] is False


def test_card_readers_refuse_invalid_keys(tmp_path):
    """an end-error card key marked valid=False (errored / refused drives) is missing to its readers, never a margin."""
    import json
    from world_model.v2.backends import base_route as BR
    from world_model.v2.backends import base_tip_model as BTM
    BR._read_card.cache_clear() if hasattr(BR._read_card, "cache_clear") else None
    good = dict(path_dev=dict(dev_max_m=0.01, n=5), covered=dict(n_segments_max=4, line_m_max=1.0, turn_deg_max=90.0))
    card = tmp_path / "CARD_end_error.json"
    card.write_text(json.dumps(dict(per={"free/0.25": good, "pregrasp/0.25": dict(good, valid=False, counts=dict(n_total=3, n_error=1, n_refused=0))})))
    m_ok, _, _ = BR.pre_tracking_margin("free", 0.25, card_path=card)
    m_bad, why, _ = BR.pre_tracking_margin("pregrasp", 0.25, card_path=card)
    assert m_ok is not None and m_bad is None and why.startswith("missing_card") and "not valid" in why
    un = tmp_path / "unloaded.json"
    e = dict(a_lin=0.5, alpha=1.0, n=3, n_stops=0)
    un.write_text(json.dumps(dict(arms=dict(tucked=dict(per_cmd={"0.25": e}), pregrasp=dict(per_cmd={"0.25": dict(e, valid=False)})))))
    assert BTM.accels_unloaded(0.25, "tucked", path=str(un)) is not None
    assert BTM.accels_unloaded(0.25, "pregrasp", path=str(un)) is None
