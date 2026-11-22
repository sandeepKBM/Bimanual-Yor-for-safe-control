"""K8 gate (owner-written, 11-16): Rule 3 runtime cover lookup (stack/checks/cover.py).  SIMULATION ONLY (pure).

  narrowing  any subset of the admitted recovery's verified set keeps it ("continue"), at every branch time it is listed
  switch     a set outside it but inside another listed recovery's set -> "switch" to that one
  fallback   outside every listed set -> "fallback"; recovery named only if fallback_ok_on contains the set (D1 recorded, not required)
  time       the lookup uses the latest table time <= t, never a later one
"""
from __future__ import annotations

import numpy as np

from world_model.v2.checks import theta as TH
from world_model.v2.stack.checks import cover as COV


def box(lo, hi):
    return TH.ThetaSet.box(m=(lo, hi))


def _adm():
    A, B = box(1.0, 2.0), box(1.5, 3.0)
    table = {0.0: [("A", A), ("B", B)], 0.25: [("B", B)], 0.5: [("A", A), ("B", B)]}
    return TH.Admission(0, "A", A, table, box(0.0, 1.2), [], [])


def test_narrowing_keeps_current_recovery():
    adm, rng = _adm(), np.random.default_rng(41)
    for _ in range(300):
        a, b = np.sort(rng.uniform(1.0, 2.0, 2))
        for t in (0.0, 0.1, 0.5, 0.9):
            d = COV.cover(box(float(a), float(b)), adm, t)
            assert d.action == "continue" and d.recovery == "A", (a, b, t, d)


def test_switch_fallback_and_time():
    adm = _adm()
    d = COV.cover(box(2.2, 2.8), adm, 0.6)
    assert d.action == "switch" and d.recovery == "B"
    d = COV.cover(box(1.6, 1.9), adm, 0.3)                    # in A and B; at 0.25 only B is listed: B's set contains it -> switch, not continue
    assert d.action == "switch" and d.recovery == "B"
    d = COV.cover(box(0.5, 0.9), adm, 0.6)                    # outside A and B, inside fallback_ok_on
    assert d.action == "fallback" and d.recovery is not None
    d = COV.cover(box(3.5, 4.0), adm, 0.6)                    # outside everything, fallback not certified there
    assert d.action == "fallback" and d.recovery is None and "not certified" in d.why
    assert COV.cover(box(1.6, 1.9), adm, 0.2499).action == "continue"   # latest time <= t is 0.0, not 0.25


def test_timing_fields():
    adm, rng = _adm(), np.random.default_rng(42)
    th = [box(*sorted(map(float, rng.uniform(0, 4, 2)))) for _ in range(200)]
    tm = COV.cover_timing(adm, th)
    assert tm["n"] == 200 and tm["p50"] <= tm["p95"] <= tm["max"]
    assert COV.cover(box(1.2, 1.8), adm, 0.3).action == "fallback"     # at 0.25 only B (from 1.5) is listed: not covered


# ---------------------------------------------------------------- owner gate 11-17: Rule 3 fails closed (USER 11-17 "each rule proper handling")
def _empty():
    return box(1.0, 2.0).intersect(box(3.0, 4.0)) if hasattr(TH.ThetaSet, "intersect") else box(2.0, 1.0)


def test_empty_theta_new_fails_closed():
    adm = _adm()
    e = _empty()
    assert e.is_empty()
    for t in (0.0, 0.3, 0.6):
        d = COV.cover(e, adm, t)
        assert d.action == "fallback" and d.recovery is None and d.certified is False, d
    assert COV.cover(None, adm, 0.3).action == "fallback"


def test_field_mismatch_fails_closed():
    d = COV.cover(TH.ThetaSet.box(other=(0.0, 1.0)), _adm(), 0.6)
    assert d.action == "fallback" and d.recovery is None and d.certified is False and "field mismatch" in d.why


def test_every_uncovered_answer_is_uncertified():
    adm, rng = _adm(), np.random.default_rng(1117)
    for _ in range(300):
        a, b = np.sort(rng.uniform(-1.0, 5.0, 2))
        d = COV.cover(box(float(a), float(b)), adm, float(rng.uniform(0.0, 0.9)))
        assert (d.recovery is None) == (d.certified is False), d
        assert d.action in ("continue", "switch", "fallback")


# ---------------------------------------------------------------- D1 look-ahead (11-20)
def test_lookahead_all_times():
    adm = _adm()
    # box(1.2, 1.8): covered by A at t = 0 and t = 0.5, NOT at t = 0.25 (only B from 1.5 is listed there, fallback_ok_on is [0, 1.2]).  cover() at one time misses it.
    th = box(1.2, 1.8)
    assert COV.cover(th, adm, 0.0).action == "continue" and COV.cover(th, adm, 0.5).action == "continue"
    la = COV.lookahead(th, {2: adm}, 0)
    assert la == [dict(step=2, t=0.25, status="uncovered", recovery=None, why=la[0]["why"])]
    # inside A everywhere, but only B is listed at 0.25 -> "switch" at the first such time
    la = COV.lookahead(box(1.6, 1.9), {1: adm, 3: adm}, 0)
    assert [(x["step"], x["status"], x["t"], x["recovery"]) for x in la] == [(1, "switch", 0.25, "B"), (3, "switch", 0.25, "B")]
    adm_ok = TH.Admission(0, "A", box(1.0, 2.0), {0.0: [("A", box(1.0, 2.0))], 0.4: [("A", box(1.0, 2.0))]}, None, [], [])
    assert COV.lookahead(box(1.2, 1.8), [adm_ok], 0)[0]["status"] == "ok"
    # from_step excludes earlier steps; an empty theta_new is uncovered (fail closed)
    assert [x["step"] for x in COV.lookahead(box(1.2, 1.8), {0: adm, 1: adm, 2: adm}, 2)] == [2]
    assert COV.lookahead(_empty(), {0: adm_ok}, 0)[0]["status"] == "uncovered"


def test_lookahead_no_table():
    adm = _adm()
    la = COV.lookahead(box(1.2, 1.8), {1: None, 2: adm, 3: TH.Admission(3, "A", box(1.0, 2.0), {}, None, [], [])}, 1)
    assert [(x["step"], x["status"]) for x in la] == [(1, "no_table"), (2, "uncovered"), (3, "no_table")]
    assert la[0]["t"] is None and la[0]["recovery"] is None
