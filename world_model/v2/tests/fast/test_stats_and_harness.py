"""stats() counts what it drops; the eval harness resolves planner None to config().planner and labels refusals by their rows."""
from world_model.v2.core.stats import stats
from world_model.v2.core.config import config
from world_model.v2.runs.eval import harness as H


def test_stats_counts_dropped():
    s = stats([1, 2, float("inf"), float("nan")])
    assert s["n"] == 2 and s["n_total"] == 4 and s["n_nonfinite"] == 2 and s["max"] == 2.0
    e = stats([None])
    assert e["n"] == 0 and e["n_total"] == 1 and e["n_nonfinite"] == 1 and e["max"] is None


def test_planner_none_resolves_to_config():
    assert H.EvalSpec().planner is None
    assert H.resolve_planner(None) == config().planner
    assert H.resolve_planner("scripted") == "scripted"


def test_refusal_guarantee():
    assert H.refusal_guarantee(dict(rows={})) == "none"
    assert H.refusal_guarantee(dict(rows={"a": {"r": dict(guarantee="proof under MODEL x")}})) == "proof"
    assert H.refusal_guarantee(dict(rows={"a": {"r": dict(guarantee="sampled")}})) == "sampled"
