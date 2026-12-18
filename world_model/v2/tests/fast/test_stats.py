"""stats() counts what it drops."""
from world_model.v2.core.stats import stats


def test_stats_counts_dropped():
    s = stats([1, 2, float("inf"), float("nan")])
    assert s["n"] == 2 and s["n_total"] == 4 and s["n_nonfinite"] == 2 and s["max"] == 2.0
    e = stats([None])
    assert e["n"] == 0 and e["n_total"] == 1 and e["n_nonfinite"] == 1 and e["max"] is None
