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
    assert H.resolve_planner("hpp") == "hpp" == config().planner
    import pytest
    with pytest.raises(ValueError, match="3815f52"):                   # USER 2026-12-09 "HPP only": a retired planner names the commit that last ran it
        H.resolve_planner("scripted")


def test_refusal_guarantee():
    assert H.refusal_guarantee(dict(rows={})) == "none"
    assert H.refusal_guarantee(dict(rows={"a": {"r": dict(guarantee="proof under MODEL x")}})) == "proof"
    assert H.refusal_guarantee(dict(rows={"a": {"r": dict(guarantee="sampled")}})) == "sampled"


def test_episode_runs_the_admitted_planner(monkeypatch):
    """fallback audit 2026-12-03 B2: the episode is built with the planner the static admission ran, not the env default."""
    import types
    import pytest
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.carry import carry_cert as CC
    seen = {}

    class _Stop(Exception):
        pass

    def fake_cell(task, cell, world0, planner=None):
        seen["static"] = planner
        return dict(a_admit=0.5, action="admit", u_nom=0.1, contents_m=(0.0, 1.0))

    def fake_ep(*a, **kw):
        seen["episode"] = kw.get("planner")
        raise _Stop

    monkeypatch.setattr(CC, "static_cell", fake_cell)
    monkeypatch.setattr(CR, "CarryEpisode", fake_ep)
    uni = types.SimpleNamespace(name="u", assumptions=lambda: {})
    world = types.SimpleNamespace(theta=dict(task="box", cell=(0, 0)), world_id="w0", seed=0, native=None)
    for pl in ("scripted", "closed_chain"):                                # USER 2026-12-09 "HPP only": a retired planner is refused before the static admission / the episode run
        with pytest.raises(ValueError, match="3815f52"):
            H._contents_job(uni, world, H.EvalSpec(planner=pl))
    assert seen == {}
    for pl in ("hpp",):
        with pytest.raises(_Stop):
            H._contents_job(uni, world, H.EvalSpec(planner=pl))
        assert seen == dict(static=pl, episode=pl)
