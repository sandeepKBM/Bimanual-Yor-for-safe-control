"""tests/fast/test_hpp_compile.py -- USER 2026-12-09 "HPP only" (H1.2): the set-mode compile plans with HPP and keeps the refusal's name.  No HPP env, no sim: planners and the grounder are stubs."""
import types

import pytest

from world_model.v2.core.types import PlanRefused
from world_model.v2.proposer import compile as PC
from world_model.v2.proposer import schema as S
from world_model.v2.runs.carry import geom_loop as GL


class _SetWorld:                       # duck type of backends/geom_world.GeomWorld (proposer.prompt.is_set_world)
    def set_key_data(self):
        return {}


def _cp():
    return PC.CompiledPlan("box_stand", wp=types.SimpleNamespace(grasp=(), names=()), steps=[], fallback=(), belief={}, goal=dict(end_xy=[0.0, 0.0]))


GOAL = types.SimpleNamespace(provenance=dict(candidate=dict(id="c0"), candidate_miss_m=0.0))


@pytest.fixture
def stubs(monkeypatch):
    from world_model.v2.backends import geom_world as GW
    monkeypatch.setattr(PC, "goal_spec_of_plan", lambda cp, gw: GOAL)
    monkeypatch.setattr(GW, "point_world", lambda gw: "POINT")
    monkeypatch.setattr(GW, "grown_scene_world", lambda gw: "GROWN")      # the set's grown sim world the plan measures in (build_hpp passes it in the planner opts as clearance_world)
    monkeypatch.setattr(GW, "load_margin", lambda gw: 0.0125)               # the crate pose spread (opts load_margin_m); no map-error scalar


def _plan_with(monkeypatch, fn):
    from world_model.v2.planners import select as SEL
    monkeypatch.setattr(SEL, "plan_with", fn)


def test_set_mode_refusal_keeps_the_hpp_name(monkeypatch, stubs):
    ref = dict(planner="hpp", stage="plan", reason="hpp: no_path in P2: x", info=dict(reason="hpp_no_path", part="P2"))
    _plan_with(monkeypatch, lambda *a, **k: (_ for _ in ()).throw(PlanRefused("no planner", reason="no_planner", refusals=[ref])))
    with pytest.raises(S.PlanRejected) as ei:
        PC.build_geometry(_cp(), _SetWorld())
    assert ei.value.stage == "planner" and "reason=hpp_no_path" in ei.value.reasons and "part=P2" in ei.value.reasons
    assert GL._planner_reason(ei.value.reasons) == "hpp_no_path"


def test_capability_refusal_is_named_by_its_stage(monkeypatch, stubs):
    ref = dict(planner="hpp", stage="capability", reason="hpp: needs exactly one on / in goal", info={})
    _plan_with(monkeypatch, lambda *a, **k: (_ for _ in ()).throw(PlanRefused("no planner", reason="no_planner", refusals=[ref])))
    with pytest.raises(S.PlanRejected) as ei:
        PC.build_geometry(_cp(), _SetWorld())
    assert "reason=capability" in ei.value.reasons


@pytest.mark.parametrize("exc, name", [(ValueError("grasp mode needs the truth backend and start_arms"), "hpp_unsupported_scene"), (KeyError("tray_floor"), "hpp_unsupported_scene"),
                                      (RuntimeError("hpp env unavailable: no interpreter"), "hpp_error")])
def test_a_build_exception_is_a_named_refusal(monkeypatch, stubs, exc, name):
    _plan_with(monkeypatch, lambda *a, **k: (_ for _ in ()).throw(exc))
    with pytest.raises(S.PlanRejected) as ei:
        PC.build_geometry(_cp(), _SetWorld())
    assert f"reason={name}" in ei.value.reasons


def test_an_unrelated_runtime_error_is_not_swallowed(monkeypatch, stubs):
    _plan_with(monkeypatch, lambda *a, **k: (_ for _ in ()).throw(RuntimeError("something else")))
    with pytest.raises(RuntimeError, match="something else"):
        PC.build_geometry(_cp(), _SetWorld())


def test_set_mode_success_sets_cp_hpp(monkeypatch, stubs):
    from world_model.v2.core import base_box as BX
    plan = types.SimpleNamespace(provenance=dict(problem="/x/problem.json", a_plan=1.0, meta=dict(key="k0", cached=True, total_s=0.1)))
    seen = {}
    _plan_with(monkeypatch, lambda task, goals, opts=None, **k: (seen.update(task=task, goals=goals, opts=opts), (plan, dict(used="hpp")))[1])
    from world_model.v2.planners import hpp_planner as HPL
    monkeypatch.setattr(HPL, "run", lambda pj: dict(P1="parts"))
    cp = PC.build_geometry(_cp(), _SetWorld(), hpp=dict(out_dir="/o"), cmd=None)
    assert seen["task"] == "box_stand" and seen["goals"] == [GOAL] and seen["opts"]["cmd"] == BX.ROUTE_CMD and seen["opts"]["world"] == "POINT" and seen["opts"]["out_dir"] == "/o"
    assert cp.hpp["plan"] is plan and cp.hpp["parts"] == dict(P1="parts") and cp.planner["planner"] == "hpp" and cp.planner["key"] == "k0"
