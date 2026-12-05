"""The default base route has one collision rule: the WHOLE-route check (base_route.check, run through closed_chain.first_passing_route).
base_route.default_route_form only applies the route ranges and the caller's skip list; it never sweeps.  Stubs only, no sim."""
import math
import types

import pytest

from world_model.v2.backends import base_route as BR
from world_model.v2.core.types import PlanRefused
from world_model.v2.planners import closed_chain as CC


def _stub_backend():
    def sweep(*a, **k):
        raise AssertionError("default_route_form must not sweep")
    return types.SimpleNamespace(start_pose=lambda w: (0.0, 0.0, 0.0), required_end_pose=lambda w, off=(0.0, 0.0): (-1.7, -0.3, math.pi),
                                 goal=lambda w: dict(retreat_m=0.5), sweep=sweep, CLEARANCE_MIN=0.005)


def test_default_route_form_does_not_sweep():
    form, route, info = BR.default_route_form(object(), world="w", backend=_stub_backend())
    assert form in ("retreat", "retreat_long") and route
    assert info["required_end_pose"] == [-1.7, -0.3, math.pi]


def test_default_route_form_refuses_when_every_form_is_skipped():
    be = _stub_backend()
    forms = [f for f, _ in BR.route_forms(be.start_pose("w"), be.required_end_pose("w"), 0.5)]
    with pytest.raises(PlanRefused) as e:
        BR.default_route_form(object(), world="w", backend=be, skip=tuple(forms))
    assert e.value.info.get("reason") == "base_route_form"
    assert all(f"{f}: refused by the whole-route check" in str(e.value) for f in forms)


FORMS = ("retreat", "retreat_long")


@pytest.fixture
def stub_forms(monkeypatch):
    seen = []

    def dwf(task, world, backend=None, skip_forms=(), lift_extra_m=0.0, standoff_m=0.0):
        seen.append(lift_extra_m)
        for f in FORMS:
            if f not in skip_forms:
                return f, ("wp", f)
        raise PlanRefused("no form left", reason="base_route_form")
    monkeypatch.setattr(CC, "default_waypoint_form", dwf)
    return seen


def test_sweep_refusal_skips_to_next_form(stub_forms):
    def try_plan(form, wp):
        if form == "retreat":
            raise PlanRefused("collides", reason="base_sweep")
    assert CC.first_passing_route("t", "w", try_plan, lift_extra_m=0.02) == ("retreat_long", ("wp", "retreat_long"))
    assert stub_forms == [0.02, 0.02]                                   # the lift the check sees = the caller's lift


def test_other_refusal_is_raised(stub_forms):
    def try_plan(form, wp):
        raise PlanRefused("joint limit", reason="joint_limit")
    with pytest.raises(PlanRefused) as e:
        CC.first_passing_route("t", "w", try_plan)
    assert e.value.info.get("reason") == "joint_limit"


def test_all_forms_collide(stub_forms):
    def try_plan(form, wp):
        raise PlanRefused(f"{form} collides", reason="base_sweep")
    with pytest.raises(PlanRefused) as e:
        CC.first_passing_route("t", "w", try_plan)
    assert e.value.info.get("reason") == "base_route_form"
    assert "retreat collides" in str(e.value) and "retreat_long collides" in str(e.value)


def test_standoff_moves_the_route_end_back_along_its_heading():
    """USER 2026-12-04 ("go with 1 and 2"): stand-off s = the route ends s back along the required end heading."""
    form, route, info = BR.default_route_form(object(), world="w", backend=_stub_backend(), standoff_m=0.1)
    assert info["required_end_pose"] == pytest.approx([-1.6, -0.3, math.pi]) and info["standoff_m"] == 0.1
    assert BR.route_end((0.0, 0.0, 0.0), BR.normalize_route(route))[:2] == pytest.approx((-1.6, -0.3), abs=1e-6)


@pytest.fixture
def insert_task(monkeypatch):
    """search_default on an insert task (insert_m > 0); first_passing_route stubbed: `refuse(lift, standoff)` -> a reason or None (passes)."""
    calls = []
    state = dict(refuse=lambda dl, so: None)
    monkeypatch.setattr(CC.TK, "task", lambda name: types.SimpleNamespace(insert_m=0.3))

    def fpr(task, world, try_plan, backend=None, lift_extra_m=0.0, standoff_m=0.0):
        calls.append((round(lift_extra_m, 6), round(standoff_m, 6)))
        r = state["refuse"](round(lift_extra_m, 6), round(standoff_m, 6))
        if r:
            raise PlanRefused(f"stub {r}", reason=r)
        return "retreat", ("wp", lift_extra_m, standoff_m)
    monkeypatch.setattr(CC, "first_passing_route", fpr)
    return calls, state


def test_search_order_is_lift_outer_standoff_inner_smallest_first(insert_task):
    calls, state = insert_task
    state["refuse"] = lambda dl, so: None if (dl, so) == (0.04, 0.03) else "base_route_form"
    assert CC.search_default("box_bookcase", "w", None) == ("retreat", ("wp", 0.04, 0.03))
    assert calls == [(dl, so) for dl in (0.0, 0.01, 0.02, 0.03, 0.04) for so in CC.STANDOFF_SEARCH_M]


def test_search_adds_the_callers_lift(insert_task):
    calls, state = insert_task
    state["refuse"] = lambda dl, so: None if so == 0.02 else "base_route_form"
    CC.search_default("box_bookcase", "w", None, lift_extra_m=0.02)
    assert calls == [(0.02, 0.0), (0.02, 0.01), (0.02, 0.02)]


def test_reach_refusal_skips_the_larger_standoffs_of_that_lift(insert_task):
    calls, state = insert_task
    state["refuse"] = lambda dl, so: ("no in-limit solution at the sample" if so >= 0.02 else "base_route_form") if dl < 0.02 else None
    assert CC.search_default("box_bookcase", "w", None)[1] == ("wp", 0.02, 0.0)
    assert calls == [(0.0, 0.0), (0.0, 0.01), (0.0, 0.02), (0.01, 0.0), (0.01, 0.01), (0.01, 0.02), (0.02, 0.0)]


def test_reach_refusal_at_standoff_zero_ends_the_search(insert_task):
    calls, state = insert_task
    state["refuse"] = lambda dl, so: "base_route_form" if dl < 0.03 else "unreachable"
    with pytest.raises(PlanRefused) as e:
        CC.search_default("box_bookcase", "w", None)
    assert e.value.info.get("reason") == "base_route_form"
    assert calls[-1] == (0.03, 0.0) and len(calls) == 3 * len(CC.STANDOFF_SEARCH_M) + 1
    assert "lift +3 cm / stand-off 0 cm: unreachable" in str(e.value)


def test_nothing_passes_refuses_naming_every_pair(insert_task):
    calls, state = insert_task
    state["refuse"] = lambda dl, so: "base_route_form"
    with pytest.raises(PlanRefused) as e:
        CC.search_default("box_bookcase", "w", None)
    assert e.value.info.get("reason") == "base_route_form"
    assert len(calls) == len(CC.LIFT_SEARCH_M) * len(CC.STANDOFF_SEARCH_M) == len(e.value.info["searched"])


def test_first_pair_refusal_other_than_the_route_is_raised(insert_task):
    calls, state = insert_task
    state["refuse"] = lambda dl, so: "grasp_unreachable"
    with pytest.raises(PlanRefused) as e:
        CC.search_default("box_bookcase", "w", None)
    assert e.value.info.get("reason") == "grasp_unreachable" and calls == [(0.0, 0.0)]


def test_other_refusal_later_in_the_search_is_raised(insert_task):
    calls, state = insert_task
    state["refuse"] = lambda dl, so: "base_route_form" if (dl, so) == (0.0, 0.0) else "joint_limit"
    with pytest.raises(PlanRefused) as e:
        CC.search_default("box_bookcase", "w", None)
    assert e.value.info.get("reason") == "joint_limit" and calls == [(0.0, 0.0), (0.0, 0.01)]


def test_task_without_insert_takes_no_search(monkeypatch):
    calls = []
    monkeypatch.setattr(CC.TK, "task", lambda name: types.SimpleNamespace(insert_m=0.0))
    monkeypatch.setattr(CC, "first_passing_route", lambda task, world, try_plan, backend=None, lift_extra_m=0.0, standoff_m=0.0: calls.append((lift_extra_m, standoff_m)) or ("f", "wp"))
    assert CC.search_default("tray6_behind", "w", None, lift_extra_m=0.02) == ("f", "wp")
    assert calls == [(0.02, 0.0)]
