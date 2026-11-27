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

    def dwf(task, world, backend=None, skip_forms=(), lift_extra_m=0.0):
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
