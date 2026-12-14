"""backends/grounder.py on a small SYNTHETIC set world (crate on a counter, a goal support, an upper board).  Values are plausible, not any drawn world.
SIMULATION ONLY.  Everything runs the real set backend."""
import dataclasses

import numpy as np
import pytest

from world_model.v2.backends import geom_world as GW
from world_model.v2.backends import grounder as GR
from world_model.v2.core import geometry as G
from world_model.v2.core.types import GoalSpec, PlanRefused, Target

TASK = "box_stand"


def _gs(drop=None, floor_sx=0.30, floor_sy=0.80, crate_sy=0.30):
    g = G.GeometrySet()
    spec = {"crate": ("object", ("carried",), dict(cx=0.40, cy=-0.20, cz=0.915, sx=0.20, sy=crate_sy, sz=0.15, yaw=0.0), dict(cx=0.006, cy=0.005, cz=0.005, sx=0.013, sy=0.010, sz=0.007, yaw=0.027)),
            "counter": ("support", ("start_support",), dict(cx=0.33, cy=-0.22, cz=0.79, sx=0.40, sy=0.40, sz=0.06, yaw=0.0), dict(cx=0.01, cy=0.01, cz=0.003, sx=0.01, sy=0.01, sz=0.003)),
            "counter2": ("support", ("goal_support",), dict(cx=-0.50, cy=0.20, cz=0.80, sx=floor_sx, sy=floor_sy, sz=0.02, yaw=0.1), dict(cx=0.005, cy=0.005, cz=0.003, sx=0.005, sy=0.005, sz=0.003, yaw=0.01)),
            "upper_board": ("obstacle", (), dict(cx=-0.50, cy=0.20, cz=1.10, sx=0.30, sy=0.80, sz=0.02, yaw=0.1), dict(cx=0.005, cy=0.005, cz=0.003, sx=0.005, sy=0.005, sz=0.003, yaw=0.01))}
    for name, (kind, roles, vals, hw) in spec.items():
        g.add_entity(name, kind, roles)
        for f, v in vals.items():
            if drop == (name, f):
                continue
            g.add_reading(name, f, G.Reading("measure_box", v, hw.get(f, 0.0), "sampled", "test fixture", 10))
    return g


@pytest.fixture(scope="module")
def base_world():
    from world_model.v2.backends import contents_specs as CS
    return CS.build_world(TASK)


def _gw(base_world, **kw):
    return GW.GeomWorld(_gs(**kw), TASK, base_world)


@pytest.fixture(scope="module")
def gw(base_world):
    return _gw(base_world)


def test_supports_lists_candidates_with_margins_and_guarantee(gw):
    a = GR.supports(gw)
    assert a["status"] == "ok" and a["guarantee"] == "proof" and a["set_guarantee"] == "sampled" and a["n"] == 2
    ids = {c["id"] for c in a["candidates"]}
    assert ids == {"counter", "counter2"}
    fl = next(c for c in a["candidates"] if c["id"] == "counter2")
    assert fl["fits"] and fl["fit_margin_m"] > 0
    assert "MEASURED" in a["tags"]["set"] and "MODEL" in a["tags"]["geometry"]


def test_supports_reports_the_overhang_of_a_support_narrower_than_the_footprint(base_world):
    fl = {c["id"]: c for c in GR.supports(_gw(base_world, floor_sx=0.15))["candidates"]}["counter2"]      # the floor is narrower than the crate's upper footprint (0.213 m)
    assert not fl["fits"] and fl["fit_margin_m"] < 0 and fl["centre_margin_m"] > 0
    assert fl["overhang_m"][0] == pytest.approx(-fl["fit_margin_m"]) and fl["overhang_m"][1] == 0.0


def test_supports_rejects_a_support_that_cannot_hold_the_centre(base_world):
    a = GR.supports(_gw(base_world, floor_sx=0.02))
    assert {c["id"] for c in a["candidates"]} == {"counter"}
    assert [r["id"] for r in a["rejected"]] == ["counter2"] and "centre" in a["rejected"][0]["reason"]


def test_placements_candidates_ranked_by_margin(gw):
    a = GR.placements(gw, "crate", "counter2")
    assert a["status"] == "ok" and a["guarantee"] == "proof"
    ms = [c["margin_m"] for c in a["candidates"]]
    assert ms == sorted(ms, reverse=True) and all(c["centre_margin_m"] >= 0 for c in a["candidates"]) and [c["rank"] for c in a["candidates"]] == list(range(len(ms)))
    assert a["candidates"][0]["id"] == "counter2#centre"
    c = a["candidates"][0]
    assert c["region"]["lo"][2] == c["region"]["hi"][2] == pytest.approx(c["z"]) and c["region_half_m"] == GR.PLACEMENT_REGION_HALF_M
    assert "USER 2026-12-07" in a["tags"]["region_half"]


def test_placements_empty_region_refuses_with_reason(base_world):
    a = GR.placements(_gw(base_world, floor_sx=0.02), "crate", "counter2")
    assert a["status"] == "limit" and a["candidates"] == [] and "centre" in a["why"]
    roles = dict(carried="crate", goal_support="counter2")
    with pytest.raises(PlanRefused) as e:
        GR.resolve(Target(kind="on", obj="carried", support="goal_support"), roles, _gw(base_world, floor_sx=0.02))
    assert e.value.info["reason"] == "empty_region" and "centre" in str(e.value)


def test_a_crate_wider_than_the_board_is_placed_and_its_overhang_reported(base_world):
    """box_stand: the goal board is 0.30 m wide, the crate up to 0.34 m (34 of the 50 drawn worlds were refused for it on 2026-12-10)."""
    a = GR.placements(_gw(base_world, floor_sx=0.45, floor_sy=0.30, crate_sy=0.33), "crate", "counter2")
    best = a["candidates"][0]
    assert a["status"] == "ok" and best["id"] == "counter2#centre" and best["margin_m"] < 0 < best["centre_margin_m"]
    assert best["overhang_m"][0] == 0.0 and 0.015 < best["overhang_m"][1] < 0.06                # (0.33 - 0.30) / 2 plus the set's widths and the region half-width


def test_the_centre_margin_holds_at_every_corner_of_the_box(base_world):
    """brute force over the corners of the measured box: the margin is never larger than the distance of a member's centre to that member's support edge."""
    import itertools
    import math
    w = _gw(base_world, floor_sx=0.45, floor_sy=0.30, crate_sy=0.33)
    crate, b = GR._crate(w), GW.field_bounds(w, "counter2")
    rh = GR.PLACEMENT_REGION_HALF_M
    for c in GR.placements(w, "crate", "counter2")["candidates"]:
        worst = math.inf
        for cx, cy, yaw, sx, sy in itertools.product(b["cx"], b["cy"], b["yaw"], b["sx"], b["sy"]):
            for gx, gy in itertools.product((-1, 1), (-1, 1)):
                dx = c["centre_xy"][0] + gx * (crate["pos_hw"][0] + rh) - cx
                dy = c["centre_xy"][1] + gy * (crate["pos_hw"][1] + rh) - cy
                u, v = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
                worst = min(worst, sx / 2 - abs(u), sy / 2 - abs(v))
        assert c["centre_margin_m"] <= worst + 1e-9 and worst - c["centre_margin_m"] < 1e-3


def test_support_dest_still_refuses_a_load_whose_centre_of_mass_leaves_the_board():
    from world_model.v2.checks.support import support_row
    from world_model.v2.core import tasks as TK

    class _Contents:
        def __init__(self, y):
            self.y = y

        def pi_vertices(self):
            m = 3.0
            return [np.array([m, 0.0, m * self.y, 0.0])]
    t = TK.TASKS[TASK]
    geo = dict(sup_yaw=0.0, sup_centre=(0.0, 0.0), sup_half=(0.225, 0.15), obj_yaw=0.0, footprint=(0.20, 0.33))
    row = lambda y: support_row(t, (0.0, 0.0), (-0.225, 0.225), (-0.15, 0.15), 0.1, (0.0, 0.0, 0.0), _Contents(y), geo)
    assert row(0.10).ok and not row(0.16).ok            # 0.16 m is inside the 0.33 m crate and past the 0.15 m half board


def test_placements_invalid_ids_do_not_raise(gw):
    assert GR.placements(gw, "crate", "nope")["status"] == "invalid"
    assert GR.placements(gw, "counter", "counter")["status"] == "invalid"


def test_missing_field_is_a_missing_answer_not_an_exception(base_world):
    a = GR.placements(_gw(base_world, drop=("counter2", "sx")), "crate", "counter2")
    assert a["status"] == "missing" and "sx" in a["why"] and a["guarantee"] == "missing"


def test_viewpoints_unbuilt_is_missing_and_resolve_refuses(gw):
    a = GR.viewpoints(gw, "counter2")
    assert a["status"] == "missing" and a["guarantee"] == "missing" and a["candidates"] == []
    with pytest.raises(PlanRefused) as e:
        GR.resolve(Target(kind="observed", entity="goal_support"), dict(goal_support="counter2"), gw)
    assert e.value.info["reason"] == "grounding_missing"


def test_holding_needs_no_grasp_and_grasp_modes_is_not_a_query(gw):
    g = GR.resolve(Target(kind="holding", obj="carried"), dict(carried="crate"), gw)
    assert g.target.kind == "holding" and g.guarantee == "proof" and g.obj_region is None
    assert "grasp_modes" not in GR.QUERIES and GR.answer("grasp_modes", gw, obj="crate")["status"] == "invalid"
    assert "USER 2026-12-07" in GR.TAGS["placement_shift"] and "USER 2026-12-07" in GR.TAGS["region_half"] and "grasp" not in "".join(GR.TAGS)


def test_resolve_on_uses_only_returned_ids(gw):
    roles = dict(carried="crate", goal_support="counter2")
    g = GR.resolve(Target(kind="on", obj="carried", support="goal_support", region="counter2#centre", keep=("level",)), roles, gw)
    assert isinstance(g, GoalSpec) and g.support_id == "counter2" and g.guarantee == "proof" and g.keep == ("level",)
    assert g.obj_region is not None and g.support_top == pytest.approx(0.81, abs=1e-6) and g.provenance["candidate"]["id"] == "counter2#centre"
    assert g.provenance["tags"] and g.provenance["query"] == "placements"
    with pytest.raises(PlanRefused) as e:
        GR.resolve(Target(kind="on", obj="carried", support="goal_support", region="r999"), roles, gw)
    assert e.value.info["reason"] == "unknown_candidate"
    g0 = GR.resolve(Target(kind="on", obj="carried", support="goal_support"), roles, gw)          # no region id: the best-ranked candidate
    assert g0.provenance["candidate"]["rank"] == 0


def test_resolve_trivial_targets_need_no_grounding(gw):
    for t in (Target(kind="released", obj="carried"), Target(kind="hold_still"), Target(kind="back_to", step="s1")):
        g = GR.resolve(t, {}, gw)
        assert g.provenance["grounded_by"] is None and g.obj_region is None


def test_answers_are_reused_not_rerun(gw, monkeypatch):
    roles = dict(carried="crate", goal_support="counter2")
    a = GR.placements(gw, "crate", "counter2")
    monkeypatch.setattr(GR, "placements", lambda *x, **k: pytest.fail("placements re-run although the batch answer was given"))
    g = GR.resolve(Target(kind="on", obj="carried", support="goal_support", region="counter2#-v"), roles, gw, answers={"placements": a})
    assert g.provenance["candidate"]["id"] == "counter2#-v"


def _stub_robot(monkeypatch, end=(-1.75, 0.0, 3.141592653589793)):
    """the robot / scene model calls (a MuJoCo scene of the whole set) are stubbed: the nominal start pose, the pose the goal needs, the scene's retreat."""
    monkeypatch.setattr(GW, "start_pose", lambda w: (0.0, 0.0, 0.0))
    monkeypatch.setattr(GW, "required_end_pose", lambda w, off_xy=(0.0, 0.0): end)
    monkeypatch.setattr(GW, "goal", lambda w: dict(retreat_m=0.5))


def test_regions_goal_support_gives_route_forms_and_a_base_region(gw, monkeypatch):
    _stub_robot(monkeypatch)
    a = GR.regions(gw, "counter2")
    assert a["status"] == "ok" and a["guarantee"] == "sampled" and "USER 2026-11-28" in a["tags"]["base_region"]
    c = a["candidates"][0]
    assert c["id"] == "counter2:retreat" and c["route"] == [["line", -0.5], ["turn", 180.0], ["line", 1.0], ["line", 0.25]] and c["end_miss_m"] < 1e-9
    reg = c["region"]                                       # dx, dy +-0.15 m around the end pose, yaw +-15 deg
    assert reg["lo"][0] == pytest.approx(-1.75 - 0.15) and reg["hi"][1] == pytest.approx(0.15)
    assert reg["yaw"][0] == pytest.approx(3.141592653589793 - 0.2617993877991494) and reg["yaw"][1] == pytest.approx(3.141592653589793 + 0.2617993877991494)


def test_regions_start_and_unreachable(gw, monkeypatch):
    _stub_robot(monkeypatch)
    c = GR.regions(gw, "counter")["candidates"][0]
    assert c["id"] == "counter:start" and c["route"] == [] and c["pose"] == [0.0, 0.0, 0.0]
    monkeypatch.setattr(GR.BR, "check_ranges", lambda route: ["too many segments (stub)"])        # no route form inside the ranges
    a = GR.regions(gw, "counter2")
    assert a["status"] == "limit" and a["candidates"] == [] and a["rejected"]
    with pytest.raises(PlanRefused) as e:
        GR.resolve(Target(kind="base_at", entity="goal_support"), dict(goal_support="counter2"), gw)
    assert e.value.info["reason"] == "empty_region"


def test_resolve_base_at_carries_the_route(gw, monkeypatch):
    _stub_robot(monkeypatch)
    g = GR.resolve(Target(kind="base_at", entity="goal_support"), dict(goal_support="counter2"), gw)
    assert g.base_region is not None and g.provenance["candidate"]["route"][1] == ["turn", 180.0] and g.guarantee == "sampled"
