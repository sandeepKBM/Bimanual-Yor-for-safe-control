"""backends/grounder.py on a small SYNTHETIC set world (crate on a counter, a bookcase floor as goal support, the roof board).  Values are plausible, not any drawn world.
SIMULATION ONLY.  The hold solver is stubbed for grasp_modes (its own tests live with nyu_hold); everything else runs the real set backend."""
import dataclasses

import pytest

from world_model.v2.backends import geom_world as GW
from world_model.v2.backends import grounder as GR
from world_model.v2.core import geometry as G
from world_model.v2.core.types import GoalSpec, PlanRefused, Target

TASK = "box_bookcase"


def _gs(drop=None, floor_sx=0.30):
    g = G.GeometrySet()
    spec = {"crate": ("object", ("carried",), dict(cx=0.40, cy=-0.20, cz=0.915, sx=0.20, sy=0.30, sz=0.15, yaw=0.0), dict(cx=0.006, cy=0.005, cz=0.005, sx=0.013, sy=0.010, sz=0.007, yaw=0.027)),
            "counter": ("support", ("start_support",), dict(cx=0.33, cy=-0.22, cz=0.79, sx=0.40, sy=0.40, sz=0.06, yaw=0.0), dict(cx=0.01, cy=0.01, cz=0.003, sx=0.01, sy=0.01, sz=0.003)),
            "bookcase_l1_floor": ("support", ("goal_support",), dict(cx=-0.50, cy=0.20, cz=0.80, sx=floor_sx, sy=0.80, sz=0.02, yaw=0.1), dict(cx=0.005, cy=0.005, cz=0.003, sx=0.005, sy=0.005, sz=0.003, yaw=0.01)),
            "bookcase_mid": ("obstacle", (), dict(cx=-0.50, cy=0.20, cz=1.10, sx=0.30, sy=0.80, sz=0.02, yaw=0.1), dict(cx=0.005, cy=0.005, cz=0.003, sx=0.005, sy=0.005, sz=0.003, yaw=0.01))}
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
    assert ids == {"counter", "bookcase_l1_floor"}
    fl = next(c for c in a["candidates"] if c["id"] == "bookcase_l1_floor")
    assert fl["fits"] and fl["fit_margin_m"] > 0 and fl["headroom_m"] is not None and fl["headroom_m"] > 0     # roof 0.29 m above the floor, crate 0.157 m high
    assert "MEASURED" in a["tags"]["set"] and "MODEL" in a["tags"]["geometry"]


def test_supports_rejects_a_support_too_small_for_the_footprint(base_world):
    a = GR.supports(_gw(base_world, floor_sx=0.15))            # the floor is narrower than the crate's upper footprint (0.213 m)
    assert {c["id"] for c in a["candidates"]} == {"counter"}
    assert [r["id"] for r in a["rejected"]] == ["bookcase_l1_floor"] and "does not fit" in a["rejected"][0]["reason"]


def test_placements_candidates_ranked_by_margin(gw):
    a = GR.placements(gw, "crate", "bookcase_l1_floor")
    assert a["status"] == "ok" and a["guarantee"] == "proof"
    ms = [c["margin_m"] for c in a["candidates"]]
    assert ms == sorted(ms, reverse=True) and all(m >= 0 for m in ms) and [c["rank"] for c in a["candidates"]] == list(range(len(ms)))
    assert a["candidates"][0]["id"] == "bookcase_l1_floor#centre"
    c = a["candidates"][0]
    assert c["region"]["lo"][2] == c["region"]["hi"][2] == pytest.approx(c["z"]) and c["region_half_m"] == GR.PLACEMENT_REGION_HALF_M
    assert "ASSUMED (not yet approved)" in a["tags"]["region_half"]


def test_placements_empty_region_refuses_with_reason(base_world):
    a = GR.placements(_gw(base_world, floor_sx=0.15), "crate", "bookcase_l1_floor")
    assert a["status"] == "limit" and a["candidates"] == [] and "footprint" in a["why"]
    roles = dict(carried="crate", goal_support="bookcase_l1_floor")
    with pytest.raises(PlanRefused) as e:
        GR.resolve(Target(kind="on", obj="carried", support="goal_support"), roles, _gw(base_world, floor_sx=0.15))
    assert e.value.info["reason"] == "empty_region" and "footprint" in str(e.value)


def test_placements_invalid_ids_do_not_raise(gw):
    assert GR.placements(gw, "crate", "nope")["status"] == "invalid"
    assert GR.placements(gw, "counter", "counter")["status"] == "invalid"


def test_missing_field_is_a_missing_answer_not_an_exception(base_world):
    a = GR.placements(_gw(base_world, drop=("bookcase_l1_floor", "sx")), "crate", "bookcase_l1_floor")
    assert a["status"] == "missing" and "sx" in a["why"] and a["guarantee"] == "missing"


def test_viewpoints_unbuilt_is_missing_and_resolve_refuses(gw):
    a = GR.viewpoints(gw, "bookcase_l1_floor")
    assert a["status"] == "missing" and a["guarantee"] == "missing" and a["candidates"] == []
    with pytest.raises(PlanRefused) as e:
        GR.resolve(Target(kind="observed", entity="goal_support"), dict(goal_support="bookcase_l1_floor"), gw)
    assert e.value.info["reason"] == "grounding_missing"


def test_grasp_modes_candidates_from_the_hold_report(gw, monkeypatch):
    def fake(world, q=None, grasp=None, base_pose=None):
        bad = grasp.side == "swap"
        return dict(ok=not bad, n=11, per_member=[(not bad, 0.01)] * 11, clear_min_m=0.01, margin_by_joint={"left": [0.1 + (0.2 if grasp.roll_deg == 180 else 0.0)] * 7, "right": [0.3] * 7})
    monkeypatch.setattr(GW, "hold_report", fake)
    a = GR.grasp_modes(gw, "crate")
    assert a["status"] == "ok" and a["guarantee"] == "sampled" and a["n"] == len(GW.members(gw))
    assert [c["id"] for c in a["candidates"]][0] == "same:180:0" or a["candidates"][0]["min_joint_margin_rad"] >= a["candidates"][-1]["min_joint_margin_rad"]
    assert {c["id"] for c in a["candidates"]} == {"default", "same:0:0", "same:180:0"} and len(a["rejected"]) == 3


def test_resolve_on_uses_only_returned_ids(gw):
    roles = dict(carried="crate", goal_support="bookcase_l1_floor")
    g = GR.resolve(Target(kind="on", obj="carried", support="goal_support", region="bookcase_l1_floor#centre", keep=("level",)), roles, gw)
    assert isinstance(g, GoalSpec) and g.support_id == "bookcase_l1_floor" and g.guarantee == "proof" and g.keep == ("level",)
    assert g.obj_region is not None and g.support_top == pytest.approx(0.81, abs=1e-6) and g.provenance["candidate"]["id"] == "bookcase_l1_floor#centre"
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
    roles = dict(carried="crate", goal_support="bookcase_l1_floor")
    a = GR.placements(gw, "crate", "bookcase_l1_floor")
    monkeypatch.setattr(GR, "placements", lambda *x, **k: pytest.fail("placements re-run although the batch answer was given"))
    g = GR.resolve(Target(kind="on", obj="carried", support="goal_support", region="bookcase_l1_floor#-v"), roles, gw, answers={"placements": a})
    assert g.provenance["candidate"]["id"] == "bookcase_l1_floor#-v"


def _stub_robot(monkeypatch, end=(-1.75, 0.0, 3.141592653589793)):
    """the robot / scene model calls (a MuJoCo scene of the whole bookcase set) are stubbed: the nominal start pose, the pose the goal needs, the scene's retreat."""
    monkeypatch.setattr(GW, "start_pose", lambda w: (0.0, 0.0, 0.0))
    monkeypatch.setattr(GW, "required_end_pose", lambda w, off_xy=(0.0, 0.0): end)
    monkeypatch.setattr(GW, "goal", lambda w: dict(retreat_m=0.5))


def test_regions_goal_support_gives_route_forms_and_a_base_region(gw, monkeypatch):
    _stub_robot(monkeypatch)
    a = GR.regions(gw, "bookcase_l1_floor")
    assert a["status"] == "ok" and a["guarantee"] == "sampled" and "USER 2026-11-28" in a["tags"]["base_region"]
    c = a["candidates"][0]
    assert c["id"] == "bookcase_l1_floor:retreat" and c["route"] == [["line", -0.5], ["turn", 180.0], ["line", 1.0], ["line", 0.25]] and c["end_miss_m"] < 1e-9
    reg = c["region"]                                       # dx, dy +-0.15 m around the end pose, yaw +-15 deg
    assert reg["lo"][0] == pytest.approx(-1.75 - 0.15) and reg["hi"][1] == pytest.approx(0.15)
    assert reg["yaw"][0] == pytest.approx(3.141592653589793 - 0.2617993877991494) and reg["yaw"][1] == pytest.approx(3.141592653589793 + 0.2617993877991494)


def test_regions_start_and_unreachable(gw, monkeypatch):
    _stub_robot(monkeypatch)
    c = GR.regions(gw, "counter")["candidates"][0]
    assert c["id"] == "counter:start" and c["route"] == [] and c["pose"] == [0.0, 0.0, 0.0]
    monkeypatch.setattr(GR.BR, "check_ranges", lambda route: ["too many segments (stub)"])        # no route form inside the ranges
    a = GR.regions(gw, "bookcase_l1_floor")
    assert a["status"] == "limit" and a["candidates"] == [] and a["rejected"]
    with pytest.raises(PlanRefused) as e:
        GR.resolve(Target(kind="base_at", entity="goal_support"), dict(goal_support="bookcase_l1_floor"), gw)
    assert e.value.info["reason"] == "empty_region"


def test_resolve_base_at_carries_the_route(gw, monkeypatch):
    _stub_robot(monkeypatch)
    g = GR.resolve(Target(kind="base_at", entity="goal_support"), dict(goal_support="bookcase_l1_floor"), gw)
    assert g.base_region is not None and g.provenance["candidate"]["route"][1] == ["turn", 180.0] and g.guarantee == "sampled"
