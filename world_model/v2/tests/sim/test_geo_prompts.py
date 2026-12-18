"""G3 (11-20): geometry prompts over a measured set, the proposer's geo_request, the mock geo variants, set-mode compile.  SIMULATION ONLY, CPU, no network, mock backends only.
PYTHONPATH=. BIMANUAL_NO_NETWORK=1 BIMANUAL_PLAN_CACHE=<fresh dir> python -m pytest -q -p no:cacheprovider world_model/v2/tests/sim/test_geo_prompts.py

  test_geo_facts_no_truth            no float of world 2's true geometry (scene geoms, crate, both stands) appears in the model-visible parts of geo_facts (1e-4 tolerance, by value)
  test_geo_frame_text_pinned         geo_facts frame / grasp sentence = scene_facts' (no drift)
  test_scene_facts_set_world         PR.scene_facts(task, <set world>) = geo_facts (a set world never reaches the nominal-scene numbers)
  test_round_prompt                  GEO_ROUND_MARK, readings, answers, support names, plan-or-request rule
  test_rejection_prompt_kinds        invalid_reply / binding / geometry_missing; unknown kind refused
  test_uncovered_evidence_no_3d      an uncovered segment shows camera id + pixel box only; any other key of the evidence never reaches the prompt; split = refused, not split
  test_geo_request_*                 never raises; charges the budget (cap, parse failure, backend exception, offline cache miss)
  test_mock_*                        each variant: ok, reading_outside_prior, contents_outside_B, invalid_always, queries
  test_canonical_plan                model support names -> counter / counter2
  test_compile_set_mode_*            fails closed: non-base task, wrong backend, support without set geometry; a mock plan compiles on a real set
"""
import copy
import json
import re

import numpy as np
import pytest

from world_model.v2.core import geometry as GM
from world_model.v2.proposer import geo_schema as GS
from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import propose as PP
from world_model.v2.proposer import prompt as PR
from world_model.v2.proposer import schema as S

TASK = "box_stand"
IMG = ["/nonexistent/photos/w02/room_front.png"]
GOAL_NAME = "counter2"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")


def _mock(variant="ok"):
    return MK.MockProposer(f"geo:{variant}")


def _geo_reply(variant="ok"):
    return json.loads(_mock(variant).ask(PR.geo_first_prompt(TASK), IMG)["texts"][0])


def _gs_priors(variant="ok"):
    return GS.validate_geo_reply(_geo_reply(variant))[0]


def _true_fields():
    """{entity: {field: value}} of world 2: the crate, and each stand as the one solid block floor to top that the cameras measure."""
    import mujoco
    from world_model.v2.backends.scenes import base_scene as BS
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.perception.carry import geom_probe as GP
    m = BS.build_spec(SM.behind_world(TASK, 2)[1]).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return {e: GP.true_box(m, d, e) for e in GP.entity_names(TASK)}


_TRUE = {}


def _gs_set(err=0.004):
    """world 2 as a measured set: a reading at the true value for every field of every entity."""
    _TRUE.update({} if _TRUE else _true_fields())
    gs = _gs_priors()
    for e in list(gs.entities.values()):
        for f in GM.FIELDS:
            gs.add_reading(e.name, f, GM.Reading("measure_box", _TRUE[e.name][f], err if f != "yaw" else 0.01, "sampled", "test fixture", 10))
    return gs


def _floats(x, out):
    if isinstance(x, bool):
        return
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for v in x.values():
            _floats(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _floats(v, out)
    elif isinstance(x, str):
        out.extend(float(t) for t in re.findall(r"-?\d+\.\d+", x))


def _truth_numbers():
    import mujoco
    from world_model.v2.backends.scenes import base_scene as BS
    from world_model.v2.envs.table_behind import worlds as SM
    _, w = SM.behind_world(TASK, 2)
    m = BS.build_spec(w).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    vals = []
    for g in range(m.ngeom):
        if m.geom(g).name.startswith(("counter", "box_")):
            c, s = d.geom_xpos[g], m.geom_size[g]
            vals += list(c) + list(c - s) + list(c + s) + list(2 * s)
    vals += list(w.box_outer) + list(w.obj_xy) + [w.obj_yaw, *w.counter_centre, *w.counter_half, *w.c2_dxy, w.c2_yaw]
    return [float(v) for v in vals if np.isfinite(v) and abs(v) > 0.05]


# ----------------------------------------------------------------------------------------------------------------------- facts
def test_geo_facts_no_truth():
    gs = GS.validate_geo_reply(MK.geo_reply(TASK))[0]                  # WIDE priors (the old mock's): a prior the model guessed can equal a scene number by coincidence (+-0.12 m around a true box did)
    f = PR.geo_facts(TASK, gs, None)
    seen = {k: f[k] for k in ("task", "geometry", "query_answers", "frame", "grasp")}   # the card blocks (robot constants) can equal a scene number at 2 decimals
    fl = []
    _floats(seen, fl)
    assert fl
    hits = sorted({round(t, 4) for t in _truth_numbers() for v in fl if abs(v - t) <= 1e-4})
    assert not hits, hits
    assert f["task"]["supports"] == ["counter", "second_stand"] and f["task"]["goal_support"] == "second_stand"      # the model's own names (the wide mock's)
    assert f["task"]["instruction"] == PR.geo_task_spec(TASK)
    json.dumps(f)


def test_geo_frame_text_pinned():
    sf = PR.scene_facts(TASK)
    f = PR.geo_facts(TASK, _gs_priors(), None)
    assert f["frame"] == sf["frame"] and f["grasp"] == sf["grasp"]
    assert set(f) >= {"task", "robot", "frame", "grasp", "vocabulary", "phenomena", "measuring_skills", "skill_cards", "geometry", "query_answers"}
    assert f["robot"] == sf["robot"] and f["phenomena"] == sf["phenomena"] and f["skill_cards"] == sf["skill_cards"]


class _FakeSet:
    def __init__(self, gs):
        self.gs = gs

    def set_key_data(self):
        return {}


def test_scene_facts_set_world():
    gs = _gs_priors()
    assert PR.scene_facts(TASK, _FakeSet(gs)) == PR.geo_facts(TASK, gs, None)
    with pytest.raises(ValueError):                      # geometry mode needs a task with prompt.goal_text (12-06: open to every carry task)
        PR.geo_facts("pan_pinch", gs)


# ----------------------------------------------------------------------------------------------------------------------- round / rejection prompts
ANS = [dict(query={"skill": "arm_room", "args": {"object_pose": [0.3, -0.2, 0.0]}}, status="limit", n_members=3, n_ok=2, min_margin=0.12, guarantee="model", set_guarantee="sampled",
            why="right arm joint 7 over its limit")]


def test_round_prompt():
    gs = _gs_set()
    rd = [dict(entity="crate", field="sx", value=0.1805, err=0.0134, guarantee="sampled")]
    t = PR.geo_round_prompt(TASK, gs, rd, ANS)
    assert PR.GEO_ROUND_MARK in t and t.endswith(PR.RETURN_MARK)
    assert json.dumps(rd, sort_keys=True) in t and "MODEL QUERY ANSWERS" in t and "Q1 arm_room" in t and f"GOAL SUPPORT NAME: {GOAL_NAME}" in t
    assert "queries" in t and "plan format" in t and str(GS.MAX_QUERIES_PER_ROUND) in t
    assert "MODEL QUERY ANSWERS" not in PR.geo_round_prompt(TASK, gs, [], [])
    assert t == PR.geo_round_prompt(TASK, gs, rd, ANS)             # deterministic
    assert PR.GEO_ROUND_MARK == MK.GEO_ROUND and PR.GEO_REJECT_MARK == MK.GEO_REJECT


def test_rejection_prompt_kinds():
    p, r = PR.geo_first_prompt(TASK), '{"entities": 3}'
    a = PR.geo_rejection_prompt("invalid_reply", "entities: expected a list", p, r)
    assert PR.GEO_REJECT_MARK in a and "invalid_reply" in a and "entities: expected a list" in a and MK.GEO_MARK in a and r in a
    b = PR.geo_rejection_prompt("binding", [dict(refusal="unbound", entity="crate")])
    assert "binding" in b and "'crate'" in b and PR.GEO_REPLY_FORMAT in b            # no prompt given: the block carries the reply format
    c = PR.geo_rejection_prompt("geometry_missing", [("crate", "sx"), dict(entity="counter", field="cz")])
    assert "geometry_missing" in c and "entity 'crate', field 'sx'" in c and "entity 'counter', field 'cz'" in c
    with pytest.raises(ValueError):
        PR.geo_rejection_prompt("bogus", [])


def test_uncovered_evidence_no_3d():
    ev = [dict(refusal="uncovered", camera="room_left", pixel_box=[100.4, 200, 340, 480.9], xyz=[1.2345, -0.9876, 0.7654], centre=[0.3317, -0.2235], entity="hidden_name_1.5",
               world_box=dict(cx=0.4321)),
          dict(refusal="split", entity="board_pair", xyz=[2.2222, 3.3333, 4.4444], camera="room_back", pixel_box=[1, 2, 3, 4])]
    t = PR.geo_rejection_prompt("binding", ev)
    assert "room_left" in t and "[100, 200, 340, 481]" in t
    for bad in ("1.2345", "0.9876", "0.7654", "0.3317", "0.2235", "0.4321", "2.2222", "4.4444", "hidden_name"):
        assert bad not in t, bad
    uncovered = [ln for ln in t.splitlines() if "blocks motion" in ln]
    assert len(uncovered) == 1 and not re.search(r"\d+\.\d+", uncovered[0])
    split = [ln for ln in t.splitlines() if "board_pair" in ln]
    assert len(split) == 1 and "refused" in split[0] and "not split" in split[0]
    assert not re.search(r"-?\d+\.\d+", t.split("PROBLEMS")[1])


# ----------------------------------------------------------------------------------------------------------------------- geo_request
class _Be(PP.Backend):
    model = "t"

    def __init__(self, fn):
        self.fn, self.n = fn, 0

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.n += 1
        return dict(texts=[self.fn(text)], seconds=0.0, wall_s=0.0, cached=False, backend="t")


def test_geo_request_ok_and_charges(tmp_path):
    be = PP.make_backend("mock:geo:ok", None)
    b = PP.RequestBudget(3)
    r = PP.geo_request(PR.geo_first_prompt(TASK), IMG, be, b)
    assert r["ok"] and b.used == 1 and "entities" in r["reply"] and r["request_hash"] is None
    img = tmp_path / "photos" / "w02" / "room_front.png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"\x89PNG fake")
    r2 = PP.geo_request(PR.geo_first_prompt(TASK), [img], PP.make_backend("mock:geo:ok", str(tmp_path / "c")), None)    # budget None = no cap; CachedVLM (rw for a mock) gives a request hash
    assert r2["ok"] and r2["request_hash"]


def test_geo_request_cap_and_failures_never_raise():
    be = _Be(lambda t: '{"a": 1}')
    b = PP.RequestBudget(1)
    assert PP.geo_request("p", [], be, b)["ok"]
    r = PP.geo_request("p", [], be, b)                              # the second request is over the cap: not sent
    assert not r["ok"] and r["cap"] and be.n == 1 and b.used == 1
    pb = PP.RequestBudget(5)
    r = PP.geo_request("p", [], _Be(lambda t: "prose, no json"), pb)
    assert not r["ok"] and r["why"].startswith("parse") and r["text"] == "prose, no json" and pb.used == 1
    r = PP.geo_request("p", [], _Be(lambda t: 'first {"x": 1} then {"y": 2}'), pb)          # the LAST JSON object
    assert r["ok"] and r["reply"] == {"y": 2}

    def boom(t):
        raise RuntimeError("backend down")
    pb = PP.RequestBudget(5)
    r = PP.geo_request("p", [], _Be(boom), pb)
    assert not r["ok"] and "backend down" in r["why"] and pb.used == 1                      # charged before the send
    assert not PP.geo_request(None, None, object(), PP.RequestBudget(1))["ok"]               # a broken backend object: still no raise


def test_geo_request_offline_cache_miss(tmp_path):
    be = PP.make_backend("claude:claude-sonnet-5-5:high", str(tmp_path / "c"), offline=True)
    b = PP.RequestBudget(2)
    r = PP.geo_request("p", [], be, b)
    assert not r["ok"] and "ProposerCacheMiss" in r["why"] and b.used == 1


# ----------------------------------------------------------------------------------------------------------------------- mock variants
def test_mock_ok():
    d = _geo_reply("ok")
    gs, probes, queries = GS.validate_geo_reply(d)
    assert gs.entities_with_role("carried")[0].name == "crate" and gs.entities_with_role("goal_support")[0].name == GOAL_NAME
    assert all(e["boxes"] and set(e["boxes"]) <= {"room_front", "room_left", "room_back", "room_right"} for e in d["entities"])
    assert {p["entity"] for p in probes} == set(gs.entities) and not queries
    rd = PR.geo_round_prompt(TASK, _gs_set(), [], [])
    plan = json.loads(_mock("ok").ask(rd)["texts"][0])
    sup = ("counter", GOAL_NAME)
    tp = S.validate(plan, TASK, sup)
    assert [s.call.skill for s in tp.steps][-2:] == ["place", "release"] and tp.steps[-2].call.args["support"] == GOAL_NAME and plan["probes"] == [{"skill": "weigh"}]
    # the same through the facts path a plan request takes
    up = PR.user_prompt(TASK, PR.geo_facts(TASK, _gs_set(), None))
    assert json.loads(_mock("ok").ask(up)["texts"][0])["steps"] == plan["steps"]
    r = PP.make_backend("mock:geo", None)
    assert r.kind == "geo" and r.variant == "ok" and PP.model_of("mock:geo:queries") == "mock"
    with pytest.raises(ValueError):
        MK.MockProposer("geo:bogus")
    with pytest.raises(ValueError):
        MK.MockProposer("fixture:ok")


def test_mock_fixture_world_lookup():
    assert MK._world_of(["/a/photos/w07/room_front.png"]) == 7 and MK._world_of(["/a/b.png"]) is None and MK._world_of([]) is None
    if not (MK.fixture_dir(TASK) / "w05.json").exists():
        with pytest.raises(FileNotFoundError):
            _mock("ok").ask(PR.geo_first_prompt(TASK), ["/x/photos/w05/room_front.png"])
    assert {e["name"] for e in MK.load_geo_fixture("box_stand", 2)} == {"crate", "counter", "counter2"}


def test_mock_fixture_formats(tmp_path, monkeypatch):
    monkeypatch.setattr(MK, "FIXTURE_DIR", tmp_path)
    (tmp_path / "w04.json").write_text(json.dumps({"world": 4, "entities": {"crate": {"room_front": [1, 2, 30, 40]}, "counter": {"room_front": [5, 6, 70, 80]}, "counter2": {}}}))
    ents = MK.load_geo_fixture("box_stand", 4)
    assert [(e["name"], e["kind"], e["roles"]) for e in ents] == [("crate", "object", ["carried"]), ("counter", "support", []), ("counter2", "support", ["goal_support"])]
    assert ents[0]["priors"]["sx"] == [0.05, 2.0] and ents[0]["boxes"] == {"room_front": [1, 2, 30, 40]}
    GS.validate_geo_reply(MK.geo_reply_fixture(ents))


def test_mock_reading_outside_prior():
    gs = _gs_priors("reading_outside_prior")
    p = gs.entities["crate"].fields["sx"].prior
    assert (p.lo, p.hi) == (0.10, 0.12) and p.hi < 0.1805
    gs.add_reading("crate", "sx", GM.Reading("measure_box", 0.1805, 0.0134, "sampled", "test", 10))
    assert gs.prior_contradictions and gs.entities["crate"].fields["sx"].set.lo < 0.1805 < gs.entities["crate"].fields["sx"].set.hi    # kept, shown, not clipped
    assert any("sx" in json.dumps(c) for c in gs.codex_view()["prior_contradictions"])


def test_mock_contents_outside_B():
    m = _mock("contents_outside_B")
    gs = _gs_set()
    plain = json.loads(m.ask(PR.user_prompt(TASK, PR.geo_facts(TASK, gs, None)))["texts"][0])
    assert plain["probes"] == [] and not any("PH1" in f["depends_on"] for f in plain["failure_modes"])
    first = json.loads(m.ask(PR.geo_round_prompt(TASK, gs, [], []))["texts"][0])
    assert first["probes"] == []
    ev = dict(trigger="T2", readings=[], failing_rows=[])
    re_ask = json.loads(m.ask(PR.reask_prompt(TASK, plain, ev, PR.geo_facts(TASK, gs, None)))["texts"][0])
    assert re_ask["probes"] == [{"skill": "weigh"}] and re_ask["steps"][-2]["args"]["support"] == GOAL_NAME
    rej = PR.rejection_prompt(TASK, [dict(plan=dict(plain, status="ok"), reply="x", stage="compile", reasons=["r"])], PR.geo_facts(TASK, gs, None))
    assert json.loads(m.ask(rej)["texts"][0])["probes"] == [{"skill": "weigh"}]
    S.validate(re_ask, TASK, ("counter", GOAL_NAME))


def test_mock_invalid_always():
    m = _mock("invalid_always")
    gs = _gs_set()
    for text in (PR.geo_first_prompt(TASK), PR.geo_rejection_prompt("invalid_reply", "x", PR.geo_first_prompt(TASK)), PR.geo_round_prompt(TASK, gs, [], []),
                 PR.user_prompt(TASK, PR.geo_facts(TASK, gs, None))):
        d = json.loads(m.ask(text, IMG)["texts"][0])
        with pytest.raises(ValueError):
            GS.validate_geo_reply(d)
        with pytest.raises(S.PlanRejected):
            S.validate(d, TASK, ("counter", GOAL_NAME))


def test_mock_queries():
    m = _mock("queries")
    gs = _gs_set()
    m.ask(PR.geo_first_prompt(TASK), IMG)
    d = json.loads(m.ask(PR.geo_round_prompt(TASK, gs, [], []))["texts"][0])
    assert "steps" not in d and len(d["queries"]) == 2 and not d["probes"]
    assert [q["skill"] for q in d["queries"]] == ["arm_room", "reach_room"]
    qs = GS._check_query  # structure check of each query with the schema's own validator
    for i, q in enumerate(d["queries"]):
        qs(i, q)
    assert GS.check_caps(0, d["queries"], PP.RequestBudget(8))[0]
    plan = json.loads(m.ask(PR.geo_round_prompt(TASK, gs, [], ANS))["texts"][0])             # answers shown: the plan
    assert "steps" in plan
    S.validate(plan, TASK, ("counter", GOAL_NAME))


# ----------------------------------------------------------------------------------------------------------------------- canonical plan
def test_canonical_plan():
    gs = GS.validate_geo_reply(MK.geo_reply(TASK))[0]                                    # a model that calls the goal support by its own name
    own = "second_stand"
    plan = json.loads(_mock("ok").ask(PR.user_prompt(TASK, PR.geo_facts(TASK, gs, None)))["texts"][0])
    plan = dict(plan, status="ok", task=TASK, plan_id="abc")
    before = copy.deepcopy(plan)
    cp = PR.canonical_plan(plan, gs, "box_stand")
    assert plan == before                                                                # input untouched
    place = [s for s in cp["steps"] if s["skill"] == "place"][0]
    assert place["args"]["support"] == "counter2" and cp["plan_id"] != "abc" and cp["plan_id_model"] == "abc"
    assert [s for s in plan["steps"] if s["skill"] == "place"][0]["args"]["support"] == own
    S.validate(S.reply_of(cp), TASK, ("counter", "counter2"))
    same = PR.canonical_plan(dict(before, steps=[dict(s, args=dict(s["args"], support="counter")) if s["skill"] == "place" else s for s in before["steps"]]), gs, "box_stand")
    assert [s for s in same["steps"] if s["skill"] == "place"][0]["args"]["support"] == "counter" and same["plan_id"] == "abc"    # start-support alias; nothing to change for it
    unk = PR.canonical_plan(dict(before, steps=[dict(s, args=dict(s["args"], support="moon")) if s["skill"] == "place" else s for s in before["steps"]]), gs, "box_stand")
    assert [s for s in unk["steps"] if s["skill"] == "place"][0]["args"]["support"] == "moon"      # no alias: left for compile to refuse


# ----------------------------------------------------------------------------------------------------------------------- compile in set mode
def _plan_for(gs):
    from world_model.v2.proposer import mock as mk
    d = json.loads(mk.MockProposer("geo:ok").ask(PR.user_prompt(TASK, PR.geo_facts(TASK, gs, None)))["texts"][0])
    tp = S.validate(d, TASK, tuple(PR._support_names(gs)["all"]))
    d = tp.to_dict()
    d.update(task=TASK, plan_id=S.plan_id(d))
    return d


def _gw(gs=None):
    from world_model.v2.backends import geom_world as GW
    return GW.GeomWorld(gs or _gs_set(), task=TASK)


def test_compile_set_mode_refuses_non_base_task():
    from world_model.v2.proposer import compile as PC
    with pytest.raises(S.PlanRejected) as e:
        PC.compile_plan(MK.fixture_plan_v3("pot") | {"status": "ok"}, "pot", world=_FakeSet(_gs_priors()), build=False)
    assert e.value.stage == "compile" and "set world" in e.value.reasons[0]


def test_compile_set_mode_needs_set_backend():
    from world_model.v2.proposer import compile as PC
    gs = _gs_set()
    plan = PR.canonical_plan(_plan_for(gs), gs, "box_stand")
    with pytest.raises(S.PlanRejected) as e:                    # truth backend active: it would answer for the wrong world
        PC.compile_plan(plan, TASK, world=_gw(gs), build=False, cmd=0.25)
    assert e.value.stage == "compile" and "set backend" in " ".join(e.value.reasons)


def test_compile_set_mode_on_real_set():
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import base_route as BR
    from world_model.v2.proposer import compile as PC
    gs = _gs_set()
    gw = _gw(gs)
    plan = PR.canonical_plan(_plan_for(gs), gs, "box_stand")
    with BR.use_backend(GW):
        with pytest.raises(S.PlanRejected) as e0:               # the mock plan is the nominal route; this set's goal is 10 cm off it: a named compile reason with the set's numbers
            PC.compile_plan(plan, TASK, world=gw, build=False, cmd=0.25)
        mm = re.search(r"ends at world xy \((-?[\d.]+), (-?[\d.]+)\), .*from the goal \((-?[\d.]+), (-?[\d.]+)\)", e0.value.reasons[0])
        assert e0.value.stage == "compile" and mm and "crate position set" in e0.value.reasons[0]
        ex, ey, gx, gy = (float(v) for v in mm.groups())
        fix = copy.deepcopy(plan)
        at = next(i for i, st in enumerate(fix["steps"]) if st["skill"] == "place")
        fix["steps"].insert(at, dict(skill="move", args=dict(dx=round(gx - ex, 4), dy=round(gy - ey, 4), dz=0.0), why="to the goal of this set"))
        fix["recoveries"] = {str(k): fix["recoveries"][str(k if k < at else k - 1)] for k in range(at + 2)}        # the inserted move takes the recovery of the base_move before it (one carry part, one recovery); the place keeps its own
        cp = PC.compile_plan(fix, TASK, world=gw, build=False, cmd=0.25)
        assert BR._BACKEND_OVERRIDE is GW
        bad = copy.deepcopy(plan)
        [s for s in bad["steps"] if s["skill"] == "place"][0]["args"]["support"] = "moon"
        with pytest.raises(S.PlanRejected) as e2:               # unknown support: refused at validation against the set spec
            PC.compile_plan(bad, TASK, world=gw, build=False, cmd=0.25)
        assert e2.value.stage == "schema" and "moon" in " ".join(e2.value.reasons)
        spec = PR.task_spec(TASK, gw)
        assert set(spec["supports"]) == {"counter", "counter2"} and spec["goal_support"] == "counter2" and spec["instruction"] == PR.geo_task_spec(TASK)
        gb = BR.geo_bounds(GW, gw)
        assert gb["crate"] is not None and set(gb["supports"]) == {"counter", "counter2"}
    assert BR._BACKEND_OVERRIDE is None
    assert cp.goal["goal_support"] == "counter2" and cp.steps[0]["skill"] == "grasp" and cp.goal["miss_worst_m"] > cp.goal["miss_m"] > 0.0


def test_compile_set_mode_support_without_set_geometry(monkeypatch):
    """a set backend whose geo_bounds lacks the placed support's bounds: set mode refuses (a truth world would fall back to a point check)."""
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import base_route as BR
    from world_model.v2.proposer import compile as PC
    gs = _gs_set()
    gw = _gw(gs)
    plan = PR.canonical_plan(_plan_for(gs), gs, "box_stand")
    real = GW.geo_bounds

    def no_goal(world):
        g = real(world)
        return dict(g, supports={k: v for k, v in g["supports"].items() if k == "counter"})
    monkeypatch.setattr(GW, "geo_bounds", no_goal)
    with BR.use_backend(GW):
        with pytest.raises(S.PlanRejected) as e:
            PC.compile_plan(plan, TASK, world=gw, build=False, cmd=0.25)
    assert "has no set geometry" in " ".join(e.value.reasons)
    monkeypatch.setattr(GW, "geo_bounds", lambda w: dict(real(w), crate=None))
    with BR.use_backend(GW):
        with pytest.raises(S.PlanRejected) as e:
            PC.compile_plan(plan, TASK, world=gw, build=False, cmd=0.25)
    assert "no crate" in " ".join(e.value.reasons)


from world_model.v2.stack.tests.synthetic_card import synthetic_loaded_card_module  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def _synthetic_loaded_card(synthetic_loaded_card_module):
    """step 5: BASE_END_ERROR_CARD is None until re-measured; stand-in card (test data, not a measurement): margin 0, tagged SYNTHETIC TEST FIXTURE (stack/tests/synthetic_card.py)."""
    return synthetic_loaded_card_module


def test_compile_set_mode_refuses_two_recoveries_in_one_carry_part():
    """the S6 smoke world 2 shape: the base_move and the move after the grasp are ONE HPP part (P2) and name different recoveries -> PlanRejected("compile") before HPP, naming the steps; the same
    plan with one recovery for both compiles (build=False), and so does the scripted oracle plan."""
    from world_model.v2.backends import geom_world as GW
    from world_model.v2.backends import base_route as BR
    from world_model.v2.proposer import compile as PC
    gs = _gs_set()
    gw = _gw(gs)
    plan = PR.canonical_plan(_plan_for(gs), gs, "box_stand")
    with BR.use_backend(GW):
        with pytest.raises(S.PlanRejected) as e0:
            PC.compile_plan(plan, TASK, world=gw, build=False, cmd=0.25)
        ex, ey, gx, gy = (float(v) for v in re.search(r"ends at world xy \((-?[\d.]+), (-?[\d.]+)\), .*from the goal \((-?[\d.]+), (-?[\d.]+)\)", e0.value.reasons[0]).groups())
        fix = copy.deepcopy(plan)
        at = next(i for i, st in enumerate(fix["steps"]) if st["skill"] == "place")
        fix["steps"].insert(at, dict(skill="move", args=dict(dx=round(gx - ex, 4), dy=round(gy - ey, 4), dz=0.0), why="to the goal of this set"))
        fix["recoveries"] = {str(k): fix["recoveries"][str(k if k < at else k - 1)] for k in range(at + 2)}      # the move takes the base_move's recovery (one carry part)
        PC.compile_plan(fix, TASK, world=gw, build=False, cmd=0.25)                      # one recovery per part: passes
        part = [i for i, st in enumerate(fix["steps"]) if st["skill"] in ("base_move", "move") and i > 0]
        assert len(part) >= 2
        bad = copy.deepcopy(fix)
        bad["recoveries"][str(part[0])] = [dict(skill="retrace", args={})]
        bad["recoveries"][str(part[1])] = [dict(skill="set_down", args={})]
        with pytest.raises(S.PlanRejected) as e1:
            PC.compile_plan(bad, TASK, world=gw, build=False, cmd=0.25)
        msg = " ".join(e1.value.reasons)
        assert e1.value.stage == "compile" and "carry part P2" in msg and f"steps[{part[0]}]" in msg and f"steps[{part[1]}]" in msg and "reason=recovery_per_part" in msg, e1.value.reasons
        with pytest.raises(S.PlanRejected) as e2:                                         # also when no base command is given: the base-level search is not asked for a plan that cannot run
            PC.compile_plan(bad, TASK, world=gw, build=False)
        assert e2.value.stage == "compile" and "reason=recovery_per_part" in " ".join(e2.value.reasons)
