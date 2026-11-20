"""Gate of the skill and robot cards (plan series A6, USER 11-20): the proposer's robot and skill text is written from first principles.

  test_five_fields               every card has exactly the five fields (+ id, kind) and each is non-empty
  test_no_advice_words           no advice word in any card (cards only; the reply-format contract may say "must")
  test_limits_tagged             every limit has a tag in {MEASURED, MODEL, ASSUMED, DATASHEET} and a source
  test_robot_card_fields         the robot card has the five fields and states its numbers from the facts
  test_numbers_read_from_source  a changed source value shows up in the rendered cards (no hand-copied number)
  test_prompt_has_no_scene_number the geometry-mode prompts contain no number derived from the scene truth (support tops and extents, board extents, crate size / start, goal, base start)
  test_schema_ranges_equal_facts the step and base-move ranges of the cards equal the validator's ranges (schema.STEP_SKILLS, base_route)
No physics beyond the MJCF read of the facts; no network.
"""
import json
import re

import pytest

from world_model.v2.stack.proposer import prompt as PR
from world_model.v2.stack.proposer import schema as S
from world_model.v2.stack.skills import catalog as CAT
from world_model.v2.stack.skills import robot_card as RC

FIVE = ("mechanism", "inputs", "changes", "limits", "cannot")
TAGS = ("MEASURED", "MODEL", "ASSUMED", "DATASHEET")
ADVICE = ("should", "try", "best", "prefer", "avoid", "recommend", "consider", "e.g.", "for example", "tip")
ADVICE_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(w) for w in ADVICE) + r")(?![A-Za-z])", re.I)


@pytest.fixture(scope="module")
def facts():
    return RC.load_facts()


def _all_defined(facts):
    """every card of CARDS (offered or not) rendered, plus the robot card."""
    return [c.render(facts) for c in CAT.CARDS.values()] + [RC.render(facts)]


def test_five_fields(facts):
    for c in _all_defined(facts):
        assert set(c) == {"id", "kind", *FIVE}, c["id"]
        assert c["mechanism"].strip() and c["inputs"] and c["changes"].strip() and c["limits"] and c["cannot"], c["id"]
    ids = {c.id for c in CAT.CARDS.values()}
    assert {"lift", "move", "place", "release", "base_move", "grasp", "hold", "retrace", "set_down", "let_go", "weigh", "measure_box", "measure_support",
            "arm_room", "path_clear", "grasp_room", "reach_room"} <= ids
    assert CAT.CARDS["grasp"].offered and not CAT.CARDS["grasp_room"].offered and not CAT.CARDS["reach_room"].offered     # 11-20 B2: grasp is offered to the grasp tasks only
    assert "grasp" in [c["id"] for c in CAT.skill_cards("box_bookcase")]
    assert all("grasp" not in [c["id"] for c in CAT.skill_cards(t)] for t in ("box", "tray6", "pot", "tray6_behind", "box_behind"))
    assert "base_move" in [c["id"] for c in CAT.skill_cards("box_bookcase")] and "base_move" not in [c["id"] for c in CAT.skill_cards("box")]


def _texts(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _texts(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _texts(v)


def test_no_advice_words(facts):
    bad = []
    for c in _all_defined(facts):
        for t in _texts(c):
            bad += [(c["id"], m.group(0), t[:80]) for m in ADVICE_RE.finditer(t)]
    assert not bad, bad
    assert not ADVICE_RE.search("an entry and a retry"), "word boundaries: entry / retry are fine"
    assert ADVICE_RE.search("you should lift") and ADVICE_RE.search("e.g. the crate") and ADVICE_RE.search("Prefer the hold")


def test_limits_tagged(facts):
    for c in _all_defined(facts):
        for lim in c["limits"]:
            assert lim["tag"] in TAGS and isinstance(lim["src"], str) and lim["src"].strip() and "value" in lim and lim.get("name"), (c["id"], lim)


def test_robot_card_fields(facts):
    r = RC.render(facts)
    assert set(r) == {"id", "kind", *FIVE} and r["id"] == "robot"
    lim = {x["name"]: x for x in r["limits"]}
    assert {"arm_joint1_range_rad", "arm_joint7_range_rad", "arm_joint_speed_deg_s", "arm_payload_kg_per_arm", "arm_joint_torque_limit_Nm", "claw_nut_force_N",
            "base_level_L1"} <= set(lim)
    assert lim["arm_payload_kg_per_arm"]["value"] == facts["arm_payload_kg_per_arm"]["value"] and lim["arm_joint_torque_limit_Nm"]["tag"] == "MODEL"
    assert lim["arm_joint1_range_rad"]["tag"] == "MODEL" and len(lim["arm_joint1_range_rad"]["value"]) == 2
    assert PR.robot_limits() == r                                              # the prompt's robot text is the card


def test_numbers_read_from_source(facts):
    """a changed fact value reaches the card text: no number is copied into catalog.py / robot_card.py."""
    f2 = {k: dict(v) for k, v in facts.items()}
    f2["recovery_stop_time_s"]["value"] = 7.77
    f2["probe_height_cap_m"]["value"] = 0.0555
    f2["step_lift_dz_m"]["value"] = [0.011, 0.222]
    cs = {c["id"]: c for c in CAT.skill_cards("box_bookcase", facts=f2)}
    assert "7.77 s" in cs["hold"]["mechanism"] and "0.0555 m" in cs["weigh"]["changes"] and "[0.011, 0.222]" in json.dumps(cs["lift"]["inputs"])
    src = open(CAT.__file__).read().split("skill cards (USER 11-20: first principles)")[-1] + open(RC.__file__).read()
    assert not re.search(r"\b\d+\.\d+ ?(m|s|Nm|kg|N|deg)\b", src), "a hand-copied number in the card text"


def test_weigh_range_equals_catalog_bound(facts):
    lim = {x["name"]: x for x in CAT.CARDS["weigh"].render(facts)["limits"]}
    assert lim["weigh_mass_range"]["value"] == [CAT.WEIGH.range.lo, CAT.WEIGH.range.hi] and lim["weigh_mass_range"]["tag"] == CAT.WEIGH.range.tag


def test_card_gate_covers_the_prompt():
    """the plan prompt of a behind task carries the robot card and the step / recovery cards; nothing else states a limit."""
    f = PR.scene_facts("box_bookcase")
    assert f["robot"]["id"] == "robot" and {c["id"] for c in f["skill_cards"]} == {"lift", "move", "place", "release", "base_move", "grasp", "hold", "retrace", "set_down", "let_go"}
    assert [c["id"] for c in f["measuring_skills"]] == ["weigh"]
    for c in f["skill_cards"] + f["measuring_skills"] + [f["robot"]]:
        assert set(c) == {"id", "kind", *FIVE}


def test_schema_ranges_equal_facts(facts):
    for skill, args in S.STEP_SKILLS.items():
        for a, rng in args.items():
            if skill != "place":
                assert facts[f"step_{skill}_{a}_m"]["value"] == list(rng), (skill, a)
    r = S.BASE_STEP_SKILLS["base_move"]["route"]
    assert r["line_m"] == [-facts["base_route_max_line_m"]["value"], facts["base_route_max_line_m"]["value"]]
    assert r["turn_deg"] == [-facts["base_route_max_turn_deg"]["value"], facts["base_route_max_turn_deg"]["value"]]
    assert r["segments"] == f"1..{facts['base_route_max_segments']['value']}"
    card = {c["id"]: c for c in CAT.skill_cards("box_bookcase", facts=facts)}["base_move"]
    assert str(facts["base_route_max_segments"]["value"]) in json.dumps(card["inputs"])


def _without_cards(text, task="box_bookcase"):
    """the prompt text minus the card JSON blocks (robot card, step / recovery / probe / query cards, phenomenon cards): their numbers are robot facts read from source
    (test_numbers_read_from_source), and a robot constant can equal a scene number by coincidence at 2 decimals; every other number of the prompt is checked."""
    from world_model.v2.stack.skills import catalog as CAT
    c = CAT.cards(task)
    blocks = [json.dumps(PR.robot_limits(), sort_keys=True), json.dumps(CAT.geometry_cards(task), sort_keys=True), json.dumps(c["phenomena"], sort_keys=True),
              json.dumps(c["skills"], sort_keys=True), json.dumps(CAT.skill_cards(task, ("step", "recovery")), sort_keys=True)]
    for b in blocks:
        text = text.replace(b, "")
    return text


@pytest.mark.parametrize("i", range(3))
def test_prompt_has_no_scene_number(i):
    """the geometry-mode prompts (first round with the cards, second round with an empty structure) carry no number taken from world i's truth
    (support tops and extents, bookcase board extents, crate size and start, goal xy, base start pose), in any of 4 / 3 / 2 decimals or %g, outside the card blocks."""
    from world_model.v2.adapters.tests.test_geo_prompt_gate import _forms, _scene_numbers
    from world_model.v2.stack import geometry as GM
    raw = [PR.geo_first_prompt("box_bookcase"), PR.geo_plan_prompt("box_bookcase", GM.GeometrySet())]
    texts = [_without_cards(t) for t in raw]
    assert all(len(a) < len(b) for a, b in zip(texts, raw)), "the card blocks were not found in the prompts (the strip would test nothing)"
    hits = []
    for v in _scene_numbers(i):
        for s in _forms(v):
            for t in texts:
                if re.search(r"(?<![\d.])" + re.escape(s) + r"(?!\d)", t):
                    hits.append(s)
    assert not hits, sorted(set(hits))[:20]
