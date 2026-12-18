"""GEO_SYSTEM / geo_system(): the system prompt of every geometry request (USER 11-20; one text for Sonnet and Codex).

  test_deterministic_one_text     geo_system() is the same string on every call; no unfilled placeholder
  test_ids_from_cards_and_schema  the allowed probe ids are the probe cards' ids, the query ids are geo_schema.ACTOR_QUERY_SKILLS
  test_no_advice_words            no advice word (the skill-cards lint of test_skill_cards_gate)
  test_no_scene_number            no number derived from the scene truth, no number at all except what the contract states
  test_not_the_plan_prompt        it is not the plan system prompt (a different reply contract)
  test_photo_size_line            the geometry prompt states the photo size (2208 x 1242, USER 11-20)
"""
import re

from world_model.v2.proposer import geo_schema as GSC
from world_model.v2.proposer import prompt as PR
from world_model.v2.tests.sim.test_skill_cards_gate import ADVICE_RE


def test_deterministic_one_text():
    a, b = PR.geo_system(), PR.geo_system()
    assert a == b and isinstance(a, str) and a.strip()
    assert "{" not in a and "}" not in a


def test_ids_from_cards_and_schema():
    t = PR.geo_system()
    for pid in GSC._probe_ids():
        assert pid in t
    for q in GSC.ACTOR_QUERY_SKILLS:
        assert q in t
    for q in GSC.QUERY_SKILLS[4:]:                 # the critic's what-if skills are not offered to the actor
        assert q not in t
    assert "ONE JSON object" in t and "lo <= hi" in t and "costs one request" in t


def test_no_advice_words():
    assert not ADVICE_RE.search(PR.geo_system()), ADVICE_RE.search(PR.geo_system())


def test_no_scene_number():
    nums = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", PR.geo_system())
    assert nums == [], nums                       # the contract states no number (the photo size is in the user prompt)


def test_not_the_plan_prompt():
    assert PR.geo_system() != PR.system("box_stand") and "phenomena" not in PR.geo_system()
    assert "two-arm robot in a simulation" in PR.geo_system()      # the role sentence of SYSTEM_V3's first paragraph


def test_photo_size_line():
    assert "2208 x 1242 pixels" in PR.geo_first_prompt("box_stand")
    assert PR.GEO_PROMPT_VERSION
