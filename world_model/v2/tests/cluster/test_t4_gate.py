"""T4 gate (owner-written, 11-16): Rule 1 refusals go back to the proposer, tagged FIXABLE / NOT_FIXABLE (checks/fixability.py).  SIMULATION ONLY,
CPU, no network, mock proposer only.  USER 11-16: N = 3 identical failure signatures stop the loop (ASSUMED); torque/payload on the path = FIXABLE; Rule 4 out.

Pure part: tags on a REAL Rule 1 row (box 1.0-1.5, place, a = 0.5: data/t4_real_place_row.json), one representative name per known family, the evidence +
prompt block.  Loop part (one simulated box world each, minutes): Rule 1 is a STUB injected through probe_select.Ctx.rule1 (fixed_job(..., rule1=)) so each
case is forced; the mock proposer answers the T4 re-ask (mock.t4_reply), wrapped here to capture the request text.
    (a) fixable -> one T4 re-ask whose prompt names the step, pair, distance vs limit and the knobs, then the carry runs on the re-asked plan
    (b) only NOT_FIXABLE -> refused_by "rule1", no re-ask
    (c) mixed -> fixable rows in the FIX block, the missing row only in FIXED CONSTRAINTS
    (d) the same signature 3 times -> "t4_repeat", refused, Rule 1 called exactly 3 times
    (e) no truth (true contents mass, seed) in any T4 prompt
    (f) every family name is tagged (no UNTAGGED); an unknown name is UNTAGGED
    (g) a task not in RULE1_TASKS -> refused as Rule 1 MISSING, Rule 1 never called
    (h) a Rule 1 crash fails CLOSED (owner 11-16): refused_by "rule1", reask_end "rule1_error"
"""
import json
import pathlib

import pytest

from world_model.v2.backends.carry import probe as P
from world_model.v2.checks import fixability as FX

REAL = json.loads((pathlib.Path(__file__).resolve().parents[2] / "nero" / "contents" / "tests" / "data" / "t4_real_place_row.json").read_text())
@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("BIMANUAL_NO_NETWORK", "1")
    monkeypatch.setattr(P, "PROBE_METHOD", "poslift")


# ---------------------------------------------------------------------------------------------------------------------------------------------- pure
def test_real_place_row_is_fixable_geometry():
    lv = FX.leaves(REAL)
    assert [x["name"] for x in lv] == ["collision"]
    t = FX.tag_leaf(lv[0]["name"], lv[0]["guarantee"], lv[0]["why"])
    assert t.kind == FX.FIXABLE_GEOMETRY and t.key == "collision_swept:obj_world" and t.pair == "shelf|box_wall_e"
    assert t.distance_m == pytest.approx(0.0071) and t.swept_bound_m == pytest.approx(0.0021) and t.d_min_m == pytest.approx(0.005)
    assert any("placement" in k for k in t.knobs) and any("lift" in k for k in t.knobs)


@pytest.mark.parametrize("name,guarantee,why,kind", [
    ("collision", "refuted", "obj_world shelf|box_wall_e distance 0.0031 m, swept bound 0.0031 m < d_min 0.0050 m at t = 0.000 s (sample 3)", FX.FIXABLE),
    ("collision", "refuted", "arm_arm left_link6|right_link6 distance 0.0090 m, swept bound 0.0040 m < d_min 0.0050 m at t = 0.100 s (interval 2)", FX.FIXABLE_GEOMETRY),
    ("collision", "missing", "scripted plan: no collision model", FX.NOT_FIXABLE),
    ("support_dest", "refuted", "", FX.FIXABLE),
    ("torque_payload[place]", "refuted", "", FX.FIXABLE),
    ("rest_payload", "refuted", "", FX.FIXABLE),
    ("open_content[carry]", "refuted", "", FX.FIXABLE),
    ("stop", "refuted", "", FX.FIXABLE),
    ("hold_after_stop", "refuted", "", FX.FIXABLE),
    ("retrace", "refuted", "", FX.FIXABLE),
    ("open_content[stop]", "refuted", "", FX.FIXABLE),
    ("joint_pos", "refuted", "", FX.FIXABLE),
    ("stop_back[place]", "missing", "", FX.NOT_FIXABLE),
    ("dynamic[place]", "refuted", "", FX.NOT_FIXABLE),
    ("stored_backup:coverage", "refuted", "", FX.NOT_FIXABLE),
    ("obj_tilt", "refuted", "", FX.NOT_FIXABLE),
    ("base_tip", "refuted", "", FX.NOT_FIXABLE),
    ("recovery[base_move]", "missing", "", FX.NOT_FIXABLE),
])
def test_known_families_are_tagged(name, guarantee, why, kind):
    t = FX.tag_leaf(name, guarantee, why)
    assert t.kind == kind, (name, t)
    assert t.kind != FX.UNTAGGED and t.key
    assert (t.knobs == ()) == (kind == FX.NOT_FIXABLE), (name, t.knobs)   # a fixable row always names a knob; a fixed one never does


def test_unknown_name_is_untagged():
    assert FX.tag_leaf("some_new_row[x]", "refuted", "").kind == FX.UNTAGGED


# ---------------------------------------------------------------------------------------------------------------------------------------------- loop (sim)
