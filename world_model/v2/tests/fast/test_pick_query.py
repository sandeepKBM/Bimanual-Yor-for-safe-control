"""pick_query phrase matcher (pure).  python -m pytest -q world_model/v2/tests/fast/test_pick_query.py"""
from world_model.v2.proposer.house.lang import pick_query as PQ


def P(i, label, x=100.0, **kw):                       # box2d centre x = x (image 640 wide: < 320 is left)
    return dict(id=i, label=label, box2d=[x - 20, 100, x + 20, 160], feasible=True, **kw)


SCAN = [P(1, "bottle", 100), P(2, "mug", 200), P(3, "box", 450), P(4, "crate", 560), P(5, "basket", 300)]


def test_exact_label():
    r = PQ.match("mug", SCAN)
    assert r["status"] == PQ.CHOSEN and r["chosen_id"] == 2 and r["rule"] == "exact"


def test_filler_case_and_plural():
    assert PQ.match("Pick up the MUG, please!", SCAN)["chosen_id"] == 2
    assert PQ.match("the bottles", SCAN)["chosen_id"] == 1
    assert PQ.match("boxes", SCAN)["chosen_id"] == 3
    assert PQ.match("crates", SCAN)["chosen_id"] == 4


def test_singular_rules():
    assert [PQ.singular(w) for w in ("boxes", "cases", "glasses", "batteries", "bus", "glass", "cups")] == ["box", "case", "glass", "battery", "bus", "glass", "cup"]


def test_synonym():
    r = PQ.match("the cup", SCAN)
    assert r["status"] == PQ.CHOSEN and r["chosen_id"] == 2 and r["rule"] == "synonym"
    assert PQ.match("cube", SCAN)["chosen_id"] == 3


def test_exact_beats_synonym():
    scan = [P(1, "cup", 100), P(2, "mug", 200)]
    r = PQ.match("mug", scan)
    assert r["chosen_id"] == 2 and r["rule"] == "exact"
    assert PQ.match("cup", scan)["chosen_id"] == 1


def test_no_scan():
    for props in ([], None):
        r = PQ.match("mug", props)
        assert r["status"] == PQ.NO_SCAN and r["chosen_id"] is None


def test_no_match_lists_labels():
    r = PQ.match("banana", SCAN)
    assert r["status"] == PQ.NO_MATCH and r["chosen_id"] is None
    assert all(l in r["why"] for l in ("bottle", "mug", "crate")) and r["labels"] == [p["label"] for p in SCAN]


def test_no_fuzzy_guess():
    assert PQ.match("mugg", SCAN)["status"] == PQ.NO_MATCH            # no edit-distance matching
    assert PQ.match("mu", SCAN)["status"] == PQ.NO_MATCH
    assert PQ.match("", SCAN)["status"] == PQ.NO_MATCH and PQ.match("the", SCAN)["status"] == PQ.NO_MATCH
    assert PQ.match("coffee mug", SCAN)["status"] == PQ.NO_MATCH      # an unknown extra noun word is not dropped


def test_ambiguous_is_not_a_pick():
    scan = [P(1, "mug", 100), P(2, "mug", 500), P(3, "bottle", 300)]
    r = PQ.match("mug", scan)
    assert r["status"] == PQ.AMBIGUOUS and r["chosen_id"] is None
    assert [c["id"] for c in r["candidates"]] == [1, 2]
    r = PQ.match("cup", scan)                                         # synonym tie is a tie too
    assert r["status"] == PQ.AMBIGUOUS and len(r["candidates"]) == 2


def test_side_attribute():
    scan = [P(1, "mug", 100), P(2, "mug", 500), P(3, "bottle", 300)]
    assert PQ.match("the left mug", scan)["chosen_id"] == 1
    assert PQ.match("right mug", scan)["chosen_id"] == 2
    assert PQ.match("left", scan)["status"] == PQ.AMBIGUOUS           # mug 1 and bottle 3 are both left
    assert PQ.match("left bottle", scan)["chosen_id"] == 3
    assert PQ.match("right bottle", scan)["status"] == PQ.NO_MATCH    # the only bottle is on the left: contradiction, not a pick
    assert PQ.match("left right mug", scan)["status"] == PQ.NO_MATCH
    assert PQ.match("left mug", scan, frame_w=100)["status"] == PQ.NO_MATCH   # frame width is a parameter: both mugs now right of centre


def test_side_only_query_ties():
    scan = [P(1, "mug", 100), P(2, "bottle", 200)]
    assert PQ.match("the left one", scan)["status"] == PQ.AMBIGUOUS


def test_colour_needs_a_colour_on_the_proposal():
    r = PQ.match("red mug", SCAN)
    assert r["status"] == PQ.NO_MATCH and "colour" in r["why"]
    scan = [P(1, "mug", 100, color="red"), P(2, "mug", 500, color="blue")]
    assert PQ.match("the blue mug", scan)["chosen_id"] == 2
    assert PQ.match("red mug", scan)["chosen_id"] == 1
    assert PQ.match("green mug", scan)["status"] == PQ.NO_MATCH


def test_infeasible_proposal_is_still_matched():                      # the select gate refuses it, the matcher does not hide it
    scan = [dict(P(1, "mug"), feasible=False)]
    assert PQ.match("mug", scan)["chosen_id"] == 1


# ---- review findings (2026-12-09): filler / colour words inside labels, -es plurals, malformed frame, exact centre ----
_RP = [dict(id=1, label="tin can", box2d=[0, 0, 100, 50]), dict(id=2, label="red mug", box2d=[500, 0, 600, 50]),
       dict(id=3, label="bus", box2d=[300, 0, 340, 50]), dict(id=4, label="potato", box2d=[0, 0, 10, 10])]


def test_filler_word_that_is_a_label_word_matches():
    assert PQ.match("pick the can", _RP)["chosen_id"] == 1
    assert PQ.match("can", _RP)["chosen_id"] == 1


def test_colour_word_inside_a_label_matches():
    assert PQ.match("red mug", _RP)["chosen_id"] == 2


def test_es_plurals_match_singular_labels():
    assert PQ.match("buses", _RP)["chosen_id"] == 3
    assert PQ.match("potatoes", _RP)["chosen_id"] == 4


def test_malformed_frame_width_never_raises():
    for fw in (None, 0, "ab", ["a"], float("nan")):
        r = PQ.match("left can", _RP, frame_w=fw)
        assert r["status"] == PQ.NO_MATCH and "left" in r["why"]


def test_box_on_the_image_centre_is_neither_side():
    p = [dict(id=9, label="mug", box2d=[300, 0, 340, 50])]
    assert PQ.match("left mug", p, frame_w=640)["status"] == PQ.NO_MATCH
    assert PQ.match("right mug", p, frame_w=640)["status"] == PQ.NO_MATCH
