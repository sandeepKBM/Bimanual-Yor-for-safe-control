"""Base routes have no segment cap (USER 11-24 "assume any number of segments are possible to solve it"), and a MEASURED loaded base card measured on routes
of <= n segments is applied to longer routes under that ASSUMED rule (backends/base_route.card_covers), with the assumption named; its line / turn ranges
still bind."""
from world_model.v2.backends import base_route as BR

COV = dict(n_segments_max=4, line_m_max=1.0, turn_deg_max=180.0)


def test_no_segment_cap():
    route = [("line", -0.5), ("turn", 90.0), ("line", 1.0), ("turn", 90.0), ("line", 0.5), ("line", 0.25)]
    assert not [e for e in BR.check_ranges(route) if "segments" in e]


def test_card_applies_beyond_its_segment_count_with_the_assumption_named(monkeypatch):
    route = [("line", 0.5)] * 5
    why, note = BR.card_covers(COV, route)
    assert why == "" and "ASSUMED (USER 11-24)" in note and "<= 4 segments" in note
    assert BR.card_covers(COV, route[:4]) == ("", "")
    monkeypatch.setattr(BR, "CARD_SEGMENTS_ANY", False)
    why, note = BR.card_covers(COV, route)
    assert "segments > measured max 4" in why and note == ""


def test_line_and_turn_ranges_still_bind():
    assert "line" in BR.card_covers(COV, [("line", 0.5)] * 4 + [("line", 1.2)])[0]
    assert "turn" in BR.card_covers(COV, [("line", 0.5)] * 4 + [("turn", 190.0)])[0]
