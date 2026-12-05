"""core.card.read_card: parses a card file, raises the same exceptions the old readers did."""
import json

import pytest

from world_model.v2.core.card import read_card


def test_reads_json(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"levels": {"L1": {"n": 3}}}))
    assert read_card(p) == {"levels": {"L1": {"n": 3}}}
    assert read_card(str(p)) == read_card(p)


def test_missing_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        read_card(tmp_path / "nope.json")


def test_bad_json_raises_valueerror(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    with pytest.raises(ValueError):
        read_card(p)
