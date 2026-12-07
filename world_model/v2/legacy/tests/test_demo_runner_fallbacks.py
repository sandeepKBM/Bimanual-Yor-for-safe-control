"""moved from tests/fast/test_runtime_fallbacks.py (B8): demo_runner.load_records counts corrupt lines."""
import pytest  # noqa: F401

from world_model.v2.legacy.runs import demo_runner as DR


# ---- B8
def test_load_records_counts_corrupt(tmp_path, capsys):
    (tmp_path / "trials_shard0.jsonl").write_text('{"a": 1}\n{"a": 2\n\n{"a": 3}\nnot json\n')
    c = {}
    recs = DR.load_records(tmp_path, c)
    assert [r["a"] for r in recs] == [1, 3] and c["n_corrupt"] == 2 and c["corrupt"] == ["trials_shard0.jsonl:2", "trials_shard0.jsonl:5"]
    assert "corrupt" in capsys.readouterr().out
    assert len(DR.load_records(tmp_path)) == 2
