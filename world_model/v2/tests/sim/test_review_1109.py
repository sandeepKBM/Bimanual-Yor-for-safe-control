"""regressions from the 11-09 code review."""
import json

import pytest

from world_model.v2.proposer.house.lang.backend import Backend, CachedVLM


class _B(Backend):
    name = "fake"

    def __init__(self, reasoning):
        self.model, self.reasoning = "m", reasoning

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        return dict(texts=[f"reply-{self.reasoning}"])


def test_cache_does_not_replay_another_reasoning_level(tmp_path):
    hi = CachedVLM(_B("high"), tmp_path)
    assert hi.ask("q")["texts"] == ["reply-high"]
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["reasoning"] == "high"
    lo = CachedVLM(_B("low"), tmp_path, mode="ro")
    with pytest.raises(KeyError, match="reasoning"):
        lo.ask("q")
    assert CachedVLM(_B("high"), tmp_path, mode="ro").ask("q")["cached"]
    f = next(tmp_path.glob("*.json")); d = json.loads(f.read_text()); d.pop("reasoning"); f.write_text(json.dumps(d))
    with pytest.raises(KeyError, match="allow_legacy"):                             # a legacy record (no reasoning level) is refused when the request names one (cab77aa, audit F26)
        CachedVLM(_B("low"), tmp_path, mode="ro").ask("q")
    r = CachedVLM(_B("low"), tmp_path, mode="ro", allow_legacy=True)
    assert r.ask("q")["cached"] and r.trace[-1]["reasoning_checked"] is False       # allow_legacy=True: replayed, marked unchecked
