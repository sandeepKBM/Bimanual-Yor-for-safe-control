"""proposer/prompt.py: the prompt text of every (carry task, prompt function, world 0-4) pair is byte-identical to the one recorded at f431c05 (data/prompt_hashes_f431c05.json:
sha256 + length of the text).  Prompt text feeds request hashes, so a change would orphan the response caches.  Pairs that did not exist at f431c05 are not in the file.
Write the file (only at a commit that is the reference): PYTHONPATH=. python world_model/v2/tests/fast/test_prompt_hashes.py <out.json>   SIMULATION ONLY, CPU."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data" / "prompt_hashes_f431c05.json"
TASKS = ("box", "tray2", "tray4", "tray6", "pot", "tray6_behind", "box_behind", "box_bookcase", "box_bookcase_v2")
WORLDS = range(5)
_PLAN = {"status": "ok", "task": "x", "failure_modes": [], "probes": [], "steps": [{"skill": "release", "args": {}, "why": "w"}], "recoveries": {}, "fallback": []}
_EV = {"trigger": "T2", "readings": [], "failing_rows": [{"row": "r", "margin": -0.1}], "coverage": []}
_ATT = [{"plan": None, "reply": "bad", "stage": "parse", "reasons": ["r1"]}]


def _h(x):
    t = x if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)
    return dict(sha256=hashlib.sha256(t.encode()).hexdigest(), n=len(t))


def _world(task, i):
    import numpy as np
    from world_model.v2.core import tasks as TK
    from world_model.v2.backends.carry import probe as PRB
    if TK.is_base_task(task):
        from world_model.v2.envs.table_behind.worlds import behind_world
        return behind_world(task, i)[1]
    return PRB._world(task, PRB._seed("e2e", task, i))


def compute():
    from world_model.v2.proposer import prompt as PR
    from world_model.v2.core import geometry as GM
    out = {}
    for task in TASKS:
        out[f"{task}|system|-"] = _h(PR.system(task))
        for i in WORLDS:
            w = _world(task, i)
            calls = {"task_spec": lambda: PR.task_spec(task, w), "scene_facts": lambda: PR.scene_facts(task, w), "user_prompt": lambda: PR.user_prompt(task, None, w),
                     "reask_prompt": lambda: PR.reask_prompt(task, _PLAN, _EV, None, w), "rejection_prompt": lambda: PR.rejection_prompt(task, _ATT, None, w),
                     "callback_prompt": lambda: PR.callback_prompt(task, _PLAN, {"t": 1.0}, _EV, None, 2, w)}
            for name, f in calls.items():
                out[f"{task}|{name}|{i}"] = _h(f())
        gs = GM.GeometrySet()
        for name, f in {"geo_first_prompt": lambda: PR.geo_first_prompt(task), "geo_plan_prompt": lambda: PR.geo_plan_prompt(task, gs),
                        "geo_facts": lambda: PR.geo_facts(task, gs, None), "geo_round_prompt": lambda: PR.geo_round_prompt(task, gs, [], None)}.items():
            try:
                out[f"{task}|{name}|-"] = _h(f())
            except ValueError as e:                               # f431c05: geometry mode is built for the two bookcase tasks only
                out[f"{task}|{name}|-"] = dict(error=str(e)[:60])
    return out


def test_prompt_text_byte_identical_to_f431c05():
    ref = json.loads(DATA.read_text())
    ref = {k: v for k, v in ref.items() if "error" not in v}              # pairs that existed
    assert len(ref) == 287
    now = compute()
    bad = [k for k, v in ref.items() if now.get(k) != v]
    assert not bad, f"{len(bad)} of {len(ref)} prompt texts changed, e.g. {bad[:5]}"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(compute(), indent=0, sort_keys=True))
