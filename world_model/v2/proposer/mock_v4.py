"""proposer/mock_v4.py -- `mock:v4:oracle`: schema v4 fixtures written as targets (design step 8).  Not a model.  SIMULATION ONLY.

oracle_reply(task, tools) answers the box_bookcase task: it runs ITS OWN query batch on `tools` (a tool map; stub_tools() by default) and writes the
targets from the candidate ids those answers return (never a number): hold the crate with the first grasp mode the tool offers, place it on goal_support in the tool's best
region, release.  Recoveries: the place step falls back to the counter (on carried, support counter) then hold_still, the hold step to hold_still; fallback hold_still.
The failure modes and probes are the v3 fixture's (schema v3, reused through proposer/mock.py).  The reply passes schema_v4.validate_v4.
"""
from __future__ import annotations

import copy
import json

from world_model.v2.proposer import mock as MK
from world_model.v2.proposer import query_batch as QB

V4_TASKS = ("box_bookcase",)
ENTITIES = (dict(id="crate", kind="object"), dict(id="counter", kind="support"), dict(id="bookcase_l1_floor", kind="support"), dict(id="bookcase_l2_floor", kind="support"))


def stub_tools() -> dict:
    """a stub of the grounder's tool map: ids only, no scene numbers (the real grounder, backends/grounder.py, answers the same shape: candidates with ids, optional best)."""
    return dict(
        supports=lambda a: dict(candidates=[dict(id="bookcase_l1_floor"), dict(id="bookcase_l2_floor"), dict(id="counter")], best="bookcase_l1_floor"),
        grasp_modes=lambda a: dict(candidates=[dict(id="gm_side0"), dict(id="gm_side1")], best="gm_side0"),
        placements=lambda a: dict(candidates=[dict(id="rg_centre"), dict(id="rg_left")], best="rg_centre"),
        regions=lambda a: dict(candidates=[dict(id="base_front")], best="base_front"),
        viewpoints=lambda a: dict(candidates=[dict(id="vp_back")], best="vp_back"))


def oracle_batch() -> list:
    return [{"id": "q1", "skill": "supports"},
            {"id": "q2", "skill": "grasp_modes", "args": {"obj": "crate"}},
            {"id": "q3", "skill": "placements", "args": {"obj": "crate", "support": {"from": "q1", "pick": "best"}}}]


def oracle_reply(task: str = "box_bookcase", tools: dict | None = None) -> dict:
    if task not in V4_TASKS:
        raise ValueError(f"mock:v4:oracle has fixtures for {V4_TASKS} (got {task!r})")
    tools = tools if tools is not None else stub_tools()
    batch = oracle_batch()
    res = QB.run_batch(batch, tools)
    if not res.ok:
        raise ValueError(f"mock:v4:oracle: its own query failed: {res.failure}")
    a = {x["id"]: x["answer"] for x in res.answers}
    goal_support, grasp, region = a["q1"]["best"], a["q2"]["candidates"][0]["id"], a["q3"]["best"]
    v3 = MK.fixture_plan_v3(task)
    fms = copy.deepcopy(v3["failure_modes"])
    return dict(
        roles={"carried": "crate", "goal_support": goal_support},
        hypotheses=[dict(about="carried", text="the crate's contents are heavy and may shift", use="probe choice"),
                    dict(about="goal_support", text="the lower compartment is free", use="candidate order")],
        queries=batch, failure_modes=fms, probes=copy.deepcopy(v3["probes"]),
        steps=[dict(id="s1", target={"holding": "carried", "grasp": grasp}, why="take the crate with a grasp mode the tool offered"),
               dict(id="s2", target={"on": "carried", "support": "goal_support", "region": region}, keep=["level"], why="put the crate on the lower compartment floor"),
               dict(id="s3", target={"released": "carried"}, why="let go")],
        recoveries={"s1": [dict(target="hold_still")],
                    "s2": [dict(target={"on": "carried", "support": "counter"}), dict(target="hold_still")],
                    "s3": [dict(target="hold_still")]},
        fallback=dict(target="hold_still"))


def oracle_text(task: str = "box_bookcase", tools: dict | None = None) -> str:
    return json.dumps(oracle_reply(task, tools), sort_keys=True)


class MockV4Proposer(MK.Backend):
    """spec "mock:v4:oracle" (propose.make_backend): answers every request with oracle_reply(task) from the stub tool map.  The reply carries "oracle": no model, never read as a proposer result."""
    name = "mock-proposer"

    def __init__(self, kind="oracle", tools=None):
        if kind != "oracle":
            raise ValueError(f"unknown mock v4 kind {kind!r}; have ('oracle',)")
        self.kind, self.model, self.calls, self._tools = kind, "mock-v4-oracle", 0, tools

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        import re
        self.calls += 1
        task = re.search(r"TASK_ID: (\w+)", text).group(1)
        return dict(texts=[oracle_text(task, self._tools)] * n, seconds=0.0, wall_s=0.0, cached=False, backend=self.name, oracle=True)
