"""Records this host's PlanInputs.key goldens into data/set_keys_golden.json under the CPU tag (nyu_hold._cpu_tag); other hosts' entries are not touched.
Run from the worktree root on a tree whose truth-key code is the reference one (b0415ad-equivalent), with a fresh BIMANUAL_PLAN_CACHE:
  PYTHONPATH=. BIMANUAL_PLAN_CACHE=<fresh dir> python -m world_model.v2.stack.tests.record_set_keys_golden
"""
import dataclasses
import json
import os

GOLDEN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "set_keys_golden.json")
TASK = "box_bookcase"
TASKS = ("box", "tray6", "tray6_behind", "box_bookcase")
WORLDS = tuple(range(10))
PREBASE_WORLDS = (5, 6)


def _key(fn):
    from world_model.v2.stack.planners import closed_chain as CC
    try:
        return fn().key()
    except CC.PlanRefused as e:
        return "refused:" + type(e).__name__ + ":" + str(e.info.get("reason"))


def compute():
    """-> dict(truth, worlds, prebase) of the current host (the same keys the golden test compares)."""
    from world_model.v2.nero.base import smoke as SM
    from world_model.v2.stack.planners import closed_chain as CC
    wp = dataclasses.replace(CC.WaypointPlan(("s0_lift",), ((0, 0, 0.03),), ("hold",)), grasp=(("same", None, 0.0),), pre_base=(((("line", 0.05),), "L1", "tucked"),))
    return dict(truth={"nominal:" + t: _key(lambda t=t: CC._nominal_inputs(t)) for t in TASKS},
                worlds={str(i): _key(lambda i=i: CC.inputs_for_world(TASK, SM.behind_world(TASK, i)[1])) for i in WORLDS},
                prebase={str(i): _key(lambda i=i: CC.inputs_for_world(TASK, SM.behind_world(TASK, i)[1], wp)) for i in PREBASE_WORLDS})


def load():
    try:
        return json.load(open(GOLDEN_PATH))
    except FileNotFoundError:
        return {}


def main():
    from world_model.v2.nero.contents import nyu_hold as NH
    tag = NH._cpu_tag()
    data = load()
    data[tag] = compute()
    json.dump(data, open(GOLDEN_PATH, "w"), indent=1, sort_keys=True)
    print(f"recorded {tag!r} -> {GOLDEN_PATH} (hosts: {sorted(data)})")


if __name__ == "__main__":
    main()
