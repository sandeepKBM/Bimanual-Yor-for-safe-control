"""inputs_from_episode keys a no-grasp base-task episode on the FULL task name (box_bookcase), not the object kind (box): base_route.check reads the loaded card key `loaded:<task>/<level>` from it
(11-21 regression: the in-episode compile (tilt_measure / carry run_segments) asked for `loaded:box/L1`, a key no card has)."""
from types import SimpleNamespace

from world_model.v2.stack.planners import closed_chain as CCP


def test_inputs_from_episode_passes_full_task_name(monkeypatch):
    seen = {}
    monkeypatch.setattr(CCP, "PlanInputs", lambda m, w, q0, task, wp=None: seen.update(task=task, wp=wp))
    ep = SimpleNamespace(m=None, world=None, q0=None, task="box", wp=None, task_name=lambda: "box_bookcase")
    CCP.inputs_from_episode(ep)
    assert seen["task"] == "box_bookcase"
    seen.clear()
    CCP.inputs_from_episode(SimpleNamespace(m=None, world=None, q0=None, task="tray2", wp=None))        # an episode without task_name(): the kind, as before
    assert seen["task"] == "tray2"
