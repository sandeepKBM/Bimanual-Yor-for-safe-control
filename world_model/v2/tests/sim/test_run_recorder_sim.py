"""run_recorder on a real CarryEpisode (tray world, ~1 s sim): the file is written and the recorder does not change the physics."""
import json

import numpy as np
import pytest

mcap_reader = pytest.importorskip("mcap.reader")
from world_model.v2.backends import run_recorder as RR
from world_model.v2.runs import record_mcap_demo as DEMO

PHASES = [("hold", 0.4), ("move", (0, 0, 0.02), 0.3), ("hold", 0.3)]


def test_recorder_sim(tmp_path):
    ref = DEMO.build("tray", 0)
    ref.run_phases(PHASES)
    ep = DEMO.build("tray", 0)
    rec = RR.attach(ep, tmp_path / "run.mcap", every=RR.EVERY_STEPS, meta=dict(plan=PHASES))
    ep.run_phases(PHASES)
    n_steps = rec.n_calls
    rec.close()
    assert np.array_equal(ref.d.qpos, ep.d.qpos) and np.array_equal(ref.d.qvel, ep.d.qvel)       # identical physics with the recorder attached
    assert (tmp_path / "run.mcap").stat().st_size > 0
    with open(tmp_path / "run.mcap", "rb") as f:
        r = mcap_reader.make_reader(f)
        counts, frames, meta = {}, set(), None
        for _, ch, msg in r.iter_messages():
            counts[ch.topic] = counts.get(ch.topic, 0) + 1
            if ch.topic == "/tf":
                frames.add(json.loads(msg.data)["child_frame_id"])
            if ch.topic == "/meta":
                meta = json.loads(msg.data)
    assert n_steps == pytest.approx(1.0 / 0.005, abs=3)
    assert counts["/joints/torque"] == -(-n_steps // RR.EVERY_STEPS)
    assert {"left_arm_link7", "right_arm_link7", "left_arm_gripper_base", "obj"} <= frames
    assert counts["/scene"] == 1 and meta["task"] == "tray" and "/joints/torque" not in meta["missing_topics"]
    assert set(meta["missing_topics"]) == {"/base/pose_driven", "/base/path_planned", "/base/speed_acc"}        # fixed-base scene: listed, not faked
