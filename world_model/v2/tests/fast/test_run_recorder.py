"""run_recorder: a tiny .mcap from a fake episode-like object (a 3-body MuJoCo model, no carry sim), read back with mcap's reader."""
import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

mcap_reader = pytest.importorskip("mcap.reader")
from world_model.v2.backends import run_recorder as RR

XML = """<mujoco><worldbody>
<geom name="counter" type="box" size="0.5 0.3 0.02" pos="0 0 0.5"/>
<body name="left_arm_link1" pos="0 0.2 1"><joint name="lj1" type="hinge"/><geom size="0.05"/></body>
<body name="right_arm_link1" pos="0 -0.2 1"><joint name="rj1" type="hinge"/><geom size="0.05"/></body>
<body name="obj" pos="0 0 0.6"><freejoint/><geom name="o" type="box" size="0.1 0.1 0.05"/></body>
</worldbody>
<actuator>
<motor name="left_arm_joint1_pos" joint="lj1"/><motor name="left_arm_gripper_pos" joint="lj1"/>
<motor name="right_arm_joint1_pos" joint="rj1"/><motor name="right_arm_gripper_pos" joint="rj1"/>
</actuator></mujoco>"""


def fake_ep(with_actuators=True):
    xml = XML if with_actuators else XML.split("<actuator>")[0] + "</mujoco>"
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return SimpleNamespace(m=m, d=d, track=dict(viol=None, viol_all={}), carried={m.body("obj").id}, step_hooks=[], task="fake", world=None)


def drive(ep, n):
    for _ in range(n):
        ep.d.ctrl[:] = 0.1
        mujoco.mj_step(ep.m, ep.d)
        for h in list(ep.step_hooks):
            h(ep)


def read(path):
    with open(path, "rb") as f:
        r = mcap_reader.make_reader(f)
        s = r.get_summary()
        chans = {c.topic: c for c in s.channels.values()}
        schemas = {c.topic: s.schemas[c.schema_id].name for c in chans.values()}
        msgs = {t: [] for t in chans}
        for _, ch, msg in r.iter_messages():
            msgs[ch.topic].append((msg.log_time, json.loads(msg.data)))
    return chans, schemas, msgs


def test_fake_episode_roundtrip(tmp_path):
    ep = fake_ep()
    K, N = 3, 20
    rec = RR.attach(ep, tmp_path / "a.mcap", every=K, meta=dict(seed=7, plan=[("hold", 1.0)]))
    drive(ep, N)
    rec.event("verdict", level="warning", row="spill", ok=False)
    ep.track["viol_all"]["spill"] = dict(n=1, t_first=0.01, first=dict(t=0.01))
    drive(ep, 1)
    meta = rec.close()
    chans, schemas, msgs = read(tmp_path / "a.mcap")
    assert schemas["/tf"] == "foxglove.FrameTransform" and schemas["/scene"] == "foxglove.SceneUpdate" and schemas["/events"] == "foxglove.Log"
    n_samples = -(-(N + 1) // K)
    assert len(msgs["/joints/torque"]) == len(msgs["/claw/force"]) == n_samples
    assert {m["child_frame_id"] for _, m in msgs["/tf"]} >= {"left_arm_link1", "right_arm_link1", "obj"}
    assert len(msgs["/scene"]) == 1 and len(msgs["/scene"][0][1]["entities"]) == 2        # the counter + the carried obj box
    assert [m["message"].split()[0] for _, m in msgs["/events"]] == ["verdict", "viol:spill"]
    for t, ms in msgs.items():
        times = [x for x, _ in ms]
        assert times == sorted(times), t
    assert meta["seed"] == 7 and meta["assumptions"] == RR.ASSUMPTIONS and meta["plan"] == [["hold", 1.0]]
    assert msgs["/meta"][0][1]["message_counts"]["/joints/torque"] == n_samples


def test_missing_data_is_listed_not_faked(tmp_path):
    ep = fake_ep(with_actuators=False)
    rec = RR.attach(ep, tmp_path / "b.mcap", every=2)
    drive(ep, 6)
    meta = rec.close()
    chans, _, msgs = read(tmp_path / "b.mcap")
    for t in ("/joints/torque", "/claw/force", "/base/pose_driven", "/base/path_planned", "/base/speed_acc"):
        assert t not in chans and t in meta["missing_topics"] and meta["missing_topics"][t]
    assert "/tf" in chans and "/tf" not in meta["missing_topics"]
    assert msgs["/meta"][0][1]["missing_topics"] == meta["missing_topics"]


def test_recorder_does_not_touch_state(tmp_path):
    a, b = fake_ep(), fake_ep()
    rec = RR.attach(b, tmp_path / "c.mcap", every=1)
    drive(a, 10)
    drive(b, 10)
    rec.close()
    assert np.array_equal(a.d.qpos, b.d.qpos) and np.array_equal(a.d.qvel, b.d.qvel)
    assert b.step_hooks == []                                                              # close() detaches the hook


def test_unmoved_bodies_are_sent_once(tmp_path):
    ep = fake_ep()
    ep.d.ctrl[:] = 0.0
    rec = RR.attach(ep, tmp_path / "d.mcap", every=1)
    for _ in range(5):
        for h in list(ep.step_hooks):
            h(ep)                                    # no mj_step: nothing moves
    rec.close()
    _, _, msgs = read(tmp_path / "d.mcap")
    assert len(msgs["/tf"]) == ep.m.nbody - 1
