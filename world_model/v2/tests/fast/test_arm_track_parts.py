"""tests/fast/test_arm_track_parts.py -- the arm deviation sampler (backends/arm_dev_sampler), the speed-scale card builder (runs/arm_track_parts_card) and the reader (robots/nero_arm/arm_track_card.speed_scale).  Seconds, tiny MJCF."""
import json

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

XML = """<mujoco><worldbody>
  <geom name="table" type="box" size="1 1 .05" pos="0 0 -.05"/>
  <body name="left_arm_link" pos="0 -.5 1"><joint name="jl" type="hinge" axis="0 1 0"/><geom name="left_arm_g" type="box" size=".01 .01 .1" pos="0 0 -.1"/></body>
  <body name="right_arm_link" pos="0 .5 1"><joint name="jr" type="hinge" axis="0 1 0"/><geom name="right_arm_g" type="box" size=".01 .01 .1" pos="0 0 -.1"/></body>
  <body name="obj" pos="1 0 .1"><freejoint/><geom name="crate" type="box" size=".1 .1 .1"/></body>
</worldbody>
  <equality><weld name="weld_left" body1="left_arm_link" body2="obj" active="false"/><weld name="weld_right" body1="right_arm_link" body2="obj" active="false"/></equality></mujoco>"""


class FakeEp:
    k = 0

    def __init__(self, cmd=(0.0, 0.0)):
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.d = mujoco.MjData(self.m)
        self.addr = {"left": np.array([int(self.m.jnt_qposadr[self.m.joint("jl").id])]), "right": np.array([int(self.m.jnt_qposadr[self.m.joint("jr").id])])}
        self.obj = self.m.body("obj").id
        self.weld_id = {"left": self.m.equality("weld_left").id, "right": self.m.equality("weld_right").id}
        self.carried = {self.obj}
        self.cmd = dict(left=np.array([cmd[0]]), right=np.array([cmd[1]]))
        mujoco.mj_forward(self.m, self.d)

    def _cmd(self, s, t):
        return self.cmd[s]


def test_sampler_matches_the_closed_form_displacement():
    from world_model.v2.backends.arm_dev_sampler import ArmDevSampler
    ep = FakeEp(cmd=(0.05, 0.0))
    s = ArmDevSampler(ep)
    dev = s.dev_per_geom()
    r = np.hypot(0.01, 0.2)                                          # the hull corner farthest from the hinge (the box spans z in [-.2, 0] from the hinge, x +-.01)
    assert dev[s.names.index("left_arm_g")] == pytest.approx(2 * r * np.sin(0.05 / 2), rel=1e-6)
    assert dev[s.names.index("right_arm_g")] == pytest.approx(0.0, abs=1e-12)
    ep.d.qpos[ep.addr["left"]] = 0.05                                # the actual pose reaches the command: deviation 0
    mujoco.mj_forward(ep.m, ep.d)
    assert s.dev_per_geom().max() == pytest.approx(0.0, abs=1e-12)


def test_sampler_matches_the_every_quarter_second_function_when_both_exist():
    pytest.importorskip("scipy")
    from world_model.v2.backends.arm_dev_sampler import ArmDevSampler
    ep = FakeEp(cmd=(0.03, -0.07))
    s = ArmDevSampler(ep)
    r = np.hypot(0.01, 0.2)
    assert s.dev_per_geom().max() == pytest.approx(2 * r * np.sin(0.07 / 2), rel=1e-6)


def test_distances_and_the_part_summary():
    from world_model.v2.backends.arm_dev_sampler import ArmDevSampler
    ep = FakeEp(cmd=(0.05, 0.0))
    s = ArmDevSampler(ep, dist_every=1)
    s.part = "G1"
    s.t_start = 0.0
    ep.d.ctrl[:] = 0
    ep.tau_lim = 100.0
    ep.ctl = type("C", (), dict(ld=np.array([0]), rd=np.array([1])))()
    ep.k = 3
    from world_model.v2.backends.carry import carry as CR
    if CR._QD_MAX is None:
        pytest.skip("carry import")
    s.hook(ep)
    ps = s.part_summary("G1")
    assert ps["dev_max_m"] == pytest.approx(2 * np.hypot(0.01, 0.2) * np.sin(0.025), rel=1e-6)
    assert ps["geom_at_max"] == "left_arm_g"
    assert ps["at_max"]["d_static_mm"] >= 0 and ps["at_max"]["d_crate_mm"] > 0


def _run(world, scale, devs):
    parts = {p: dict(summary=dict(dev_max_m=v, geom_at_max="left_arm_finger2_col4", t_at_max=1.0, qerr_max_rad=0.01, ref_vel_max=1.0, tau_ratio_max=0.1, at_max=dict(d_static_mm=300.0, static_geom="table", d_crate_mm=500.0)))
             for p, v in devs.items()}
    return dict(world=world, nominal=0, scale=scale, parts=parts)


def test_card_proposes_the_largest_passing_scale_over_a_complete_world_set():
    from world_model.v2.runs import arm_track_parts_card as AC
    runs = []
    for w in range(3):
        runs += [_run(w, 1.0, dict(G1=0.037 - 0.001 * w, G0=0.001)), _run(w, 0.5, dict(G1=0.019, G0=0.001)), _run(w, 0.25, dict(G1=0.0095, G0=0.001))]
    c = AC.build(runs, 0.01545)
    assert c["by_part"]["G1"]["scale"] == 0.25 and c["by_part"]["G1"]["n"] == 3 and c["by_part"]["G1"]["max_dev_m_at_scale"] == pytest.approx(0.0095)
    assert c["by_part"]["G0"]["scale"] == 1.0                           # passes at the largest scale
    assert c["by_part"]["G1"]["by_scale"]["1"]["max"] == pytest.approx(0.037)
    assert c["by_part"]["P2"]["scale"] is None and c["by_part"]["P2"]["why"] == "no data"
    runs.append(_run(3, 1.0, dict(G0=0.001)))                          # one more world at scale 1 only: scales 0.5 / 0.25 miss it -> cannot be proposed
    c = AC.build(runs, 0.01545)
    assert c["by_part"]["G1"]["by_scale"]["0.25"]["worlds_missing"] == ["dr3"] or c["by_part"]["G0"]["by_scale"]["0.5"]["worlds_missing"] == ["dr3"]
    assert c["by_part"]["G0"]["scale"] == 1.0
    c2 = AC.build([_run(0, 1.0, dict(G1=0.04)), _run(0, 0.5, dict(G1=0.02))], 0.01545)
    assert c2["by_part"]["G1"]["scale"] is None and "no measured scale" in c2["by_part"]["G1"]["why"]


def test_speed_scale_reader_fails_closed(tmp_path):
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    k, why = ATC.speed_scale("G1", tmp_path / "nope.json")
    assert k is None and why.startswith("missing_card")
    f = tmp_path / "c.json"
    f.write_text(json.dumps(dict(margin_m=0.01545, by_part=dict(G1=dict(scale=0.4, n=11, max_dev_m_at_scale=0.0150), G2=dict(scale=None, n=11, max_dev_m_at_scale=None, why="none passes"),
                                                       P1=dict(scale=0.5, n=11, max_dev_m_at_scale=0.02), P3=dict(scale=1.5, n=11, max_dev_m_at_scale=0.01)))))
    assert ATC.speed_scale("G1", f) == (0.4, "")
    assert ATC.speed_scale("G2", f)[0] is None and "no scale passes" in ATC.speed_scale("G2", f)[1]
    assert ATC.speed_scale("P1", f)[0] is None                           # the measured max exceeds the card's own margin
    assert ATC.speed_scale("P3", f)[0] is None                           # scale outside (0, 1]
    assert ATC.speed_scale("P2", f)[0] is None                           # a part the card lacks


def test_results_constant_points_into_the_arm_track_parts_folder():
    from world_model.v2.core import results as RES
    assert RES.ARM_SPEED_CARD.endswith("arm_track_parts_2026-12-15/CARD.json")


def test_crate_corners_follow_the_planned_pose_through_the_weld():
    """both welds on at the initial pose; the LEFT arm is then commanded theta about its hinge (axis y): the planned crate (left weld) turns about the hinge, the right weld's plan does not move.
    The expected deviation = the largest corner displacement of the box under that rotation, computed here independently; the rotation lies about the grip axis (the line left -> right hinge = y)."""
    from world_model.v2.backends.arm_dev_sampler import ArmDevSampler
    from world_model.v2.backends.episode_weld import set_weld
    ep = FakeEp(cmd=(0.0, 0.0))
    for s_ in ("left", "right"):
        set_weld(ep.m, ep.d, ep.weld_id[s_], True)
    mujoco.mj_forward(ep.m, ep.d)
    smp = ArmDevSampler(ep, crate=True)
    c0 = smp.crate_dev()
    assert c0["dev"] == pytest.approx(0.0, abs=1e-9) and c0["trans"] == pytest.approx(0.0, abs=1e-9)
    th = 0.04
    ep.cmd["left"] = np.array([th])
    c = smp.crate_dev()
    h = np.array([0.0, -0.5, 1.0])
    ctr = np.array([1.0, 0.0, 0.1])
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * 0.1 + ctr
    want = max(np.linalg.norm((R - np.eye(3)) @ (x - h)) for x in corners)
    assert c["dev"] == pytest.approx(want, rel=1e-6) and c["side"] == "left"
    assert c["per_side"]["right"]["dev"] == pytest.approx(0.0, abs=1e-9)
    assert c["per_side"]["left"]["armpart"] == pytest.approx(want, rel=1e-6) and c["per_side"]["left"]["weldpart"] == pytest.approx(0.0, abs=1e-9)   # the actual crate sits exactly on the weld: all of it is the arm part
    assert c["rot_axis_deg"] == pytest.approx(np.degrees(th), rel=1e-6) and c["rot_perp_deg"] == pytest.approx(0.0, abs=1e-6)
    assert c["trans"] == pytest.approx(np.linalg.norm((R - np.eye(3)) @ (ctr - h)), rel=1e-6)
    ep.d.eq_active[ep.weld_id["right"]] = 0                               # a weld off: no crate record
    assert smp.crate_dev() is None


def test_crate_section_and_reader(tmp_path):
    from world_model.v2.robots.nero_arm import arm_track_card as ATC
    from world_model.v2.runs import arm_track_parts_card as AC

    def crate(dev):
        return dict(dev_max_m=dev, dev_p50_m=0.5 * dev, t_at_max=0.3, geom_at_max="box_floor", corner_at_max=4, side_at_max="left", trans_at_max_m=0.01, rot_axis_deg_at_max=2.0, rot_perp_deg_at_max=0.5,
                    arm_dev_at_max_m=0.009, dev_at_t0_m=0.005)

    runs = [dict(world=w, nominal=0, scale=1.0, parts={"P1": dict(crate=crate(0.020 + 0.001 * w)), "P2": dict(crate=crate(0.012 + 0.001 * w)), "P3": dict(crate=None)}) for w in range(3)]
    cs = AC.crate_section(runs, 0.01545)
    assert cs["by_part"]["P2"]["max"] == pytest.approx(0.014) and cs["p2_within_margin"] is True
    assert cs["crate_travel_m"] == pytest.approx(0.022) and cs["n"] == 3 and "P3" not in cs["by_part"]
    assert AC.crate_section(runs[:1] + [dict(runs[2], parts={"P2": dict(crate=crate(0.02))})], 0.01545)["p2_within_margin"] is False
    f = tmp_path / "c.json"
    f.write_text(json.dumps(dict(crate_travel_m=cs["crate_travel_m"], crate=cs)))
    assert ATC.crate_travel(f) == (pytest.approx(0.022), "")
    assert ATC.crate_travel(f, "P2")[0] == pytest.approx(0.014)
    assert ATC.crate_travel(f, "P3")[0] is None                          # a part without data
    assert ATC.crate_travel(tmp_path / "nope.json")[0] is None
    f.write_text(json.dumps(dict(by_part={})))
    assert ATC.crate_travel(f)[0] is None                                  # a card without the key: the crate is NOT assumed covered
