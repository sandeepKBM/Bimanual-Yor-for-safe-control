"""teleop/ghost.py motion-magnitude visualisation: continuous Oklab colour, MODEL references, frame-rate-independent smoothing,
snap-to-zero when the command is not live, requested vs permitted independence, no mutation of inputs / MjData."""
import math
import os

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "osmesa")

from world_model.v2.backends.house.teleop import ghost as GH
from world_model.v2.robots.yor_base.house.teleop import base as BS

NS = np.linspace(0.0, 1.0, 1001)
FEAS = {"green": "#22c55e", "red": "#ef4444", "grey": "#9ca3af"}


def lab(n):
    return GH.viz_oklab(n)


def test_colour_is_continuous_and_stops_are_exact():
    L = np.array([lab(n) for n in NS])
    steps = np.linalg.norm(np.diff(L, axis=0), axis=1)
    total = steps.sum()
    assert steps.max() < 3.0 * total / (len(NS) - 1)                  # no jump: the largest step is within 3x the mean step
    for n, h in zip((0.0, 0.5, 1.0), GH.VIZ_STOPS):
        assert np.allclose(GH.viz_color(n), GH.hex_to_rgb(h), atol=2e-3)        # sRGB <-> Oklab round trip
    rgb = np.array([GH.viz_color(n) for n in NS])
    assert rgb.min() >= 0 and rgb.max() <= 1
    assert np.abs(np.diff(rgb, axis=0)).max() < 0.02                  # 1000 steps: no visible jump in sRGB either


def test_oklab_roundtrip():
    rng = np.random.default_rng(0)
    for c in rng.random((50, 3)):
        assert np.allclose(GH.oklab_to_srgb(GH.srgb_to_oklab(c)), c, atol=1e-5)
    assert abs(GH.srgb_to_oklab([1, 1, 1])[0] - 1.0) < 1e-3 and abs(GH.srgb_to_oklab([0, 0, 0])[0]) < 1e-9


def test_path_is_monotone_in_lightness_from_blue_to_yellow():
    L = np.array([lab(n)[0] for n in NS])
    # blue (L ~ 0.55) -> magenta (L ~ 0.65) -> yellow (L ~ 0.93): lightness rises along the whole path
    assert np.all(np.diff(L) >= -1e-12) and L[-1] > L[0] + 0.3


def test_colours_stay_far_from_the_feasibility_colours():
    L = np.array([lab(n) for n in NS])
    for name, h in FEAS.items():
        ref = GH.srgb_to_oklab(GH.hex_to_rgb(h))
        dmin = np.linalg.norm(L - ref, axis=1).min()
        assert dmin > 0.12, f"{name}: min Oklab distance {dmin:.3f}"


def test_same_magnitude_same_colour_and_req_perm_use_their_own_n():
    assert np.array_equal(GH.viz_color(0.37), GH.viz_color(0.37))
    assert not np.allclose(GH.viz_color(0.1), GH.viz_color(0.9), atol=0.1)


# ---------------------------------------------------------------------------------------------------------- references
def test_reference_magnitudes_are_model_values_and_tagged():
    P = GH.Predictor()
    for c in GH.VIZ_CHANNELS:
        e = P.ref[c]
        assert e["value"] > 0 and e["unit"] in ("m", "rad") and e["source"].split()[0] in ("MODEL", "ASSUMED")
    vs = BS.V_STICK
    assert abs(P.ref["base_t"]["value"] - math.hypot(vs[0], vs[1]) * GH.H_LOOK) < 1e-6      # from full speed: V * H
    assert abs(P.ref["base_r"]["value"] - vs[2] * GH.H_LOOK) < 1e-6
    assert abs(P.ref["lift"]["value"] - GH.LIFT_V_MAX * GH.H_LOOK) < 1e-6
    assert abs(P.ref["tray"]["value"] - GH.JOG_V_MAX * GH.H_LOOK) < 1e-12
    assert P.ref["tray"]["rot"]["unit"] == "rad" and abs(P.ref["tray"]["rot"]["value"] - GH.JOG_W_MAX * GH.H_LOOK) < 1e-12
    from world_model.v2.backends.house.teleop.shield import ShieldCfg
    assert (GH.JOG_V_MAX, GH.JOG_W_MAX) == (ShieldCfg.jog_v_max, ShieldCfg.jog_w_max)
    meta = P.viz_meta()
    assert meta["channels"] == list(GH.VIZ_CHANNELS) and meta["cmap"] == list(GH.VIZ_STOPS) and meta["draw_min"] == GH.VIZ_DRAW_MIN
    assert meta["horizon_s"] == GH.H_LOOK


def test_full_command_from_rest_is_below_one_and_cruise_is_one():
    P = GH.Predictor(viz_tau=1e-9)
    f = P.step([0, 0, 0], [0, 0, 0], BS.V_STICK * [1, 0, 0], BS.V_STICK * [1, 0, 0])
    assert 0.1 < f.viz[0] < 1.0                                       # accelerating from rest covers less than the cruise reference
    f = P.step([0, 0, 0], [0.9, 0.45, 0], [0.9, 0.45, 0], [0.9, 0.45, 0])
    assert abs(f.viz[0] - 1.0) < 1e-6


# ---------------------------------------------------------------------------------------------------------- smoothing
def _run(tau, dt, T, u):
    P = GH.Predictor(viz_tau=tau, dt=dt)
    out = []
    for _ in range(int(round(T / dt))):
        out.append(P.step([0, 0, 0], [0.9, 0.45, 0], u, u).viz[0])         # cruise: instantaneous n = 1 for u = (0.9, 0.45, 0)
    return np.array(out)


def test_step_response_has_time_constant_tau_independent_of_dt():
    u = np.array([0.9, 0.45, 0.0])
    tau = 0.2
    for dt in (0.02, 0.01):
        y = _run(tau, dt, 0.4, u)
        # first-order response of a unit step: 1 - exp(-t/tau), sampled after each step
        t = dt * np.arange(1, len(y) + 1)
        assert np.allclose(y, 1 - np.exp(-t / tau), atol=0.02)
    a, b = _run(tau, 0.02, 0.4, u)[-1], _run(tau, 0.01, 0.4, u)[-1]
    assert abs(a - b) < 0.02                                          # same elapsed time -> same value


def test_release_decays_and_flicker_is_attenuated():
    P = GH.Predictor(viz_tau=0.2)
    u = np.array([0.9, 0.45, 0.0])
    for _ in range(100):
        f = P.step([0, 0, 0], [0.9, 0.45, 0], u, u)
    assert f.viz[0] > 0.99
    z = np.zeros(3)
    prev = f.viz[0]
    for _ in range(30):
        f = P.step([0, 0, 0], [0.9, 0.45, 0], z, z)                   # rollout from the same coasting twist under zero command
        assert f.viz[0] < prev + 1e-12
        prev = f.viz[0]
    assert prev < 0.95
    rng = np.random.default_rng(1)
    P2 = GH.Predictor(viz_tau=0.2)
    raw, sm = [], []
    for _ in range(400):
        un = np.array([0.5, 0, 0]) * (1 + 0.02 * rng.choice([-1.0, 1.0]))
        f = P2.step([0, 0, 0], [0.5, 0, 0], un, un)
        sm.append(f.viz[0])
    sm = np.array(sm[100:])
    assert sm.std() < 0.005


def test_disarm_snaps_to_zero_and_reset_clears():
    P = GH.Predictor()
    u = np.array([0.9, 0.45, 0.0])
    for _ in range(60):
        f = P.step([0, 0, 0], [0.9, 0.45, 0], u, u, lift=(0.1, 0.1, 0.12, 0.12))
    assert f.viz.max() > 0.5
    for kw in (dict(armed=False), dict(active=False)):
        P3 = GH.Predictor()
        for _ in range(60):
            P3.step([0, 0, 0], [0.9, 0.45, 0], u, u)
        f = P3.step([0, 0, 0], [0.9, 0.45, 0], u, u, **kw)
        assert np.all(f.viz == 0) and np.all(f.dlift == 0) and np.all(f.yaw == 0)     # immediately, no decay
        f = P3.step([0, 0, 0], [0.9, 0.45, 0], u, u)                  # the next live tick restarts from 0, not from the old value
        assert f.viz[0] < 0.3
    P.reset()
    assert np.all(P._n == 0) and all(v["req"] == 0 and v["perm"] == 0 for v in P.viz_state().values())


def test_requested_and_permitted_are_independent_and_do_not_change_the_shield_flags():
    P = GH.Predictor(tau=1e-9, viz_tau=1e-9)           # tau: ghost smoothing off so the ghost pose is the raw prediction
    u = np.array([0.6, 0.0, 0.0])
    z = np.zeros(3)
    f = P.step([0, 0, 0], [0, 0, 0], u, z, interv=0.67)
    assert f.viz[0] > 0.2 and f.viz[6 + 0] == 0.0                     # requested high, permitted 0
    assert f.warn and f.alpha > 0                                     # ghost semantics unchanged by the viz
    assert np.array_equal(f.u_op, u) and np.array_equal(f.u_safe, z)
    P2 = GH.Predictor(viz_tau=1e-9)
    g = P2.step([0, 0, 0], [0, 0, 0], u, u)
    assert g.viz[0] == g.viz[6] and g.alpha == 0 and not g.warn       # pass-through: equal magnitudes, ghost hidden
    assert np.allclose(f.ghost, GH.se2_compose(np.zeros(3), GH.se2_compose(GH.se2_inv(GH.rollout([0, 0, 0], z)), GH.rollout([0, 0, 0], u))))


def test_lift_and_yaw_channels_and_vector_roundtrip():
    P = GH.Predictor(viz_tau=1e-9)
    f = P.step([0, 0, 0], [0, 0, 0], [0, 0, 1.2], [0, 0, 0.3], lift=(0.1, 0.0, 0.12, 0.0))
    assert f.viz[1] > f.viz[6 + 1] > 0 and abs(f.yaw[0]) > abs(f.yaw[1]) > 0
    assert f.viz[2] > 0 and f.viz[6 + 2] == 0 and f.dlift[0] > 0 and f.dlift[1] == 0
    v = f.to_vec()
    assert v.shape == (GH.G_LEN,)
    g = GH.GhostFrame.from_vec(v)
    assert np.allclose(g.viz, f.viz) and np.allclose(g.yaw, f.yaw) and np.allclose(g.dlift, f.dlift) and np.allclose(g.hand, f.hand)


def test_step_does_not_mutate_inputs():
    P = GH.Predictor()
    pose, v, uo, us = np.array([1.0, 2, 0.3]), np.array([0.2, 0, 0.1]), np.array([0.6, 0, 0.2]), np.array([0.1, 0, 0])
    mag = (np.ones((2, 3, 2)) * 0.01, np.ones((2, 2, 3)) * 0.01)
    snap = [x.copy() for x in (pose, v, uo, us, mag[0], mag[1])]
    P.step(pose, v, uo, us, lift=(0.1, 0.0, 0.1, 0.0), arm_viz=mag)
    assert all(np.array_equal(a, b) for a, b in zip(snap, (pose, v, uo, us, mag[0], mag[1])))


# ---------------------------------------------------------------------------------------------------------- real model
@pytest.fixture(scope="module")
def sim():
    from world_model.v2.backends.house.teleop.sim import TeleopSim
    return TeleopSim("h5", grasped=True, seed=0, with_people=False)


def test_arm_intent_magnitudes_and_references(sim):
    AI = GH.ArmIntent(sim.of, iters=4)
    ref = AI.refs()
    assert "MODEL" in ref["arm_l"]["source"] and ref["arm_l"]["value"] > ref["tray"]["value"]
    st = (sim.of.qL.copy(), sim.of.dp.copy(), sim.of.dR.copy(), sim.d.qpos.copy())
    z = np.zeros(6)
    out = AI.intent(z, z)
    assert np.all(out["viz"][0] == 0) and np.all(out["dq"] == 0)
    jog = np.array([0.08, 0, 0, 0, 0, 0.15])
    out = AI.intent(jog, 0.25 * jog)
    mag, hand = out["viz"]
    assert mag.shape == (2, 3, 2) and hand.shape == (2, 2, 3)
    assert np.all(mag[0] > mag[1]) and np.all(mag[1] > 0)
    assert abs(mag[0, 2, 0] - GH.JOG_V_MAX * GH.H_LOOK) < 1e-6          # tray translation = full jog x H (no clamp active at the hold pose)
    assert abs(mag[0, 2, 1] - GH.JOG_W_MAX * GH.H_LOOK) < 1e-6
    assert np.abs(out["dq"]).max() > 0.001
    assert all(np.array_equal(a, b) for a, b in zip(st, (sim.of.qL, sim.of.dp, sim.of.dR, sim.d.qpos)))
    # the magnitudes feed the predictor: requested > permitted on the arm / tray channels
    P = GH.Predictor(viz_tau=1e-9, arm_ref=ref)
    f = P.step(sim.pose(), [0, 0, 0], [0, 0, 0], [0, 0, 0], arm_viz=out["viz"])
    assert f.viz[3] > f.viz[6 + 3] > 0 and f.viz[5] > f.viz[6 + 5] > 0 and np.all(f.viz <= 1)


def test_drawer_draws_arrows_without_ghost_and_never_writes_mjdata(sim):
    import mujoco
    m, d = sim.m, sim.d
    q0, qv0, c0 = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()
    mp0, mq0 = d.mocap_pos.copy(), d.mocap_quat.copy()
    r = mujoco.Renderer(m, 120, 160, max_geom=20000)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (sim.base.x, sim.base.y, 0.8)
    cam.distance, cam.elevation, cam.azimuth = 2.4, -25.0, math.degrees(sim.base.yaw)
    Dr = GH.Drawer(m)
    AI = GH.ArmIntent(sim.of, iters=4)
    P = GH.Predictor(viz_tau=1e-9, arm_ref=AI.refs())
    jog = np.array([0.08, 0, 0, 0, 0, 0.15])
    uo, us = np.array([0.9, 0.45, 1.2]), np.array([0.5, 0.2, 0.4])
    f = P.step(sim.pose(), [0, 0, 0], uo, us, lift=(sim.lift_h, 0.0, 0.12, 0.05), arm_viz=AI.intent(jog, 0.5 * jog)["viz"])
    assert f.viz.max() > 0.3
    r.update_scene(d, camera=cam)
    n0 = r.scene.ngeom
    g_off = GH.GhostFrame.from_vec(f.to_vec())
    g_off.alpha = 0.0                                                   # ghost hidden, magnitudes still drawn
    added = Dr.add(r.scene, d, g_off)
    assert r.scene.ngeom == n0 + added and 4 <= added <= 40, added      # extra geoms per frame: arrows only
    assert all(r.scene.geoms[i].category == mujoco.mjtCatBit.mjCAT_DECOR for i in range(n0, n0 + added))
    r.update_scene(d, camera=cam)
    assert Dr.add(r.scene, d, GH.GhostFrame()) == 0                     # all magnitudes zero: nothing drawn
    assert Dr.add(r.scene, d, None) == 0
    r.update_scene(d, camera=cam)
    g_on = GH.GhostFrame.from_vec(f.to_vec())
    g_on.alpha = 1.0
    both = Dr.add(r.scene, d, g_on)
    assert both > added                                                 # ghost copy + the same arrows
    r.render()
    assert np.array_equal(d.qpos, q0) and np.array_equal(d.qvel, qv0) and np.array_equal(d.ctrl, c0)
    assert np.array_equal(d.mocap_pos, mp0) and np.array_equal(d.mocap_quat, mq0)
    r.close()
