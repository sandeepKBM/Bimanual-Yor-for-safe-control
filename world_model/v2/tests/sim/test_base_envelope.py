"""adapters/base_envelope vs the compiled swerve scene (SIMULATION ONLY, CPU)."""
import mujoco
import numpy as np
import pytest

from world_model.v2.backends import base_envelope as BE
from world_model.v2.backends import base_tip_model as BT
from world_model.v2.core.worlds import objects as OB
from world_model.v2.backends.scenes import contents as SC
from world_model.v2.checks import base_motion as BM

TASK = "box_behind"        # 11-21: the welded behind task (the nominal tray default hold refuses, claw-vs-mug 5 mm); tray-specific rows keep the tray below


def _assert_cup_refusal(exc):
    """11-21 (user ruling, claw-vs-mug 5 mm kept): the nominal tray's default hold refuses; evidence = category 'cup', a cup geom in the pair, best clearance < 5 mm."""
    ev = exc.evidence
    assert ev["category"] == "cup" and any("cup" in g for g in ev["pair"]) and ev["clear_best_m"] < 0.005


def _pm(env, a_b, al, w2):
    """independent Newton-Euler of the arm bodies: sum m J_com^T a (point masses), rigid motion about the rotation centre."""
    m, d = env.m, env.d
    out = {s: np.zeros(7) for s in env.arms}
    for b in range(1, m.nbody):
        if m.body_mass[b] <= 0:
            continue
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacBodyCom(m, d, jp, jr, b)
        a = env._accel_at(d.xipos[b], a_b, al, w2)
        for s in env.arms:
            out[s] += m.body_mass[b] * jp[:, env.da[s]].T @ a
    return out


def test_arm_id_matches_point_mass_newton_euler_and_is_affine():
    env = BE.envelope(TASK)
    z = env.arm_id((0, 0), 0, 0)
    for case in (((1.0, 0.0), 0, 0), ((0.5, -0.7), 0.3, 0.4), ((0, 0), 1.57, 2.46)):     # incl. centrifugal (needs mj_comVel)
        r, p = env.arm_id(*case), _pm(env, *case)
        for s in env.arms:
            assert np.allclose(r[s] - z[s], p[s], atol=0.02 + 0.03 * np.abs(p[s]))
    ex = [env.arm_id(c[0], c[1], c[2]) for c in (((1, 0), 0, 0), ((0, 1), 0, 0), ((0, 0), 1, 0), ((0, 0), 0, 1))]
    r = env.arm_id((0.3, -0.2), 0.5, 0.7)
    for s in env.arms:
        lin = z[s] + 0.3 * (ex[0][s] - z[s]) - 0.2 * (ex[1][s] - z[s]) + 0.5 * (ex[2][s] - z[s]) + 0.7 * (ex[3][s] - z[s])
        assert np.allclose(r[s], lin, atol=1e-9)


def test_static_load_split_balances_object_weight():
    env = BE.envelope(TASK)
    v = (1.8, np.array([0.0, 0.0, 0.03]))
    wr = env.claw_wrenches(v, (0, 0), 0.0, 0.0)
    assert sum(F[2] for F, _ in wr.values()) == pytest.approx((env.m_e + 1.8) * OB.G, rel=1e-9)
    assert sum(F[:2].sum() for F, _ in wr.values()) == pytest.approx(0.0, abs=1e-9)


def test_constants_match_sources():
    assert BE.MU_CUP == SC.TrayWorld().cup_mu
    from world_model.v2.robots.nero_arm import config as C
    env = BE.envelope(TASK)
    assert np.allclose(env.tau_lim, C.tau_limit()) and env.F_cap == pytest.approx(25.0155, abs=1e-3)
    g = BE.mug_geom(TASK)
    assert BM.ratio_limits(g)["spill"] * BM.G == pytest.approx(OB.cup_spill_limit(OB.CUP["D"], OB.CUP["H"], OB.CUP["H"] - OB.CUP["freeboard_min"]))
    assert g.zc_max == pytest.approx(OB.CUP["H"] / 2) and BM.ratio_limits(g)["slide"] < BM.ratio_limits(g)["tip"]


def test_tray_rows_refuse_at_the_hold_on_the_nominal_tray():
    """11-21: the default hold of the nominal tray refuses (claw-vs-mug 5 mm),
    so neither the tray torque row nor the open (spill) row can be built; the box rows below are unchanged."""
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.backends.carry.nyu_hold import GraspUnreachable
    w = SM.task_world("tray6", None)
    with pytest.raises(GraspUnreachable) as e:
        BT.true_contents("tray6_behind", w)
    _assert_cup_refusal(e.value)
    with pytest.raises(GraspUnreachable) as e:
        BE.open_row("tray6_behind", 0.25, "measured")
    _assert_cup_refusal(e.value)


def test_rows_on_g0b_heavy_box():
    """command 0.25, measured: heavy box refused on the static claw load (1.21; sim 1.18)."""
    from world_model.v2.envs.table_behind import worlds as SM
    wb = SM.task_world("box", SM.heaviest_seed(task="box")[1])
    rb = BE.torque_row("box_behind", BT.true_contents("box_behind", wb), 0.25, "measured", world=wb)
    assert not rb.ok and rb.worst["binding"] == "claw_Fz" and 1.0 - rb.margin == pytest.approx(1.18, abs=0.06)


def _zero_accs():
    from world_model.v2.checks.base_tip import Accel
    return {"line": Accel(a_lin=0.0, source="measured", n=1), "turn": Accel(alpha=0.0, w=0.0, source="measured", n=1)}


def test_claw_dynamic_static_equals_lever_split_and_is_monotone_in_command():
    """USER 11-22: claw_dynamic at a = 0 is the static two-claw lever split M g (g_y + |y_c|) / (2 g_y) (claws at the EE grasp sites); the margin never rises from command 0.25 to 0.5 (the measured boxes grow)."""
    env = BE.envelope(TASK)
    P = np.array([[0.0, 0.0, 0.055]])
    cont = OB.Contents(3.0, 3.0, P)
    r0 = BM.claw_dynamic_row(env, cont, _zero_accs())
    pl, pr = env.p_claw["left"], env.p_claw["right"]
    gy = 0.5 * np.linalg.norm((pl - pr)[:2])
    u = (pl - pr)[:2] / (2 * gy)
    pc = env.Ro @ P[0] + env.o
    M = env.m_e + 3.0
    yc = float((env.m_e * (env.p_e - env.o)[:2] + 3.0 * (pc - env.o)[:2]).dot(u) / M + (env.o[:2] - 0.5 * (pl + pr)[:2]).dot(u))
    assert r0.worst["Fz_N"] == pytest.approx(M * OB.G * (gy + abs(yc)) / (2 * gy), abs=1e-3) and r0.worst["Fz_N"] == pytest.approx(r0.worst["Fz_static_N"], abs=1e-3)
    m = [BE.claw_row(TASK, cont, x, "measured").margin for x in (0.25, 0.5)]
    assert m[0] >= m[1] and m[0] <= r0.margin + 1e-12
    r1 = BE.claw_row(TASK, cont, 1.0, "measured")                                 # command 1.0 is not usable on the card: no box, so the row is MISSING
    assert BT.accels(1.0, "measured") is None and r1.guarantee == "missing" and not r1.ok


def test_pick_command_names_claw_dynamic_for_a_4p5_kg_centre_load():
    """production pin (USER 11-22): pick_command carries a claw_dynamic row per command; a 4.5 kg centre reading (static 23.3 N per claw vs the 25.0 N cap) is refused on it at the command where it exceeds the cap
    (a lower command or None), with the margin and the row name in the evidence."""
    cont = OB.Contents(4.5, 4.5, np.array([[0.0, 0.0, 0.055]]))
    spec = type("S", (), {"contents": cont})()
    lvl, rows = BE.pick_command(TASK, spec, (0.25, 0.5), "measured")
    assert all("claw_dynamic" in rows[L] for L in rows)
    refused = [L for L in rows if not rows[L]["claw_dynamic"].ok]
    assert refused, "4.5 kg centre must exceed the cap at some command"
    assert lvl is None or (lvl < min(refused) and all(x.ok for x in rows[lvl].values()))
    r = rows[refused[0]]["claw_dynamic"]
    assert r.margin < 0 and "per-claw |Fz|" in r.why and r.worst["Fz_N"] > r.worst["F_cap_N"]
    light = BE.pick_command(TASK, type("S", (), {"contents": OB.Contents(0.5, 0.5, np.array([[0.0, 0.0, 0.055]]))})(), (0.25, 0.5), "measured")[1]
    assert all(light[L]["claw_dynamic"].ok for L in light)
