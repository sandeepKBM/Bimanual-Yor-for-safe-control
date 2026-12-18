"""A2 (weigh_com) in simulation: (1) `prior` reproduces the pre-A2 verdicts (golden made from commit 3bcb4c8a, the official nominal world 2 plan); (2) the envelope's claw Fz override;
(3) the probe with weigh_com = xy on a box_stand world: the box holds the sim-truth contents COM, `prior` does not change the probe.  SIMULATION ONLY (slow: about 3 minutes)."""
import dataclasses
import json
import pathlib

import numpy as np
import pytest

from world_model.v2.core import results as RESULTS

OFFICIAL = pathlib.Path(RESULTS.OFFICIAL_STAND_NOMINAL_W02_HPP)      # the HPP solution of the official run's nominal world 2
GOLDEN = pathlib.Path(__file__).parent / "data" / "weigh_com_prior_golden.json"
INTERVALS = [(0.5, 5.0), (1.0991, 1.3069), (3.1603, 3.3786)]          # the whole prior; the official nominal world 2's probed interval; world 1 of the drawn run (refused there)
pytestmark = pytest.mark.skipif(not OFFICIAL.exists(), reason="the official run folder is not mounted")


def rnd(o):
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 10)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return rnd(o.tolist())
    return o


@pytest.fixture(scope="module")
def plan():
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.core import base_box as BX
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.planners import hpp_plan as HP
    from world_model.v2.planners import hpp_planner as HPL
    from world_model.v2.runs import hpp_wb_smoke as HW
    _, w = behind_world("box_stand", 2, nominal=True)
    parts, _ = HW.load_solution(OFFICIAL)
    cmd = BX.ROUTE_CMD
    segs, _ = HP.segments(parts, HW._limits(cmd), a_plan=HPL.A_PLAN_DEFAULT, cmd=cmd)
    fq = {sg.meta["part"]: sg.meta.get("full_q") for sg in segs if sg.meta.get("full_q") is not None}
    crate_rest, crate_end = np.asarray(fq["P1"][0][-7:], float), np.asarray(fq["P3"][-1][-7:], float)
    jg = parts["G2"]["q"][-1]
    ps, be = HS.path_samples({n: parts[n]["q"] for n in ("P1", "P2", "P3")}, w, crate_rest, crate_end, float(jg[2]))
    return dict(w=w, parts=parts, segs=segs, cmd=cmd, ps=ps, be=be, jg=jg, crate_rest=crate_rest)


def test_prior_verdicts_equal_the_pre_a2_golden(plan):
    """static admission + the base rows of the three intervals, weigh_com = prior (meas None everywhere): identical (to 1e-10) to the numbers the code before A2 gave."""
    from world_model.v2.backends import base_envelope as BE
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.core import tasks as TK
    from world_model.v2.core.config import config
    assert config().weigh_com == "prior"
    gold = json.loads(GOLDEN.read_text())
    assert gold["cmd"] == plan["cmd"]
    bt = TK.fixed_task("box_stand")
    poses = HS.held_poses(plan["segs"])
    for lo, hi in INTERVALS:
        st = HS.admit("box_stand", plan["w"], lo, hi, plan["ps"], plan["be"])
        spec = PR.interval_spec(bt, lo, hi, world=plan["w"])
        best, rows = BE.pick_command_held("box_stand", spec, poses, (plan["cmd"],), "measured", world=plan["w"])
        got = rnd(dict(static=dict(action=st["action"], a_admit=st["a_admit"], u_nom=st["u_nom"], rows=st.get("rows")),
                       base=dict(best=best, rows={k: dataclasses.asdict(r) for k, r in rows[plan["cmd"]].items()})))
        assert got == gold["intervals"][f"{lo}-{hi}"], f"interval {lo}-{hi} differs from the pre-A2 golden"


def test_envelope_claw_fz_is_the_lever_model_plus_the_measured_residual_scaled_by_the_vertical_acceleration(plan):
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.core.worlds import objects as OB
    pw = plan["w"]
    spec = PR.interval_spec("box_stand", 0.5, 4.0, world=pw)
    env = HS.rest_envelope(pw, plan["jg"], plan["be"].R0, spec)
    c = OB.boxed(3.0, 3.0).contents
    u0, d0 = env.worst(c, ["p0"], 0.0, "two_lever")
    cm = OB.Contents(3.0, 3.0, c.P, c.labels, OB.Measured(com_box=((0, 0, 0), (1, 1, 1)), eps_lever_N=2.0))
    u1, d1 = env.worst(cm, ["p0"], 0.0, "two_lever")
    assert {k: round(v - d0["Fz"][k], 3) for k, v in d1["Fz"].items()} == {"left": 2.0, "right": 2.0} and u1 >= u0
    u2, d2 = env.worst(cm, ["p0"], 0.5, "two_lever")                                       # the acceleration box's worst corner is +a_z: (model + eps) x (g + a)/g
    u2b, d2b = env.worst(c, ["p0"], 0.5, "two_lever")
    assert d2["Fz"]["right"] - d2b["Fz"]["right"] == pytest.approx(2.0 * (9.81 + 0.5) / 9.81, abs=2e-3)
    u3, _ = env.worst(OB.Contents(3.0, 3.0, c.P, c.labels, OB.Measured(com_box=((0, 0, 0), (1, 1, 1)))), ["p0"], 0.0, "two_lever")
    assert u3 == u0                                                                         # a COM box alone leaves the envelope as it was (P is what changes)
    assert env.worst(c, ["p0"], 0.0, "one")[0] == env.worst(OB.Contents(3.0, 3.0, c.P, c.labels, OB.Measured(eps_lever_N=1.0)), ["p0"], 0.0, "one")[0]     # the residual only in the two_lever mode


CASE = dict(id="t_xy", kg=2.3, xy=[0.04525, 0.0539], half=[0.04, 0.06, 0.05], noise=False, seed=5)


def _open_probe(plan, weigh_com, eps=(0.004, 0.012)):
    """the A1 harness set-up (runs/probe_com_study._run_case) up to the probe: grasp the crate, the production claw_guard probe with the given weigh_com; -> (ep, pr, why, e)."""
    import dataclasses as dc

    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import carry as CR
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.backends.strict_claw import install as strict_claw
    from world_model.v2.core import tasks as TK
    from world_model.v2.envs.table_behind.worlds import behind_world
    from world_model.v2.robots.nero_arm.travel_pose import tucked_q
    from world_model.v2.runs.carry import hpp_carry as HC
    td, bt = TK.task("box_stand"), TK.fixed_task("box_stand")
    _, w = behind_world("box_stand", 2, nominal=True)
    w = dc.replace(w, contents_kg=CASE["kg"], contents_xy=tuple(CASE["xy"]), contents_half=tuple(CASE["half"]))
    strict_claw()
    ep = CR.CarryEpisode(w, base=td.base, goal_support=td.goal_support, start="free", hold_q=tucked_q(), claw_open=1.0, m_hat=0.0)
    jg = plan["jg"]
    for sg in plan["segs"]:
        if sg.meta["part"] in ("G0", "G1", "G2"):
            ep.run_phases(sg.meta["phases"])
        elif sg.meta["part"] == "weld_on":
            assert not HC.close_grasp(ep, {"left": jg[4:11], "right": jg[11:18]}, dict(hpp={}))
            break
    cal = PR.load_calib(PR.default_calib("claw_guard"), "claw_guard")["eps"]
    rest = HS.rest_envelope(w, jg, plan["be"].R0, PR.interval_spec(bt, *PR.prior_contents(bt)))
    stand = dict(zip(PR.COM_EPS_KEYS + tuple(PR.COM_EPS_Z.values()), tuple(eps) + (0.0, 0.0)), EPS_LEVER_N=3.0)      # test stand-ins (the real values are the n=20 calibration's)
    PR._com_calib = lambda task, need=PR.COM_EPS_KEYS: {k: (stand[k], "test stand-in") for k in need}
    extra = {} if weigh_com == "prior" else dict(weigh_com=weigh_com, frame=HC.com_frame(plan["segs"], plan["w"], "box_stand"))
    with PR.rest_pose(rest, tag=f"t_wc:{weigh_com}"):
        pr = PR.make_probe(ep, bt, float(cal["EPS_LO"]), float(cal["EPS_FREE"]), rng=np.random.default_rng(CASE["seed"]), noise=False, adaptive=True, **extra)
        why = pr.run(M_stop=None)
    return ep, pr, why, PR.empty_mass(bt)


def test_probe_xy_box_holds_the_true_contents_com_and_prior_is_unchanged(plan, monkeypatch):
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.runs import probe_com_study as S
    monkeypatch.setattr(PR, "_com_calib", PR._com_calib)                                   # restored after the test (the helper replaces it)
    ep0, pr0, why0, e = _open_probe(plan, "prior")
    assert why0 == "free" and pr0.com is None and pr0.measured() is None and "com" not in (pr0.summary or {})
    ep1, pr1, why1, _ = _open_probe(plan, "xy")
    assert why1 == "free"
    assert [r["L"] for r in pr0.rungs] == [r["L"] for r in pr1.rungs] and pr0.probe_time_s == pr1.probe_time_s       # the xy option adds no motion, no hold, no read to the ladder
    com = pr1.com
    assert com["box"] is not None and com["method"] == "xy" and com["eps"]["EPS_COM_LAT"]["value"] == 0.004
    pi, c_obj = S._pi_true(ep1)                                                            # the sim-truth contents COM in the object frame (diagnostic)
    lo, hi = np.array([v if v is not None else -np.inf for v in com["box"][0]]), np.array([v if v is not None else np.inf for v in com["box"][1]])
    assert np.all(lo[:2] <= c_obj[:2] + 1e-9) and np.all(c_obj[:2] <= hi[:2] + 1e-9), (lo, hi, c_obj)
    m = pr1.measured()
    assert m.eps_lever_N == 3.0 and m.com_box is not None
    from world_model.v2.core.worlds import objects as OB
    sp = OB.boxed(0.5, 4.0, meas=m)
    assert sp.contents.P[:, :2].max() < OB.boxed(0.5, 4.0).contents.P[:, :2].max()          # a smaller COM set than the whole interior
    json.dumps(com)                                                                         # the record is plain json


# ---- step 4: the height probe motions (one box_stand world each)
def _height_case(plan, opt):
    ep, pr, why, e = _open_probe(plan, opt)
    assert why == "free"
    return ep, pr, pr.com["height"]


def test_tilt_motion_is_admitted_at_the_tilted_pose_clear_of_the_support_and_returns(plan):
    from world_model.v2.backends.carry import probe as PR
    ep, pr, h = _height_case(plan, "xy_tilt")
    assert "error" not in h, h
    for ax in ("x", "y"):
        m = h["tilt"][ax]
        assert m["status"] == "ok", m
        assert PR.PC.TILT_MIN_DEG <= m["theta_deg"] <= 2.5 + 1e-9 and m["admission"]["u"] <= 1.0
        assert m["admission"]["kind"] == "tilt" and m["admission"]["a_lin_peak"] <= PR.A_CMD + 1e-9          # review 3: the angular acceleration is inside the bound by construction
        assert m["admission"]["u_model_at_pose"] > 0.0 and m["pitch_bound_deg"] == PR.PITCH_BOUND_DEG
        iv = m["z_total_iv"]
        assert iv is not None and iv[0] <= iv[1]
        assert abs(m["err_z_m"]) < 0.5 * (iv[1] - iv[0]) + 1e-6                          # the noise-free point estimate's model error is inside the (noise-bound) interval's half-width
        assert abs(m["theta_meas_deg"] - m["theta_cmd_deg"]) < 0.2 and m["return_mm"] < PR.RETURN_TOL_MM and m["return_deg"] < PR.RETURN_TOL_DEG      # reached the commanded tilt (encoders), and back
    assert not ep.track["viol"]
    assert pr.com["box"] is not None


def test_accel_motion_peak_is_at_most_the_assumed_limit_and_returns(plan):
    from world_model.v2.backends.carry import probe as PR
    ep, pr, h = _height_case(plan, "xy_accel")
    assert "error" not in h, h
    for ax in ("x", "y"):
        m = h["accel"][ax]
        assert m["status"] == "ok", m
        assert abs(m["a_plus"]) <= 0.3 + 1e-3 and abs(m["a_minus"]) <= 0.3 + 1e-3 and m["a_plus"] * m["a_minus"] < 0
        assert m["a_peak_cmd"] <= 0.3 and m["a_peak_meas"] <= 0.3 and m["admission"]["kind"] == "accel" and m["admission"]["u"] <= 1.0
        assert m["z_total_iv"] is not None and m["return_mm"] < PR.RETURN_TOL_MM
    assert not ep.track["viol"]


def test_a_motion_that_does_not_return_falls_back_to_the_xy_box(plan, monkeypatch):
    from world_model.v2.backends.carry import probe as PR
    monkeypatch.setattr(PR, "RETURN_TOL_MM", 1e-4)                                        # no real motion returns this exactly
    ep, pr, h = _height_case(plan, "xy_tilt")
    assert h["z_total_iv"] is None and h["gate_failed"] and all(m["status"] == "no_return" for m in (h["tilt"]["x"], h["tilt"]["y"]))
    assert pr.com["box"] is not None and pr.com["box"][0][2] is None and pr.com["box"][1][2] is None            # the xy box, no height


def test_pose_envelope_at_the_current_pose_is_the_rest_envelope(plan):
    from world_model.v2.backends import hpp_static as HS
    from world_model.v2.backends.carry import probe as PR
    from world_model.v2.core import tasks as TK
    from world_model.v2.core.worlds import objects as OB
    from world_model.v2.runs.carry import hpp_carry as HC
    ep, pr, why, e = _open_probe(plan, "xy")
    bt = TK.fixed_task("box_stand")
    rest = HS.rest_envelope(plan["w"], plan["jg"], plan["be"].R0, PR.interval_spec(bt, *PR.prior_contents(bt)))
    with PR.rest_pose(rest, tag="t_pose"):
        fr = HC.com_frame(plan["segs"], plan["w"], "box_stand")
        env = pr._pose_envelope(pr._q_cmd(), np.eye(3), fr)
        c = max(pr.M_hi - PR.empty_mass(bt), 0.0)
        cont = OB.Contents(c, c, PR.interval_spec(bt, *PR.prior_contents(bt)).contents.P, {})
        for a in (0.0, 0.3):
            assert env.worst(cont, ["m"], a, "two_lever")[0] == pytest.approx(rest.worst(cont, ["p0"], a, "two_lever")[0], abs=1e-5)      # the arm-frame mapping and the pose rebuild are exact at no motion
        assert abs(env.psi_arm_world) < 0.2


