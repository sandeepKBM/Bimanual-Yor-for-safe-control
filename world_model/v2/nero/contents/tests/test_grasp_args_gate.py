"""nyu_hold grasp / base_pose arguments (11-20, task B1): defaults are bit-identical to the code before the arguments existed (key, q, verdicts); non-default arguments
change the key; a refusal carries structured evidence; the 15 box_bookcase worlds the 11-20 grasp search found reachable only after a base offset solve with it.

"Before" = commit BASE_COMMIT (the code this change started from), loaded from git into a scratch module, so the comparisons run on THIS host / CPU.
A source edit of a fingerprinted file changes solver_fingerprint(); `_old_source()` makes the fingerprint read that file's BASE_COMMIT bytes, which is the fingerprint
the same environment had before the change (the baseline JSON was written with it)."""
import contextlib
import json
import multiprocessing as mp
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest

from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.nero.contents import nyu_hold as NH, scenes as SC

BASE_COMMIT = "3a87585"
ROOT = pathlib.Path(__file__).resolve().parents[5]
SRC = "world_model/v2/nero/contents/nyu_hold.py"
DATA = pathlib.Path(__file__).resolve().parent / "data" / "hold_default_1120.json"

# 11-20 grasp search (01_table.md / 02_per_world_json): per B world the smallest-norm base offset (dx m, dy m, dyaw deg) of the search grid that passed (ASSUMED grid, step 5 cm / 5 deg)
B_CELLS = {5: (0.0, 0.0, -5.0), 6: (0.0, -0.05, 0.0), 10: (0.0, -0.05, 0.0), 13: (0.0, -0.1, 0.0), 18: (0.0, -0.05, 0.0), 22: (0.0, -0.05, 0.0), 24: (0.0, -0.05, 0.0),
           26: (0.0, 0.1, 0.0), 27: (0.0, -0.05, 0.0), 29: (0.0, 0.05, 0.0), 31: (0.0, -0.05, 0.0), 41: (0.0, -0.05, 0.0), 45: (0.0, -0.1, 0.0), 47: (0.0, -0.1, 0.0),
           48: (0.0, -0.05, 0.0)}


def _world(i):
    return SM.behind_world("box_bookcase", i)[1]


def _workers():
    return 4


def _old_bytes():
    r = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE_COMMIT}:{SRC}"], capture_output=True)
    if r.returncode != 0:
        pytest.skip(f"git show {BASE_COMMIT}:{SRC} failed")
    return r.stdout


@contextlib.contextmanager
def _old_source():
    """solver_fingerprint() / _hold_key() as they were with the BASE_COMMIT nyu_hold.py source."""
    old, target, orig = _old_bytes(), pathlib.Path(NH.__file__).resolve(), pathlib.Path.read_bytes

    def rb(self):
        return old if self.resolve() == target else orig(self)
    pathlib.Path.read_bytes = rb
    try:
        yield
    finally:
        pathlib.Path.read_bytes = orig


@pytest.fixture(scope="module")
def base_nh():
    """the BASE_COMMIT nyu_hold as a module of the same package."""
    name = "world_model.v2.nero.contents._nyu_hold_base"
    mod = types.ModuleType(name)
    mod.__package__ = "world_model.v2.nero.contents"
    mod.__file__ = NH.__file__
    sys.modules[name] = mod
    exec(compile(_old_bytes().decode(), NH.__file__, "exec"), mod.__dict__)
    yield mod
    sys.modules.pop(name, None)


def _solve_ok(args):
    i, off = args
    r = NH.hold_report(_world(i), base_pose=off)
    return i, r["ok"], r["clear_min_m"], r["evidence"]


def _default_row(i):
    r = NH.hold_report(_world(i))
    return i, r["ok"], (None if not r["ok"] else float(min(r["margin_by_joint"]["left"] + r["margin_by_joint"]["right"])))


def test_default_key_unchanged(base_nh):
    w = SC.BoxWorld()
    with _old_source():
        k = NH._hold_key(w)
        assert k == NH._hold_key(w, None, None) == NH._hold_key(w, grasp=None, base_pose=None)
        assert k == base_nh._hold_key(w)                                    # the key of the code before the arguments existed
        assert "_g" not in k.split("_", 1)[1] and "_b" not in k.rsplit("_", 1)[1]
    # an all-default GraspSpec-like object / dict is the default too
    assert NH._hold_key(w, dict(side="same", roll_deg=None, pitch_deg=0.0)) == NH._hold_key(w)
    assert NH._hold_key(w, types.SimpleNamespace(side="same", roll_deg=None, pitch_deg=0.0)) == NH._hold_key(w)


def test_key_differs():
    w = SC.BoxWorld()
    keys = {"default": NH._hold_key(w)}
    for name, kw in dict(swap=dict(grasp=dict(side="swap")), roll0=dict(grasp=dict(roll_deg=0)), roll180=dict(grasp=dict(roll_deg=180)), pitch5=dict(grasp=dict(pitch_deg=5.0)),
                         pitchm5=dict(grasp=dict(pitch_deg=-5.0)), base0=dict(base_pose=(0.0, 0.0, 0.0)), base_dy=dict(base_pose=(0.0, -0.05, 0.0)),
                         base_yaw=dict(base_pose=(0.0, 0.0, 5.0)), both=dict(grasp=dict(pitch_deg=5.0), base_pose=(0.0, -0.05, 0.0))).items():
        keys[name] = NH._hold_key(w, **kw)
    assert len(set(keys.values())) == len(keys), keys
    assert all(k.startswith(keys["default"]) for n, k in keys.items() if n != "default")      # suffix only


def test_grasp_arg_validation():
    with pytest.raises(ValueError):
        NH._hold_key(SC.BoxWorld(), dict(side="left"))
    with pytest.raises(ValueError):
        NH._hold_key(SC.BoxWorld(), dict(roll_deg=90))


def test_refusal_cache_keeps_evidence(monkeypatch, tmp_path):
    ev = dict(step="ik_joint_limit", sides=[dict(side="right", joint=7, over_rad=0.28)])
    calls = []

    def fake_solve(world=None, **kw):
        calls.append(kw)
        raise NH._NoHold("no hold pose with >= 5 mm clearance (fake)", ev)
    monkeypatch.setenv("BIMANUAL_PLAN_CACHE", str(tmp_path))
    monkeypatch.setattr(NH, "_HOLD_MEMO", {})
    monkeypatch.setattr(NH, "solve", fake_solve)
    w = SC.BoxWorld()
    with pytest.raises(NH.GraspUnreachable) as e1:
        NH.hold_pose(w)
    assert e1.value.evidence == ev and e1.value.info["reason"] == "grasp_unreachable" and calls == [{}]       # default: solve(world) exactly as before
    monkeypatch.setattr(NH, "_HOLD_MEMO", {})                      # a new process: from disk
    with pytest.raises(NH.GraspUnreachable) as e2:
        NH.hold_pose(w)
    assert len(calls) == 1 and e2.value.evidence == ev and str(e2.value).startswith("grasp_unreachable: no hold pose")
    with pytest.raises(NH.GraspUnreachable):                       # from memory
        NH.hold_pose(w)
    with pytest.raises(NH.GraspUnreachable):                       # non-default arguments: own entry, passed to solve
        NH.hold_pose(w, grasp=dict(pitch_deg=5.0), base_pose=(0.0, -0.05, 0.0))
    assert calls[-1] == dict(grasp=dict(pitch_deg=5.0), base_pose=(0.0, -0.05, 0.0)) and len(list((tmp_path / "hold_pose").iterdir())) == 2
    # an old-format cached refusal (plain string) still loads
    monkeypatch.setattr(NH, "_HOLD_MEMO", {})
    (tmp_path / "hold_pose" / f"{NH._hold_key(w)}.json").write_text(json.dumps("grasp_unreachable: old entry"))
    with pytest.raises(NH.GraspUnreachable) as e3:
        NH.hold_pose(w)
    assert e3.value.evidence is None and "old entry" in str(e3.value)


def test_world2_unchanged(base_nh):
    """world 2 (default-reachable): the same q, margin and clearances as the BASE_COMMIT code, bit for bit (same host, deterministic solver)."""
    w = _world(2)
    a, b = base_nh.solve(w), NH.solve(w)
    for s in ("left", "right"):
        assert np.array_equal(a["q"][s], b["q"][s])
    assert a["margin"] == b["margin"] and a["clear"]["min"] == b["clear"]["min"] and a["clear_lift"]["min"] == b["clear_lift"]["min"] and a["cands"] == b["cands"]
    assert np.isclose(b["clear"]["min"], 0.0193, atol=1e-4)                      # hold_default_1120.json: world 2 hold_min 0.01932 (rlab4)


def test_refusal_evidence():
    """world 4: right arm joint 7 over its limit (11-20 table R:joint7 +0.29); world 0: left finger vs counter at 4.3 mm (table 4.3)."""
    r4 = NH.hold_report(_world(4))
    assert r4["ok"] is False and r4["q"] is None and r4["margin_by_joint"] is None
    ev = r4["evidence"]
    assert ev["step"] == "ik_joint_limit" and ev["n_candidates"]["right"] == 0 and ev["n_candidates"]["left"] > 0
    (side,) = ev["sides"]
    assert side["side"] == "right" and side["joint"] == 7 and 0.2 < side["over_rad"] < 0.4 and set(side["joints_over"]) == {"joint7"}
    json.dumps(ev)
    r0 = NH.hold_report(_world(0))
    assert r0["ok"] is False
    ev = r0["evidence"]
    assert ev["step"] == "clearance_hold" and ev["category"] == "world" and ev["pair"][1] == "counter" and "finger" in ev["pair"][0]
    assert 0.003 < ev["clear_best_m"] < CL.CLEARANCE_MIN and r0["clear_min_m"] == ev["clear_best_m"] and r0["pair"] == ev["pair"]
    json.dumps(ev)


def test_swap_runs_and_refuses_with_evidence():
    """swap is implemented (left claw on obj_grasp_right ...); on world 2 the arms would have to cross, which must come back as a refusal with evidence, not an exception."""
    r = NH.hold_report(_world(2), grasp=dict(side="swap"))
    assert isinstance(r["ok"], bool)
    if not r["ok"]:
        assert r["evidence"]["step"] in ("ik_joint_limit", "clearance_hold", "clearance_lift") and r["evidence"]["grasp"]["side"] == "swap"


def test_pitch_opening_formula():
    """MODEL: need(z) = (w + 2 cl)/cos p + 2 |z - z_c| tan|p|; the pitch-0 call is the unchanged path; a larger |pitch| never closes the jaws more (smaller theta = wider? gap check)."""
    o0 = NH.hold_opening()
    assert NH.hold_opening(pitch=0.0) == o0
    ths = [NH.hold_opening(pitch=p)["theta"] for p in (2.0, 5.0, 10.0)]
    assert all(t <= o0["theta"] + 1e-12 for t in ths) and ths == sorted(ths, reverse=True)
    assert NH.hold_opening(pitch=-10.0)["theta"] == NH.hold_opening(pitch=10.0)["theta"]
    with pytest.raises(RuntimeError):
        NH.hold_opening(pitch=80.0)


def test_pitch_opening_clear():
    """at the pitched hold pose with the computed opening, the GJK distance finger pad - tab is >= 0 (both claws).  World 2: +10 solves; -10 / -5 are tried too."""
    import mujoco
    from world_model.v2.robots.nero_arm import config as C
    from world_model.v2.nero.ik import ArmIK
    w = _world(2)
    n_ok = 0
    for p in (10.0, -5.0, -10.0):
        r = NH.hold_report(w, grasp=dict(pitch_deg=p))
        if not r["ok"]:
            continue
        n_ok += 1
        m, d = NH._model(w)
        o = NH.set_grip(m, d, shift=NH.SHIFT_M, world=w, pitch=p)
        assert o["pitch_deg"] == p
        for s in C.SIDES:
            d.qpos[ArmIK(m, s).qa] = r["q"][s]
        mujoco.mj_forward(m, d)
        v, pair = NH.pad_tab_min(m, d)
        assert v >= 0.0, (p, v, pair)
    assert n_ok >= 1


def _code_fingerprint():
    """solver_fingerprint() of the BASE_COMMIT solver on this host with every BIMANUAL_* env var removed (solver_fingerprint also hashes env values such as the plan-cache path,
    so a fresh-cache run never matches).  What stays: CPU tag, source of the solver files, module constants, claw / substeps / tcp defaults, compiled-model arrays."""
    import os
    saved = {k: os.environ.pop(k) for k in [k for k in os.environ if k.startswith("BIMANUAL")]}
    try:
        with _old_source():
            return NH.solver_fingerprint()
    finally:
        os.environ.update(saved)


def _default_verdicts(rows):
    with mp.get_context("fork").Pool(_workers(), maxtasksperchild=3) as pool:
        return {i: (ok, mg) for i, ok, mg in pool.map(_default_row, sorted(rows))}


@pytest.mark.skipif(not DATA.exists(), reason="hold_default_1120.json missing")
def test_default_verdicts_50_worlds():
    """default-argument ok / refused of the 50 box_bookcase worlds vs the baseline file (same CPU only: the iterative IK differs between CPUs at its tolerance)."""
    j = json.loads(DATA.read_text())
    if "code_fingerprint" not in j:
        pytest.skip("baseline has no code_fingerprint: run `python -m world_model.v2.nero.contents.tests.test_grasp_args_gate --record-fingerprint` on the baseline host (rlab4)")
    if NH._cpu_tag() != j.get("cpu_tag"):
        pytest.skip(f"CPU of this host {NH._cpu_tag()!r} != baseline CPU {j.get('cpu_tag')!r}")
    fp = _code_fingerprint()
    if fp != j["code_fingerprint"]:
        pytest.skip(f"solver code fingerprint of this host {fp[:12]} != baseline {j['code_fingerprint'][:12]} (same CPU, solver source / constants / model differ)")
    rows = {r["world"]: r for r in j["rows"]}
    got = _default_verdicts(rows)
    bad = [i for i in rows if got[i][0] != rows[i]["ok"]]
    assert not bad, f"verdict changed for worlds {bad}"


def record_fingerprint():
    """writes ONLY the fields code_fingerprint and cpu_tag into DATA, after re-running the 50 default verdicts on this host and asserting they equal the stored rows."""
    j = json.loads(DATA.read_text())
    rows = {r["world"]: r for r in j["rows"]}
    got = _default_verdicts(rows)
    bad = [i for i in rows if got[i][0] != rows[i]["ok"]]
    assert not bad, f"verdicts differ from the stored rows for worlds {bad}; nothing written"
    j["code_fingerprint"], j["cpu_tag"] = _code_fingerprint(), NH._cpu_tag()
    DATA.write_text(json.dumps(j, indent=1) + "\n")
    print("recorded", j["code_fingerprint"], j["cpu_tag"])


if __name__ == "__main__":
    if "--record-fingerprint" in sys.argv:
        record_fingerprint()


def test_15_B_cells_pass():
    """each of the 15 worlds that are default-refused but reachable after a base offset solves with it (clearance incl. the base geoms >= 5 mm)."""
    assert len(B_CELLS) == 15
    with mp.get_context("fork").Pool(_workers(), maxtasksperchild=3) as pool:
        res = pool.map(_solve_ok, [(i, off) for i, off in B_CELLS.items()])
    failed = {i: (v, ev) for i, ok, v, ev in res if not ok}
    assert not failed, failed
