"""nyu_hold grasp / base_pose arguments (11-20, task B1): defaults are bit-identical to the code before the arguments existed (the cache key); non-default arguments
change the key; a refusal carries structured evidence; a base offset is applied to the solve.

"Before" = commit BASE_COMMIT (the code this change started from), loaded from git into a scratch module, so the comparisons run on THIS host / CPU.
A source edit of a fingerprinted file changes solver_fingerprint(); `_old_source()` makes the fingerprint read that file's BASE_COMMIT bytes, which is the fingerprint
the same environment had before the change."""
import contextlib
import dataclasses
import json
import pathlib
import subprocess
import sys
import types

import pytest

from world_model.v2.robots.nero_arm import clearance as CL
from world_model.v2.envs.table_behind import worlds as SM
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.backends.scenes import contents as SC

BASE_COMMIT = "3a87585"
ROOT = pathlib.Path(__file__).resolve().parents[5]
SRC = "world_model/v2/backends/carry/nyu_hold.py"

def _world(i):
    return SM.behind_world("box_stand", i)[1]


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


def test_refusal_evidence():
    """world 4: the right arm has no joint solution; the nominal box with its handles at 3.55 cm (the tabs of the old crate): a finger inside the stand."""
    r4 = NH.hold_report(_world(4))
    assert r4["ok"] is False and r4["q"] is None and r4["margin_by_joint"] is None
    ev = r4["evidence"]
    assert ev["step"] == "ik_joint_limit" and ev["n_candidates"]["right"] == 0 and ev["n_candidates"]["left"] > 0
    (side,) = ev["sides"]
    assert side["side"] == "right" and side["over_rad"] > 0.0
    json.dumps(ev)
    low = dataclasses.replace(SM.behind_world("box_stand", 0, nominal=True)[1], grasp_z=0.0355)
    r0 = NH.hold_report(low)
    assert r0["ok"] is False
    ev = r0["evidence"]
    assert ev["step"] == "clearance_hold" and ev["category"] == "world" and ev["pair"][1].startswith("counter")
    assert ev["clear_best_m"] < CL.CLEARANCE_MIN and r0["clear_min_m"] == ev["clear_best_m"] and r0["pair"] == ev["pair"]
    json.dumps(ev)


def test_base_offset_changes_the_verdict():
    """a base offset is applied to the solve: world 2 holds at the scene's base pose and not from 30 cm farther back."""
    assert NH.hold_report(_world(2))["ok"]
    assert not NH.hold_report(_world(2), base_pose=(-0.3, 0.0, 0.0))["ok"]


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
