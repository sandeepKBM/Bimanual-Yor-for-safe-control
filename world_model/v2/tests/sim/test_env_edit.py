"""Step 3.8 gate: editing a task YAML's `scene:` changes the MuJoCo scene, the goal / place pose, the prompt text, the geometry world and the mock-plan compile with NO code change.
SIMULATION ONLY, CPU (osmesa), offline: no network, no proposer call (mock plan, sim segmentation stand-in annotator, as tests/sim/test_geom_chain_all_tasks.py).

How: `envs/` is copied to a temp dir, two scene parameters are edited in the COPY (the real YAML files are not touched), and the world of task + index 0 is observed in a FRESH python process
whose `task_load.ENVS_DIR` points at the copy (core.tasks.TASKS, core/worlds/base_scene.py module constants and its lru_cache are built at import, so a process cannot re-read the YAML;
a child process needs no library change).  The observations are compared between the unedited copy (the control, also equal to the real envs/) and the edited copy.
  box_behind / box_stand: the goal support counter2 moved by DX_C2 = -0.3 m in x.  counter2 has no position key: it is the point mirror of counter 1 about the route mid-point
      (retreat_m + advance_m), so `retreat_m` += 0.3 moves it by -0.3 in x.  The same edit is made in every task that has a mirror_counter: core/worlds/base_scene.py `_one` requires them equal.
The test input (0.3 m) lives only in this file; the repo YAML is not edited.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
TASKS = ("box_behind", "box_stand")
EDIT_C2 = dict(files=("box_behind", "tray6_behind", "box_stand"), key="retreat_m", new=0.8)           # 0.5 -> 0.8: counter2 moves by -0.3 in x
TOL = 1e-9
GW_TOL = {"box_stand": 2e-3}       # [m] a stand is 1 m wide: its clean reading is off by up to 0.8 mm per edit state (core/results.GEOM_NOISE_STAND, halfwidth_clean.json)
GW_TOL_OTHER = 2e-4       # geometry-world numbers are readings of the clean scene probe (rendered segmentation), observed to differ from the model by <= 6e-5 m


# ---------------------------------------------------------------- child: observe one task in a fresh process
def _probe(envs_dir, task):
    import numpy as np
    from world_model.v2.core import task_load
    task_load.ENVS_DIR = Path(envs_dir)
    from world_model.v2.backends import contents_specs as CS, geom_bind as GB, geom_probe_run as GPR, geom_world as GW
    from world_model.v2.backends.scenes import base_scene as BS
    from world_model.v2.core import geometry as G, registry as RG, tasks as TK
    from world_model.v2.core.worlds import base_scene as BSC
    from world_model.v2.perception.carry import geom_probe as GP
    from world_model.v2.proposer import compile as PC, geo_schema as GSC, mock as MK, prompt as PR
    from world_model.v2.runs.carry import box_score as BSCORE, geo_box_fixtures as GF, geom_loop as GL
    out = {"task": task}
    sc = BSC.scene_of(task)
    out["scene_params"] = {s["name"]: {k: float(BSC.param(s, k)) for k in ("retreat_m", "advance_m") if k in s} for s in sc["supports"]}
    _, world = RG.get("world_lists", "table_behind")(task, 0)
    m, d = BSCORE._settled(world, task)
    out["geoms"] = {m.geom(i).name: dict(pos=[float(x) for x in m.geom_pos[i]], size=[float(x) for x in m.geom_size[i]])
                    for i in range(m.ngeom) if m.geom(i).name and re.match(r"counter", m.geom(i).name)}
    out["place"] = [float(x) for x in BS.place_pose_xy(world)]
    out["goal_dxy"] = [float(x) for x in TK.task(task).goal_dxy]
    tops = BS.support_tops_behind(world)
    out["tops"] = {k: {kk: (list(map(float, vv)) if isinstance(vv, (tuple, list)) else vv) for kk, vv in v.items() if kk in ("top", "x", "y")} for k, v in tops.items()}
    spec = PR.task_spec(task, world)
    out["spec_goal_xy"] = [float(x) for x in spec["goal_xy"]]
    out["texts"] = {"scene_facts": str(PR.scene_facts(task, world)), "user": str(PR.user_prompt(task, None, world))}
    # the compile of the mock fixture plan
    plan = dict(MK.fixture_plan_v3(task), status="ok", task=task)
    try:
        from world_model.v2.core import base_box as BX
        cp = PC.compile_plan(plan, task, world=world, build=False, cmd=BX.ROUTE_CMD if TK.is_base_task(task) else None)
        out["compile"] = dict(status="ok", names=list(cp.names), goal_xy=[float(x) for x in cp.goal["goal_xy"]])
    except Exception as e:  # noqa: BLE001
        out["compile"] = dict(status="refused", type=type(e).__name__, msg=str(e), reasons=[str(r) for r in getattr(e, "reasons", [])])
    # the geometry world (clean noise, world 0): the chain of tests/sim/test_geom_chain_all_tasks.py
    size = (1104, 621)
    views = GB.segmentation_views(m, d, world, size=size)
    gm = GB.sim_geom_map(m, task)
    fx = GF.fixture_from_views(0, views, gm, size, task)
    reply = MK.geo_reply_fixture(MK._norm_fixture(fx))
    gs, _p, _q = GSC.validate_geo_reply(reply)
    b = GB.bind_from_views(reply, views, gm, assembly=GB.assembly_ids(m, gm))
    errs, ns = GPR.err_table_from_study(GL.err_table_path("clean", GPR.scene_kind(task)))
    errs, ns = GPR.scene_tables(errs, ns, GPR.scene_kind(task))
    GB.expand_parts(b, gs)
    mapping = {e: b.targets.get(e, f"_unbound_{e}") for e in gs.entities}
    carried = next(n for n, ss in b.members.items() if ss == [BSC.CARRIED])
    got = GPR.run_scene(m, d, world, gs, errs, noise="clean", rng=np.random.default_rng(1000), mapping=mapping, n_table=ns, probe_entity=carried, task=task)
    probed = {(e, f) for e, f, _ in got}
    for e in gs.entities:
        tb = GP.true_box(m, d, mapping[e], GP.entity_names(task))
        for f in G.FIELDS:
            if (e, f) not in probed:
                gs.add_reading(e, f, G.Reading("gate_fixture", float(tb[f]), 0.0, "sampled", "FIXTURE: true box (test only)", None, source="MODEL"))
    gw = GW.GeomWorld(gs, task, base_world=CS.build_world(task), entity_geom=dict(b.entity_geom))
    gk = GW.goal_key(gw)
    sup = GW.supports(gw)[gk]
    out["gw"] = dict(goal_key=gk, goal_geom=GW.goal_geom_name(gw), top=float(sup["top"]), x=[float(v) for v in sup["x"]], y=[float(v) for v in sup["y"]],
                     place=[float(v) for v in GW.place_pose_xy(gw)])
    return out


# ---------------------------------------------------------------- parent
def _observe(envs_dir, task, tmp):
    res = Path(tmp) / f"obs_{Path(envs_dir).name}_{task}.json"
    env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", PYTHONPATH=str(ROOT))
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--probe", str(envs_dir), task, str(res)], env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=540)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(res.read_text())


def _copy_envs(dst):
    from world_model.v2.core import task_load
    shutil.copytree(task_load.ENVS_DIR, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return Path(dst)


def _edit(envs, files, key, new):
    for f in files:
        p = Path(envs) / f / "task.yaml"
        txt, n = re.subn(rf"(\n\s+{key}: \{{v: )[0-9.eE+-]+", rf"\g<1>{new}", p.read_text())
        assert n == 1, f"{p}: {n} matches of {key}"
        p.write_text(txt)


@pytest.fixture(scope="module")
def envs(tmp_path_factory):
    base = tmp_path_factory.mktemp("env_edit")
    out = {"control": _copy_envs(base / "control")}
    out["c2"] = _copy_envs(base / "c2")
    _edit(out["c2"], EDIT_C2["files"], EDIT_C2["key"], EDIT_C2["new"])
    out["tmp"] = base
    return out


@pytest.fixture(scope="module")
def obs(envs):
    from world_model.v2.core import task_load
    from concurrent.futures import ThreadPoolExecutor
    keys = [(v, t) for t in TASKS for v in ("real", "control", "c2")]     # the six observations run in parallel (one process each)

    def run(k):
        return _observe(task_load.ENVS_DIR if k[0] == "real" else envs[k[0]], k[1], envs["tmp"])
    with ThreadPoolExecutor(len(keys)) as ex:
        cache = dict(zip(keys, ex.map(run, keys)))
    return lambda variant, task: cache[(variant, task)]


def _floats(text):
    return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]


def _has(text, v, tol=1.5e-4):
    return any(abs(f - v) <= tol for f in _floats(text))


def _same_obs(a, b, path=""):
    """exact equality of two observations (floats compared exactly: the same code on the same data in two processes)."""
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _same_obs(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same_obs(x, y, f"{path}[{i}]")
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


# (6) control
@pytest.mark.parametrize("task", TASKS)
def test_6_control_unedited_copy_equals_real_envs(obs, task):
    real, ctl = obs("real", task), obs("control", task)
    _same_obs(real, ctl)
    # and the control carries today's YAML values
    assert ctl["scene_params"]["counter2"]["retreat_m"] == 0.5


# ---- counter2 moved by -0.3 m in x
@pytest.mark.parametrize("task", TASKS)
def test_a1_mujoco_counter2_moved(obs, task):
    c, e = obs("control", task), obs("c2", task)
    assert e["scene_params"]["counter2"]["retreat_m"] == 0.8
    dx = e["geoms"]["counter2"]["pos"][0] - c["geoms"]["counter2"]["pos"][0]
    assert abs(dx - (-0.3)) < TOL, dx
    for i in (1, 2):
        assert abs(e["geoms"]["counter2"]["pos"][i] - c["geoms"]["counter2"]["pos"][i]) < TOL
    assert all(abs(x - y) < TOL for x, y in zip(e["geoms"]["counter2"]["size"], c["geoms"]["counter2"]["size"]))
    assert e["geoms"]["counter"] == c["geoms"]["counter"]                # counter 1 did not move


@pytest.mark.parametrize("task", TASKS)
def test_a2_place_pose_moved(obs, task):
    c, e = obs("control", task), obs("c2", task)
    assert abs(e["place"][0] - c["place"][0] - (-0.3)) < TOL and abs(e["place"][1] - c["place"][1]) < TOL
    assert abs(e["spec_goal_xy"][0] - c["spec_goal_xy"][0] - (-0.3)) < 1e-3 + TOL and abs(e["spec_goal_xy"][1] - c["spec_goal_xy"][1]) < 1e-3     # task_spec rounds to 4 decimals
    for k in ("counter2",):
        assert abs(e["tops"][k]["x"][0] - c["tops"][k]["x"][0] - (-0.3)) < TOL and abs(e["tops"][k]["x"][1] - c["tops"][k]["x"][1] - (-0.3)) < TOL
    assert e["goal_dxy"] == c["goal_dxy"]          # YAML `goal_dxy` is an input of the task, not derived from the scene; it is the same in both (see the report: no base-task consumer reads it)


@pytest.mark.parametrize("task", TASKS)
def test_a3_prompt_states_counter2(obs, task):
    c, e = obs("control", task), obs("c2", task)
    for key in ("scene_facts", "user"):
        t0, t1 = c["texts"][key], e["texts"][key]
        assert _has(t1, e["place"][0]) and _has(t1, e["place"][1]), key                      # the goal xy the prompt states
        assert _has(t0, c["place"][0]) and not _has(t1, c["place"][0]), key                  # the old goal x is gone
    t0, t1 = c["texts"]["scene_facts"], e["texts"]["scene_facts"]
    for v0, v1 in zip(c["tops"]["counter2"]["x"], e["tops"]["counter2"]["x"]):               # counter2's x extent, as the prompt's supports block states it
        assert _has(t0, v0) and _has(t1, v1) and not _has(t1, v0)


@pytest.mark.parametrize("task", TASKS)
def test_a4_geom_world_reports_moved_support(obs, task):
    tol = GW_TOL.get(task, GW_TOL_OTHER)
    c, e = obs("control", task)["gw"], obs("c2", task)["gw"]
    assert c["goal_key"] == e["goal_key"] == "counter2" and c["goal_geom"] == e["goal_geom"] == "counter2"
    assert all(abs(b - a - (-0.3)) < tol for a, b in zip(c["x"], e["x"])), (c["x"], e["x"])    # the set's boxes come from the clean scene probe (a pixel-quantised reading, not the model value)
    assert all(abs(b - a) < tol for a, b in zip(c["y"], e["y"]))
    assert abs(e["top"] - c["top"]) < tol
    assert abs(e["place"][0] - c["place"][0] - (-0.3)) < tol and abs(e["place"][1] - c["place"][1]) < tol


@pytest.mark.parametrize("task", TASKS)
def test_a5_mock_plan_compile_refuses_and_names_the_moved_goal(obs, task):
    c, e = obs("control", task)["compile"], obs("c2", task)["compile"]
    assert c["status"] == e["status"] == "refused"
    for r in (c, e):
        assert any("missing_card" in x or "MEASURED base end-error" in x for x in r["reasons"]), r["msg"]     # command 0.25: no card entry of the task, or its MEASURED end error is above the goal tolerance
    # the edited scene moved the goal away from where the (YAML-fixed) base route ends: the goal check names the moved goal as well
    pl = obs("c2", task)["place"]
    named = [x for x in e["reasons"] if "from the goal (" in x]
    assert named, e["reasons"]
    g = [float(v) for v in re.search(r"from the goal \((-?[\d.]+), (-?[\d.]+)\)", named[0]).groups()]
    assert abs(g[0] - pl[0]) < 1e-3 and abs(g[1] - pl[1]) < 1e-3                             # task_spec rounds to 4 decimals


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--probe":
        Path(sys.argv[4]).write_text(json.dumps(_probe(sys.argv[2], sys.argv[3])))
