"""Step 3.8 gate: editing a task YAML's `scene:` changes the MuJoCo scene, the goal / place pose, the prompt text, the geometry world and the mock-plan compile with NO code change.
SIMULATION ONLY, CPU (osmesa), offline: no network, no proposer call (mock plan, sim segmentation stand-in annotator, as tests/sim/test_geom_chain_all_tasks.py).

How: `envs/` is copied to a temp dir, two scene parameters are edited in the COPY (the real YAML files are not touched), and the world of task + index 0 is observed in a FRESH python process
whose `task_load.ENVS_DIR` points at the copy (core.tasks.TASKS, core/worlds/base_scene.py module constants and its lru_cache are built at import, so a process cannot re-read the YAML;
a child process needs no library change).  The observations are compared between the unedited copy (the control, also equal to the real envs/) and the edited copy.
  (a) box_behind: counter2 moved by DX_C2 = -0.3 m in x.  counter2 has no position key: it is the point mirror of counter 1 about the route mid-point (retreat_m + advance_m), so
      `retreat_m` += 0.3 moves it by -0.3 in x.  The same edit is made in every task that has a mirror_counter (tray6_behind): core/worlds/base_scene.py `_one` requires all of them equal.
  (b) box_bookcase: `inner_h` of the shelf_unit (the height of every level) += 0.05 m; the mid board (roof of level 1) rises 0.05, the top board 0.10.  box_bookcase_v2 inherits the scene (extends), so one file carries it.
The test inputs (0.3 m, 0.05 m) live only in this file; the repo YAML is not edited.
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
EDIT_C2 = dict(task="box_behind", files=("box_behind", "tray6_behind"), key="retreat_m", new=0.8)           # 0.5 -> 0.8: counter2 moves by -0.3 in x
EDIT_BC = dict(task="box_bookcase", files=("box_bookcase",), key="inner_h", new=0.40)    # 0.35 -> 0.40
TOL = 1e-9
GW_TOL = 2e-4       # geometry-world numbers are readings of the clean scene probe (rendered segmentation), observed to differ from the model by <= 6e-5 m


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
    out["scene_params"] = {s["name"]: {k: float(BSC.param(s, k)) for k in ("retreat_m", "advance_m", "inner_h", "depth") if k in s} for s in sc["supports"]}
    _, world = RG.get("world_lists", "table_behind")(task, 0)
    m, d = BSCORE._settled(world, task)
    out["geoms"] = {m.geom(i).name: dict(pos=[float(x) for x in m.geom_pos[i]], size=[float(x) for x in m.geom_size[i]])
                    for i in range(m.ngeom) if m.geom(i).name and re.match(r"counter|bookcase", m.geom(i).name)}
    out["place"] = [float(x) for x in BS.place_pose_xy(world)]
    out["goal_dxy"] = [float(x) for x in TK.task(task).goal_dxy]
    tops = BS.support_tops_behind(world)
    out["tops"] = {k: {kk: (list(map(float, vv)) if isinstance(vv, (tuple, list)) else vv) for kk, vv in v.items() if kk in ("top", "x", "y", "z_roof")} for k, v in tops.items()}
    spec = PR.task_spec(task, world)
    out["spec_goal_xy"] = [float(x) for x in spec["goal_xy"]]
    out["texts"] = {"scene_facts": str(PR.scene_facts(task, world)), "user": str(PR.user_prompt(task, None, world))}
    # the compile of the mock fixture plan
    plan = dict(MK.fixture_plan_v3(task), status="ok", task=task)
    try:
        cp = PC.compile_plan(plan, task, world=world, build=False, cmd=0.25 if TK.is_base_task(task) else None)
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
    errs, ns = GPR.err_table_from_study(GL.err_table_path("clean"))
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
    if any(s["type"] == "shelf_unit" for s in sc["supports"]):
        gb = GW.geo_bounds(gw)["supports"][gk]
        out["gw"]["z_roof"] = [float(v) for v in gb["z_roof"]]
        out["gw"]["obstacles"] = {k: {kk: (list(map(float, vv)) if isinstance(vv, (tuple, list)) else vv) for kk, vv in v.items()} for k, v in dict(GW.obstacles(gw)).items()} if isinstance(GW.obstacles(gw), dict) else str(GW.obstacles(gw))[:2000]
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
    for tag, e in (("c2", EDIT_C2), ("bc", EDIT_BC)):
        out[tag] = _copy_envs(base / tag)
        _edit(out[tag], e["files"], e["key"], e["new"])
    out["tmp"] = base
    return out


@pytest.fixture(scope="module")
def obs(envs):
    from world_model.v2.core import task_load
    from concurrent.futures import ThreadPoolExecutor
    keys = [(v, t) for t in ("box_behind", "box_bookcase") for v in ("real", "control")] + [("c2", "box_behind"), ("bc", "box_bookcase")]     # the six observations run in parallel (one process each)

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
@pytest.mark.parametrize("task", ["box_behind", "box_bookcase"])
def test_6_control_unedited_copy_equals_real_envs(obs, task):
    real, ctl = obs("real", task), obs("control", task)
    _same_obs(real, ctl)
    # and the control carries today's YAML values
    if task == "box_behind":
        assert ctl["scene_params"]["counter2"]["retreat_m"] == 0.5
    else:
        assert ctl["scene_params"]["bookcase_l1"]["inner_h"] == 0.35


# ---- (a) counter2 of box_behind moved by -0.3 m in x
def test_a1_mujoco_counter2_moved(obs):
    c, e = obs("control", "box_behind"), obs("c2", "box_behind")
    assert e["scene_params"]["counter2"]["retreat_m"] == 0.8
    dx = e["geoms"]["counter2"]["pos"][0] - c["geoms"]["counter2"]["pos"][0]
    assert abs(dx - (-0.3)) < TOL, dx
    for i in (1, 2):
        assert abs(e["geoms"]["counter2"]["pos"][i] - c["geoms"]["counter2"]["pos"][i]) < TOL
    assert all(abs(x - y) < TOL for x, y in zip(e["geoms"]["counter2"]["size"], c["geoms"]["counter2"]["size"]))
    assert e["geoms"]["counter"] == c["geoms"]["counter"]                # counter 1 did not move


def test_a2_place_pose_moved(obs):
    c, e = obs("control", "box_behind"), obs("c2", "box_behind")
    assert abs(e["place"][0] - c["place"][0] - (-0.3)) < TOL and abs(e["place"][1] - c["place"][1]) < TOL
    assert abs(e["spec_goal_xy"][0] - c["spec_goal_xy"][0] - (-0.3)) < 1e-3 + TOL and abs(e["spec_goal_xy"][1] - c["spec_goal_xy"][1]) < 1e-3     # task_spec rounds to 4 decimals
    for k in ("counter2",):
        assert abs(e["tops"][k]["x"][0] - c["tops"][k]["x"][0] - (-0.3)) < TOL and abs(e["tops"][k]["x"][1] - c["tops"][k]["x"][1] - (-0.3)) < TOL
    assert e["goal_dxy"] == c["goal_dxy"]          # YAML `goal_dxy` is an input of the task, not derived from the scene; it is the same in both (see the report: no base-task consumer reads it)


def test_a3_prompt_states_counter2(obs):
    c, e = obs("control", "box_behind"), obs("c2", "box_behind")
    for key in ("scene_facts", "user"):
        t0, t1 = c["texts"][key], e["texts"][key]
        assert _has(t1, e["place"][0]) and _has(t1, e["place"][1]), key                      # the goal xy the prompt states
        assert _has(t0, c["place"][0]) and not _has(t1, c["place"][0]), key                  # the old goal x is gone
    t0, t1 = c["texts"]["scene_facts"], e["texts"]["scene_facts"]
    for v0, v1 in zip(c["tops"]["counter2"]["x"], e["tops"]["counter2"]["x"]):               # counter2's x extent, as the prompt's supports block states it
        assert _has(t0, v0) and _has(t1, v1) and not _has(t1, v0)


def test_a4_geom_world_reports_moved_support(obs):
    c, e = obs("control", "box_behind")["gw"], obs("c2", "box_behind")["gw"]
    assert c["goal_key"] == e["goal_key"] == "counter2" and c["goal_geom"] == e["goal_geom"] == "counter2"
    assert all(abs(b - a - (-0.3)) < GW_TOL for a, b in zip(c["x"], e["x"])), (c["x"], e["x"])    # the set's boxes come from the clean scene probe (a pixel-quantised reading, not the model value)
    assert all(abs(b - a) < GW_TOL for a, b in zip(c["y"], e["y"]))
    assert abs(e["top"] - c["top"]) < GW_TOL
    assert abs(e["place"][0] - c["place"][0] - (-0.3)) < GW_TOL and abs(e["place"][1] - c["place"][1]) < GW_TOL


def test_a5_mock_plan_compile_refuses_and_names_the_moved_goal(obs):
    c, e = obs("control", "box_behind")["compile"], obs("c2", "box_behind")["compile"]
    assert c["status"] == e["status"] == "refused"
    for r in (c, e):
        assert any("missing_card" in x for x in r["reasons"]), r["msg"]                     # the base card of box_behind has no MEASURED entry at command 0.25
    # the edited scene moved the goal away from where the (YAML-fixed) base route ends: the goal check names the moved goal as well
    pl = obs("c2", "box_behind")["place"]
    named = [x for x in e["reasons"] if "from the goal (" in x]
    assert named, e["reasons"]
    g = [float(v) for v in re.search(r"from the goal \((-?[\d.]+), (-?[\d.]+)\)", named[0]).groups()]
    assert abs(g[0] - pl[0]) < 1e-3 and abs(g[1] - pl[1]) < 1e-3                             # task_spec rounds to 4 decimals


# ---- (b) a level of the bookcase of box_bookcase raised by 0.05 m
DH = 0.05


def test_b1_mujoco_bookcase_level_moved(obs):
    c, e = obs("control", "box_bookcase"), obs("bc", "box_bookcase")
    assert e["scene_params"]["bookcase_l1"]["inner_h"] == 0.40
    cg, eg = c["geoms"], e["geoms"]
    for n in ("bookcase_l1_floor", "bookcase_l1_base", "bookcase_plinth"):                   # below the level: unchanged
        assert cg[n] == eg[n], n
    assert abs(eg["bookcase_mid"]["pos"][2] - cg["bookcase_mid"]["pos"][2] - DH) < TOL         # the roof of level 1 rises by the edit
    assert abs(eg["bookcase_top"]["pos"][2] - cg["bookcase_top"]["pos"][2] - 2 * DH) < TOL     # the top board rises by two levels' worth
    for n in ("bookcase_mid", "bookcase_top"):
        assert all(abs(a - b) < TOL for a, b in zip(eg[n]["size"], cg[n]["size"])), n
        assert all(abs(a - b) < TOL for a, b in zip(eg[n]["pos"][:2], cg[n]["pos"][:2])), n
    for n in ("bookcase_side_left", "bookcase_side_right", "bookcase_back"):                  # the sides / back grow to the new top: their top face rises by 2 * DH, the bottom stays
        zt0, zt1 = cg[n]["pos"][2] + cg[n]["size"][2], eg[n]["pos"][2] + eg[n]["size"][2]
        zb0, zb1 = cg[n]["pos"][2] - cg[n]["size"][2], eg[n]["pos"][2] - eg[n]["size"][2]
        assert abs(zt1 - zt0 - 2 * DH) < TOL and abs(zb1 - zb0) < TOL, n


def test_b2_goal_pose_follows_the_level_height_edit(obs):
    """the place pose (xy) and the goal support top do not depend on a level's height (the crate is inserted at the l1 floor): unchanged; the roof above the goal support (z_roof) is what moves."""
    c, e = obs("control", "box_bookcase"), obs("bc", "box_bookcase")
    assert c["place"] == e["place"] and c["spec_goal_xy"] == e["spec_goal_xy"]
    assert c["tops"]["bookcase_l1"]["top"] == e["tops"]["bookcase_l1"]["top"]
    assert abs(e["tops"]["bookcase_l1"]["z_roof"] - c["tops"]["bookcase_l1"]["z_roof"] - DH) < TOL


def test_b3_prompt_states_the_level_height(obs):
    c, e = obs("control", "box_bookcase"), obs("bc", "box_bookcase")
    t0, t1 = c["texts"]["scene_facts"], e["texts"]["scene_facts"]
    zm0 = c["geoms"]["bookcase_mid"]["pos"][2] + c["geoms"]["bookcase_mid"]["size"][2]       # top face of the mid board, as the prompt's boards block states (z range)
    zm1 = e["geoms"]["bookcase_mid"]["pos"][2] + e["geoms"]["bookcase_mid"]["size"][2]
    assert _has(t0, zm0) and _has(t1, zm1) and not _has(t1, zm0)
    zt0 = c["geoms"]["bookcase_top"]["pos"][2] + c["geoms"]["bookcase_top"]["size"][2]
    zt1 = e["geoms"]["bookcase_top"]["pos"][2] + e["geoms"]["bookcase_top"]["size"][2]
    assert _has(t0, zt0) and _has(t1, zt1) and not _has(t1, zt0)


def test_b4_geom_world_reports_moved_roof(obs):
    c, e = obs("control", "box_bookcase")["gw"], obs("bc", "box_bookcase")["gw"]
    assert c["goal_key"] == e["goal_key"] == "bookcase_l1"
    assert all(abs(b - a - DH) < GW_TOL for a, b in zip(c["z_roof"], e["z_roof"])), (c["z_roof"], e["z_roof"])
    assert all(abs(a - b) < GW_TOL for a, b in zip(c["x"] + c["y"] + [c["top"]], e["x"] + e["y"] + [e["top"]]))                    # the support itself did not move


def test_b5_mock_plan_compile_names_the_goal(obs):
    c, e = obs("control", "box_bookcase")["compile"], obs("bc", "box_bookcase")["compile"]
    assert c["status"] == e["status"] == "refused"
    for r in (c, e):
        assert re.search(r"from the goal \((-?[\d.]+), (-?[\d.]+)\)", r["msg"]), r["msg"]
    gc = re.search(r"from the goal \((-?[\d.]+), (-?[\d.]+)\)", c["msg"]).groups()
    ge = re.search(r"from the goal \((-?[\d.]+), (-?[\d.]+)\)", e["msg"]).groups()
    assert gc == ge                                                                             # the goal xy does not depend on a level's height
    assert abs(float(ge[0]) - obs("bc", "box_bookcase")["place"][0]) < 1e-3


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--probe":
        Path(sys.argv[4]).write_text(json.dumps(_probe(sys.argv[2], sys.argv[3])))
