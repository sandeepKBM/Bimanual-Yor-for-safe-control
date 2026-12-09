"""Error-table keys of the tray / pot / box scenes (geom_probe_run.scene_kind / table_key / scene_tables) and the pot truth box (cylinder = bounding square, USER 12-06)."""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np

from world_model.v2.backends import geom_probe_run as GR


def test_kinds_and_keys():
    assert [GR.scene_kind(t) for t in ("box_bookcase", "box_bookcase_v2", "tray2", "tray6_behind", "pot", "box", "box_behind")] == [None, None, "tray", "tray", "pot", "box", "box"]
    assert GR.table_key(None, "crate") == "crate" and GR.table_key("pot", "crate") == "pot:crate"


def test_scene_tables_resolution():
    errs = {"crate": {"cx": 1.0}, "counter": {"cx": 2.0}, "pot:crate": {"cx": 3.0}, "box:shelf": {"cx": 4.0}}
    ns = {k: {"cx": 7} for k in errs}
    assert GR.scene_tables(errs, ns, None) == (errs, ns)
    e, _ = GR.scene_tables(errs, ns, "pot")
    assert e == {"crate": {"cx": 3.0}, "counter": {"cx": 2.0}}
    e, _ = GR.scene_tables(errs, ns, "box")
    assert e == {"crate": {"cx": 1.0}, "counter": {"cx": 2.0}, "shelf": {"cx": 4.0}}


def test_pot_truth_is_the_bounding_square():
    import mujoco
    from world_model.v2.runs import geom_noise_study as S
    from world_model.v2.perception.carry import geom_probe as GP
    w, m, d = S._scene("pot", 0)
    t = GP.true_box(m, d, "crate")
    r = float(m.geom_size[m.geom("pan_bottom").id][0])
    assert abs(t["sx"] - 2 * r) < 1e-9 and abs(t["sy"] - 2 * r) < 1e-9
    s = S._fold(S._true_carried(m, d)[0])
    for k in ("cx", "cy", "cz", "sx", "sy", "sz"):
        assert abs(s[k] - t[k]) < 1e-4, k


def test_noise_study_targets_are_the_task_scene():
    """the noise study measures every entity of a task's own scene (counter 2 and its table on the behind tasks, the wall shelf on box), never a mug; the bookcase scenes keep SCENE_ENTITIES."""
    from world_model.v2.runs import geom_noise_study as NS
    assert NS.default_targets("box_bookcase", None) == GR.SCENE_ENTITIES
    assert set(NS.default_targets("box_behind", None)) == {"crate", "pan_table", "counter", "counter2", "table2_top"}
    assert set(NS.default_targets("tray6_behind", None)) == {"crate", "pan_table", "counter", "counter2", "table2_top"}
    assert set(NS.default_targets("box", None)) == {"crate", "pan_table", "counter", "shelf"}
    for t in ("tray2", "tray4", "tray6", "pot"):
        assert set(NS.default_targets(t, None)) == {"crate", "pan_table", "counter"}
