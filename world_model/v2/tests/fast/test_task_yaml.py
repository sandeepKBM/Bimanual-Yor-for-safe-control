"""the 9 carry tasks are defined in YAML (envs/<task>/task.yaml, envs/carry_defaults.yaml) and loaded by core/task_load.py: they equal the TaskDefs
of commit 523f1ba (data/carry_taskdefs_523f1ba.json) exactly, and the loader is strict.  Pure data; no physics."""
import dataclasses
import json
import math
from pathlib import Path

import pytest

from world_model.v2.core import task_load as TL
from world_model.v2.core import task_types as TT
from world_model.v2.core.tasks import TASKS
from world_model.v2.core.types import Bound

GOLD = json.loads((Path(__file__).parent / "data" / "carry_taskdefs_523f1ba.json").read_text())
B = "{ub: 1.0, tag: MODEL, src: s}"
STEP32 = {"grasp", "fixed_of", "seed_id", "sets"}          # fields added after 523f1ba (the fixture predates them): only these are ignored in the comparison


def _dec(x):
    """JSON -> the TaskDef value it encodes."""
    if isinstance(x, dict):
        t = x.get("__type__")
        if "__float__" in x:
            return math.inf if x["__float__"] == "inf" else -math.inf
        if t == "Lim":
            return TT.Lim(_dec(x["lo"]), _dec(x["hi"]), x["tag"], x["src"], x["unit"], x["strict"])
        if t == "Bound":
            return Bound(_dec(x["lo"]), _dec(x["hi"]), x["tag"], x["src"], x["unit"])
        cls = {"Rect": TT.Rect, "Disc": TT.Disc, "TaskDef": TT.TaskDef}[t]
        return cls(**{k: _dec(v) for k, v in x.items() if k != "__type__"})
    if isinstance(x, list):
        return tuple(_dec(v) for v in x)
    return x


_NEW_FIELDS = {"prompt"}      # step 3.4: fields the 523f1ba gold does not have
NEW_FIELDS = {"scene", "truth_classes", "mock"}      # step 3.3 scene (tests/fast/test_scene_data.py covers it), step 3.6 truth_classes + mock (tests/fast/test_run3_task.py): fields added after 523f1ba


def _same(a, b, where=""):
    """equal, and the same python types (0 vs 0.0 differ)."""
    assert type(a) is type(b), f"{where}: {type(a).__name__} vs {type(b).__name__}"
    if dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            if f.name == "planners" or f.name in _NEW_FIELDS or (isinstance(a, TT.TaskDef) and f.name in STEP32 | NEW_FIELDS):   # added after 523f1ba
                continue
            _same(getattr(a, f.name), getattr(b, f.name), f"{where}.{f.name}")
    elif isinstance(a, tuple):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    else:
        assert a == b, f"{where}: {a!r} vs {b!r}"


@pytest.mark.parametrize("name", sorted(GOLD))
def test_carry_taskdef_equals_523f1ba(name):
    _same(TASKS[name], _dec(GOLD[name]), name)


def test_step32_fields_equal_the_old_name_tuples():
    """the values of the tuples core/tasks.py, carry_cert, proposer.schema, contents_eval, probe_select, grasp_search held before step 3.2."""
    from world_model.v2.core import tasks as TK
    assert TK.BASE_TASKS == ("tray6_behind", "box_behind", "box_bookcase", "box_bookcase_v2")
    assert TK.BOOKCASE_TASKS == ("box_bookcase", "box_bookcase_v2")
    assert TK.GRASP_TASKS == ("box_bookcase", "box_bookcase_v2")
    assert TK.FIXED_OF == {"tray6_behind": "tray6", "box_behind": "box", "box_bookcase": "box", "box_bookcase_v2": "box"}
    assert TK.seed_ids() == {"tray2": 2, "tray4": 4, "tray6": 6, "box": 9, "pot": 7}
    assert set(TK.task_set("proposer")) == {"box", "tray2", "tray4", "tray6", "pot", "tray6_behind", "box_behind", "box_bookcase", "box_bookcase_v2"}
    assert TK.task_set("contents") == ("tray2", "tray4", "tray6", "box")
    assert set(TK.task_set("rule1")) == {"box", "tray2", "tray4", "tray6", "box_behind", "tray6_behind", "box_bookcase"}
    assert set(TK.task_set("grasp_search")) == {"box_bookcase", "tray6_behind"}
    assert TK.fixed_task("box_bookcase_v2") == "box" and TK.fixed_task("pot") == "pot"
    assert TK.TASKS["tray0"].seed_id is None and TK.TASKS["tray0"].sets == ()


@pytest.mark.parametrize("field,bad", [("seed_id", "'x'"), ("grasp", "1"), ("sets", "x"), ("fixed_of", "3")])
def test_step32_field_types_rejected(tmp_path, monkeypatch, field, bad):
    with pytest.raises(ValueError, match=field):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + f"{field}: {bad}\n"})


def test_loader_returns_the_nine_carry_tasks():
    assert sorted(TL.load_tasks()) == sorted(GOLD)


def _tree(tmp_path, monkeypatch, files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    monkeypatch.setattr(TL, "ENVS_DIR", tmp_path)
    return TL.load_tasks()


OK = "kind: box\nbackend: carry\n"


def test_unknown_key_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"task\.yaml.*'bogus'.*unknown key"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + "bogus: 1\n"})


def test_unknown_bound_key_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="unknown bound key"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + "U:\n  - q: {ub: 1.0, tag: MODEL, src: s, typo: 1}\n"})


@pytest.mark.parametrize("bound", ["{ub: 1.0, src: s}", "{ub: 1.0, tag: MODEL}"])
def test_bound_without_tag_or_src_rejected(tmp_path, monkeypatch, bound):
    with pytest.raises(ValueError, match=r"task\.yaml.*U\.q.*without a (tag|src)"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + f"U:\n  - q: {bound}\n"})


def test_wrong_type_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="n_cups.*integer"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + "n_cups: two\n"})
    with pytest.raises(ValueError, match="goal_dxy"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + "goal_dxy: [1.0]\n"})


def test_extends_cycle_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="cycle"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": "extends: b\n", "b/task.yaml": "extends: a\n"})


def test_missing_parent_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"task\.yaml.*extends.*'nope' not found"):
        _tree(tmp_path, monkeypatch, {"a/task.yaml": OK + "extends: nope\n"})


def test_extends_deep_merge(tmp_path, monkeypatch):
    t = _tree(tmp_path, monkeypatch, {
        "carry_defaults.yaml": "backend: carry\nobj: obj\nrows: [r1, r2]\nprior: {lo: 0.0, hi: 1.0, tag: ASSUMED, src: d, unit: kg}\n"
                               f"U:\n  - q1: {B}\n  - q2: {B}\n",
        "p/task.yaml": "extends: carry_defaults\nkind: box\nrows: [r3]\nU:\n  - q9: " + B + "\n",
        "c/task.yaml": "extends: p\nobj: other\nworld_kw:\n  - a: {x: 1, y: 2}\n"})
    p, c = t["p"], t["c"]
    assert (p.backend, p.obj) == ("carry", "obj")
    assert p.rows == ("r3",) and [q for q, _ in p.U] == ["q9"]          # lists replace, they do not concatenate
    assert c.rows == ("r3",) and c.obj == "other" and c.kind == "box"   # scalars override, the rest is inherited
    assert c.prior == Bound(0.0, 1.0, "ASSUMED", "d", "kg")
    assert c.name == "c" and "carry_defaults" not in t


def test_extends_merges_dicts_recursively(tmp_path, monkeypatch):
    t = _tree(tmp_path, monkeypatch, {
        "p/task.yaml": OK + "shape: {type: Rect, lx: 1.0, ly: 2.0}\n",
        "c/task.yaml": "extends: p\nshape: {ly: 3.0}\n"})
    assert t["c"].shape == TT.Rect(1.0, 3.0)                              # a mapping is merged key by key


def test_key_order_kept(tmp_path, monkeypatch):
    t = _tree(tmp_path, monkeypatch, {
        "a/task.yaml": OK + "U:\n  - zeta: " + B + "\n  - alpha: " + B + "\n  - mid: " + B + "\n"
                       "world_kw:\n  - z: 1\n  - bc: {w: 1.0, a: 2.0, m: 3.0}\n  - a: [3, 1, 2]\n"
                       "moves:\n  - lift: [0, 0, 1]\n  - carry: [1, 0, 0]\n"})
    a = t["a"]
    assert [q for q, _ in a.U] == ["zeta", "alpha", "mid"]
    assert a.world_kw == (("z", 1), ("bc", (("w", 1.0), ("a", 2.0), ("m", 3.0))), ("a", (3, 1, 2)))
    assert [q for q, _ in a.moves] == ["lift", "carry"]


def test_loaded_order_of_bounds_in_real_tasks():
    assert [q for q, _ in TASKS["box"].U] == ["tau_ratio", "obj_tilt_deg", "drop_m", "collision_flag", "obj_world_clear_m"]
    assert [q for q, _ in TASKS["tray6"].U][:6] == ["tau_ratio", "obj_tilt_deg", "drop_m", "cup_tilt_deg", "spill_ratio", "cup_off_tray_flag"]
