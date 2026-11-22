"""alias_package: the old package path and the new one resolve to the same module objects."""
import importlib
import sys
import textwrap
from unittest import mock

import pytest

from world_model.v2.core import _alias


@pytest.fixture
def pkgs(tmp_path, monkeypatch):
    new = tmp_path / "zz_new_pkg"
    (new / "sub").mkdir(parents=True)
    (new / "__init__.py").write_text("TOP = 1\n")
    (new / "sub" / "__init__.py").write_text("")
    (new / "sub" / "leaf.py").write_text("LEAF = 7\n")
    (new / "mod.py").write_text("X = 3\n")
    old = tmp_path / "zz_old_pkg"
    old.mkdir()
    (old / "__init__.py").write_text(textwrap.dedent("""
        from world_model.v2.core._alias import alias_package
        alias_package(__name__, "zz_new_pkg")
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    yield "zz_old_pkg", "zz_new_pkg"
    for k in [k for k in sys.modules if k.startswith(("zz_old_pkg", "zz_new_pkg"))]:
        del sys.modules[k]
    _alias._ALIASES.pop("zz_old_pkg", None)


def test_identity(pkgs):
    old, new = pkgs
    assert importlib.import_module(old) is importlib.import_module(new)
    assert importlib.import_module(old + ".mod") is importlib.import_module(new + ".mod")
    assert importlib.import_module(old + ".sub.leaf") is importlib.import_module(new + ".sub.leaf")
    assert importlib.import_module(new + ".sub.leaf").__spec__.name == new + ".sub.leaf"


def test_old_name_imported_first(pkgs):
    old, new = pkgs
    leaf_old = importlib.import_module(old + ".sub.leaf")
    assert leaf_old is importlib.import_module(new + ".sub.leaf")


def test_patch_through_old_name_is_seen_by_new(pkgs):
    old, new = pkgs
    leaf = importlib.import_module(new + ".sub.leaf")
    with mock.patch(old + ".sub.leaf.LEAF", 5):
        assert leaf.LEAF == 5
    assert leaf.LEAF == 7
    importlib.import_module(old + ".mod").X = 9
    assert importlib.import_module(new + ".mod").X == 9


def test_missing_submodule_raises(pkgs):
    old, _ = pkgs
    importlib.import_module(old)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(old + ".nope")
