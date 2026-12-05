"""backends/scenes/base_scene.use_swerve_scene restores the builder that was active before the block (audit 11-26 area B; USER "fix the scene swap restore too").
No compile: only which callable contents.scenes.build_spec is.

  test_nested_blocks_restore_in_order   after an inner block the outer block's builder is back; after the outer block the builder from before both
  test_outside_wrapper_survives          a wrapper installed on build_spec before a block is back after it
  test_exception_restores                an exception inside the block restores the previous builder
"""
import pytest

from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends.scenes import contents as SC


def test_nested_blocks_restore_in_order():
    before = SC.build_spec
    with BS.use_swerve_scene():
        outer = SC.build_spec
        with BS.use_swerve_scene(second_table=False):
            assert SC.build_spec is not outer
        assert SC.build_spec is outer
    assert SC.build_spec is before


def test_outside_wrapper_survives(monkeypatch):
    sentinel = lambda world: None                     # noqa: E731  (an outside wrapper, e.g. envs/coffee's _extend_spec)
    monkeypatch.setattr(SC, "build_spec", sentinel)
    with BS.use_swerve_scene():
        assert SC.build_spec is not sentinel
    assert SC.build_spec is sentinel


def test_exception_restores():
    before = SC.build_spec
    with pytest.raises(RuntimeError):
        with BS.use_swerve_scene():
            raise RuntimeError("inside the block")
    assert SC.build_spec is before
