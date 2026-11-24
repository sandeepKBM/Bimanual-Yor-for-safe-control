"""solver_fingerprint memo is keyed on the callable objects, never on id() (address reuse gave a wrong model hash in ~2% of processes)."""
import gc

from world_model.v2.backends.scenes import base_scene as BS
from world_model.v2.backends.carry import nyu_hold as NH
from world_model.v2.backends.scenes import contents as SC


def test_same_args_same_object_and_fingerprint():
    with BS.use_swerve_scene(second_table=True, base="swerve"):
        b1, f1 = SC.build_spec, NH.solver_fingerprint()
    with BS.use_swerve_scene(second_table=True, base="swerve"):
        b2, f2 = SC.build_spec, NH.solver_fingerprint()
    assert b1 is b2 and f1 == f2


def test_inside_differs_outside_restored():
    f0 = NH.solver_fingerprint()
    with BS.use_swerve_scene():
        assert NH.solver_fingerprint() != f0
    assert SC.build_spec is BS._ORIG_BUILD
    assert NH.solver_fingerprint() == f0


def test_many_create_drop_cycles_no_stale_model_hash():
    orig = SC.build_spec
    f0 = NH.solver_fingerprint()
    def make(scale):
        def wrapped(world):
            spec = orig(world)
            return spec
        return wrapped
    try:
        for i in range(25):
            SC.build_spec = make(i)
            NH.solver_fingerprint()
            SC.build_spec = orig
            gc.collect()
            assert NH.solver_fingerprint() == f0
    finally:
        SC.build_spec = orig
    # a wrapper that changes one geom size must change the fingerprint, even after the create/drop churn
    for _ in range(8):
        def bad(world, _o=orig):
            spec = _o(world)
            for g in spec.geoms:
                if g.type == 6 or g.size[0] > 0:      # any geom
                    g.size[0] = g.size[0] * 1.5 + 0.001
                    break
            return spec
        SC.build_spec = bad
        try:
            assert NH.solver_fingerprint() != f0
        finally:
            SC.build_spec = orig
        del bad
        gc.collect()
    assert NH.solver_fingerprint() == f0
    assert all(k[2] is not None for k in NH._FP_MODEL_MEMO)
