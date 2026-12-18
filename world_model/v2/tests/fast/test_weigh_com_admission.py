"""A2 (weigh_com): the measured COM box / claw loads through the admission's builders and rows.  No simulation (fake affine backends)."""
import types

import numpy as np
import pytest

from world_model.v2.backends import contents_specs as CS
from world_model.v2.backends.carry import probe as PR
from world_model.v2.checks import base_motion as BM
from world_model.v2.checks.base_tip import Accel
from world_model.v2.core.worlds import objects as OB

INF = np.inf


def meas(lo=(-0.02, -0.03, -INF), hi=(0.03, 0.04, INF), eps=None):
    return OB.Measured(com_box=(tuple(lo), tuple(hi)), eps_lever_N=eps, record=dict(method="xy"))


def test_prior_boxed_is_unchanged_without_meas():
    a, b = OB.boxed(0.5, 4.0), OB.boxed(0.5, 4.0, meas=None)
    assert np.array_equal(a.contents.P, b.contents.P) and a.contents.meas is None and a.contents.labels == b.contents.labels


def test_boxed_measured_box_is_the_clipped_prism():
    sp = OB.boxed(0.5, 4.0, meas=meas())
    P = sp.contents.P
    lx, ly, lz, w = OB.BOX["lx"], OB.BOX["ly"], OB.BOX["lz"], OB.BOX["wall"]
    assert P.shape == (8, 3)
    assert P[:, 0].min() == pytest.approx(-0.02) and P[:, 0].max() == pytest.approx(0.03)
    assert P[:, 1].min() == pytest.approx(-0.03) and P[:, 1].max() == pytest.approx(0.04)
    assert P[:, 2].min() == pytest.approx(w) and P[:, 2].max() == pytest.approx(lz - w)        # no height information: the full interior height
    assert sp.contents.meas.record["method"] == "xy" and "MEASURED" in sp.contents.labels["P"]
    big = OB.boxed(0.5, 4.0, meas=meas(lo=(-1.0, -1.0, -INF), hi=(1.0, 1.0, INF))).contents.P
    prior = OB.boxed(0.5, 4.0).contents.P
    assert big[:, :2].max() == pytest.approx(prior[:, :2].max()) and big[:, :2].min() == pytest.approx(prior[:, :2].min())     # clipped to the interior


def test_measured_height_interval_and_clip_to_the_interior():
    P = OB.boxed(0.5, 4.0, meas=meas(lo=(0, 0, 0.04), hi=(0.01, 0.01, 0.07))).contents.P
    assert P[:, 2].min() == pytest.approx(0.04) and P[:, 2].max() == pytest.approx(0.07)


def test_an_empty_clip_falls_back_to_the_interior_and_drops_the_measurement_entirely():
    far = meas(lo=(0.5, 0.5, -INF), hi=(0.6, 0.6, INF), eps=3.0)
    sp = OB.boxed(0.5, 4.0, meas=far)
    assert np.array_equal(sp.contents.P, OB.boxed(0.5, 4.0).contents.P)
    assert sp.contents.meas is None and "whole interior" in sp.contents.labels["P"]             # review 6: no claw residual either


def test_oracle_com_wins_over_meas():
    sp = OB.boxed(0.5, 4.0, com=(0.0, 0.0, 0.07), meas=meas())
    assert sp.contents.P.shape == (1, 3)


def test_meas_follows_scaled_shifted_and_pi_vertices():
    sp = OB.boxed(0.5, 4.0, meas=meas(eps=1.0))
    assert sp.contents.scaled(2.0).meas is sp.contents.meas
    sh = OB.shifted(sp, (0.01, 0.0, 0.0))
    assert sh.contents.meas is sp.contents.meas and sh.contents.P[:, 0].min() == pytest.approx(sp.contents.P[:, 0].min() + 0.01)
    assert len(sp.contents.pi_vertices()) == 16                                                   # 2 masses x 8 prism vertices


def test_contents_at_clips_to_each_crate_and_keeps_the_box():
    c = OB.boxed(0.5, 4.0, meas=meas(lo=(-0.09, -0.12, -INF), hi=(0.09, 0.12, INF))).contents
    small = types.SimpleNamespace(box_outer=(0.16, 0.22, 0.2))                                    # a smaller crate: interior half sizes 0.075 / 0.105
    cs = CS.contents_at(c, small)
    assert cs.meas is c.meas and cs.P[:, 0].max() == pytest.approx(0.075) and cs.P[:, 1].max() == pytest.approx(0.105)
    plain = OB.boxed(0.5, 4.0).contents
    assert np.array_equal(CS.contents_at(plain, small).P, OB.boxed(0.5, 4.0, outer=small.box_outer).contents.P)        # no meas: as before


def test_interval_spec_takes_meas_for_the_box_only():
    sp = PR.interval_spec("box_stand", 0.5, 4.0, meas=meas())
    assert sp.contents.P.shape == (8, 3) and sp.contents.meas is not None
    assert np.array_equal(PR.interval_spec("box_stand", 0.5, 4.0).contents.P, OB.boxed(0.5, 4.0).contents.P)
    with pytest.raises(NotImplementedError):
        PR.interval_spec("pot", 0.5, 2.0, meas=meas())


class FakeClaw:
    """claw_dynamic_row backend: static per-arm load m g / 2 at the centre + a couple, no acceleration terms except a_lin * 0.5 m."""
    F_cap = 25.0

    def claw_fz(self, vertex, a_b, alpha, w2):
        m = vertex[0]
        f = 0.5 * m * 9.81 + 0.5 * m * a_b[0]
        return {"left": f, "right": f}

    def claw_spread(self, vertex, alpha, w2):
        return 0.0


ACC = {"line": Accel(a_lin=0.2, source="measured"), "turn": Accel(alpha=0.5, w=0.2, source="measured")}


def test_claw_dynamic_row_adds_the_measured_lever_residual_to_the_model_static_load():
    c0 = OB.Contents(5.0, 5.0, np.zeros((1, 3)))                                                  # model: 24.5 N static + 0.5 N dynamic = 25.0 N
    r0 = BM.claw_dynamic_row(FakeClaw(), c0, ACC)
    c1 = OB.Contents(5.0, 5.0, np.zeros((1, 3)), meas=OB.Measured(com_box=((0, 0, 0), (1, 1, 1)), eps_lever_N=1.5))
    r1 = BM.claw_dynamic_row(FakeClaw(), c1, ACC)
    assert r1.worst["Fz_static_N"] == pytest.approx(0.5 * 5.0 * 9.81 + 1.5, abs=1e-3)             # the lever model's f0 + EPS_LEVER_N (never the probe's own read)
    assert r1.worst["Fz_N"] == pytest.approx(r0.worst["Fz_N"] + 1.5, abs=1e-3) and r1.margin < r0.margin
    c2 = OB.Contents(5.0, 5.0, np.zeros((1, 3)), meas=OB.Measured(com_box=((0, 0, 0), (1, 1, 1)), eps_lever_N=None))
    assert BM.claw_dynamic_row(FakeClaw(), c2, ACC) == r0                                         # a COM box without a residual does not touch the claw row


def test_measured_lever_eps_accessor():
    assert OB.Measured(eps_lever_N=3.0).lever_eps() == 3.0 and OB.Measured().lever_eps() == 0.0
