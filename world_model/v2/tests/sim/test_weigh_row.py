"""the weigh skill's limit row is the probe-rung row.  SIMULATION ONLY."""
from world_model.v2.backends.carry import probe as P
from world_model.v2.runs.probe_run import _rest_at_hold
from world_model.v2.backends import skills_contents as SK

EPS = (0.0766, 0.0316)               # eps_lo, eps_free: the poslift CALIB's EPS_LO / EPS_FREE (catalog.WEIGH, MEASURED n = 20); fixed so the test does not read the file


def test_weigh_limit_row_is_the_probe_rung_row():
    w = P._world("pot", P._seed("e2e", "pot", 0))
    ep = P._episode(w)
    wg = SK.Weigh(ep, "pot", *EPS, method="poslift")
    c0 = P.prior_contents("pot")
    with _rest_at_hold("pot", w, ep):
        rows = wg.limit_rows({"contents_mass_kg": (float(c0[0]), float(c0[1]))})
    assert [r.name for r in rows] == ["probe_rung"] and rows[0].ok and rows[0].worst["overshoot"] == 0.0 and rows[0].guarantee == "proof"
    assert wg.id == "weigh" and wg.probe.M_lo == P.empty_mass("pot") + c0[0]
