"""Rows that check path samples only say `sampled` and carry n (USER 2026-12-02: "label them sampled yeah case to case different numbers")."""
from world_model.v2.checks import payload as PAY


class _Env:
    def worst(self, contents, wps, a=0.0, mode="two"):
        return 0.6, dict(wp=1, m=1.0)


class _Rest:
    def u(self, c):
        return 0.5


def test_torque_row_is_sampled_with_n():
    for keys in ([0, 1, 2], list(range(17))):
        r = PAY.torque_row(_Env(), None, keys, 0.4)
        assert r.guarantee == "sampled"
        assert r.assumptions["n_samples"] == len(keys) and r.worst["n_samples"] == len(keys)
        assert "between samples NOT covered" in r.assumptions["sampling"]


def test_rest_row_stays_proof():
    """one static pose, exact under MODEL: not a sampled check."""
    assert PAY.rest_row(_Rest(), 0.5, 1.0).guarantee == "proof"
