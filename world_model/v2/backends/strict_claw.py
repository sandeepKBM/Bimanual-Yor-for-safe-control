"""The payload row in U: every CarryEpisode built after install() gets strict_claw=True (T_cap stays None).  SIMULATION ONLY.

Both methods of a same-world comparison call it first (runs: runs/carry/same_worlds; the AgentChord baseline: proposer/agentchord_probe/nero/execute).
"""
from __future__ import annotations


def install():
    """wrap backends/carry/carry.CarryEpisode once per process (idempotent: the marker `_same_worlds_strict`)."""
    from world_model.v2.backends.carry import carry as CR
    base = CR.CarryEpisode
    if getattr(base, "_same_worlds_strict", False):
        return

    class _Strict(base):
        _same_worlds_strict = True

        def __init__(self, *a, **k):
            k["strict_claw"] = True
            super().__init__(*a, **k)
    CR.CarryEpisode = _Strict
