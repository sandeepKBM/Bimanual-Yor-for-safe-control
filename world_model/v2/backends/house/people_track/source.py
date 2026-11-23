"""people_track/source.py -- the people SOURCE switch of the runtime shield.  SIMULATION ONLY.

    make_shield(sim, source="truth")    -> teleop.shield.Shield on sim.people_state (the original, bit-identical)
    make_shield(sim, source="tracker")  -> LookShield-capable PerceivedShield: head-camera detections -> KF tracks -> (conformal or k-sigma) inflated
                                           keep-out; optional look-before-move glance (`look=True`).  `sim.people_state` stays the GROUND TRUTH and is
                                           used for evaluation metrics only; the shield sees `PerceptionStack.proxy(sim)`.
Entry points: TeleopSim.make_shield(...) (teleop/sim.py), teleop.run --people tracker, flagship.simulate --people tracker, people_track.ps_run --cond.
"""
from __future__ import annotations

from dataclasses import replace

from world_model.v2.backends.house.teleop import shield as SH

PEOPLE_SOURCES = ("truth", "tracker")


def load_conformal(c):
    if c is None or c is False:
        return None
    from world_model.v2.perception.house.people_track.conformal import ConformalMargin
    if isinstance(c, ConformalMargin):
        return c
    return ConformalMargin.load(c)


def parse_cond(cond):
    """-> (PerceptionCfg or None for truth, UncertaintyCfg)"""
    from world_model.v2.backends.house.people_track import shield_pt as SPT
    from world_model.v2.perception.house.people_track import perception as PC
    base, *flags = cond.split("+")
    smap = "raycast"
    if "@" in base:
        base, smap = base.split("@")
    u = SPT.UncertaintyCfg()
    if "noinfl" in flags:
        u = replace(u, k_sigma=0.0, d_buffer=0.10, unseen_cap=False)     # original radius (0.30 + 0.10) on tracker output: isolates perception error from the margin policy
    if "soft" in flags:
        u = replace(u, soft_floor=0.05)
    if "buf" in flags:
        u = replace(u, d_buffer=0.10)
    if "nocap" in flags:
        u = replace(u, unseen_cap=False)
    if base == "truth":
        return None, u
    parts = base.split(":")
    if parts[0] == "param":
        sig, lat, drop = float(parts[1]), int(parts[2]), float(parts[3])
        return PC.PerceptionCfg(detector="param", sigma=sig, latency_ticks=lat, p_drop=drop), u
    pc = PC.PerceptionCfg(detector=parts[0], static_map=smap)
    sf = [f for f in flags if f.startswith("surf")]               # neural / fusion: '+surf' / '+surf5' = visible-surface centroid + 3 / 5 cm (no r=0.22 prior); default: the prior
    if sf:
        pc = replace(pc, neural_centroid="surf", neural_r_off=(float(sf[0][4:]) / 100.0 if sf[0][4:] else 0.03))
    return pc, u


def make_shield(sim, source="truth", cfg=None, perception="depth", look=False, look_cfg=None, conformal=None, ucfg=None, seed=0):
    """cfg: ShieldCfg (e.g. replace(ShieldCfg(), **PEOPLE_V2)).  perception: run_pt condition string ('depth', 'seg', 'param:0.1:3:0.0', with the +flags of
    parse_cond below).  look: enable the glance (LookCfg overrides via look_cfg).  conformal: ConformalMargin | path to its json | None (k-sigma)."""
    assert source in PEOPLE_SOURCES, source
    if source == "truth":
        return SH.Shield(cfg, occ=sim.occ, a_hw=sim.a_hw)
    from world_model.v2.backends.house.people_track import shield_pt as SPT
    from world_model.v2.perception.house.people_track import perception as PC
    from world_model.v2.backends.house.people_track.look import Looker, LookCfg
    pcfg, u0 = parse_cond(perception)
    assert pcfg is not None, "perception='truth' is the truth source; use source='truth'"
    u = ucfg or u0
    cm = load_conformal(conformal)
    if cm is not None:
        u = replace(u, conformal=cm, soft_floor=0.05 if u.soft_floor is None else u.soft_floor)
    perc = PC.PerceptionStack(sim, replace(pcfg, seed=seed))
    sh = SPT.PerceivedShield(perc, cfg, occ=(sim.occ_ctrl if getattr(sim, "loc", None) is not None else sim.occ), a_hw=sim.a_hw, ucfg=u)
    if look:
        sh.look = Looker(perc, look_cfg or LookCfg())
    return sh
