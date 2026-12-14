"""K9 gate (owner-written, 11-16): Rule 4 (checks/rule4.py) on synthetic callables.  SIMULATION ONLY (pure).

  accepted only if the transfer AND the at-target rest (AND the next step, for an in-air target) pass on all of Theta_t
  a missing landing / missing phase is never accepted; no candidate is checked twice; refusal after max_rounds keeps the log
  trap: accepted only when a set-down target is offered
"""
from __future__ import annotations

from dataclasses import dataclass


from world_model.v2.checks import theta as TH
from world_model.v2.checks import rule4 as R4
from world_model.v2.checks.row import Row

TIMES = [0.0, 0.25, 0.5]
THETA = TH.ThetaSet.box(m=(2.5, 3.0))


@dataclass(frozen=True)
class Tg:
    name: str
    landing: str
    requires_next: bool


def cm(plan, S, t):
    ok = plan in ("slow_retrace", "rest", "next_ok")
    return Row(f"m[{plan}]", ok, margin=1.0 if ok else -1.0, guarantee="proof" if ok else "refuted")


def lo(landing, S):
    if landing in ("set_down:start", "hold:lift"):
        return Row(f"l[{landing}]", True, margin=1.0, guarantee="proof")
    return Row(f"l[{landing}]", False, guarantee="missing", why="no witness")


def programs_at(tg, phase):
    if phase == "transfer":
        plan = "slow_retrace" if tg.name != "bad_transfer" else "fast"
        return [TH.RecoveryProgram.fixed(f"tr:{tg.name}", plan, tg.landing)]
    if phase == "here":
        return [TH.RecoveryProgram.fixed(f"rest:{tg.name}", "rest", tg.landing)]
    if phase == "next":
        if tg.name == "hold_ok_next":
            return [TH.RecoveryProgram.fixed("n", "next_ok", "set_down:start")], TIMES, cm, lo
        if tg.name == "hold_no_next":
            return None
        return [TH.RecoveryProgram.fixed("n", "fast", "set_down:start")], TIMES, cm, lo
    raise ValueError(phase)


def check(tg):
    return R4.check_target(tg, None, THETA, programs_at, TIMES, cm, lo)


def test_check_target_parts():
    assert check(Tg("set_down", "set_down:start", False))[0]
    assert not check(Tg("bad_transfer", "set_down:start", False))[0]          # transfer fails
    assert not check(Tg("let_go", "let_go:carry", False))[0]                  # landing missing
    assert check(Tg("hold_ok_next", "hold:lift", True))[0]                    # in-air with a viable next step
    ok, rows, _ = check(Tg("hold_no_next", "hold:lift", True))
    assert not ok and any(r.guarantee == "missing" for r in rows)
    assert not check(Tg("hold_bad_next", "hold:lift", True))[0]
    ok, rows, adm = check(Tg("set_down", "set_down:start", False))
    assert adm["guarantee"] == "proof" and {a["name"] for a in adm["assumptions"]} >= {"MAX_ROUNDS", "K", "NODE_CAP"}


def test_loop_trap_and_no_repeats():
    seen = []

    def chk(tg):
        seen.append(tg.name)
        return check(tg)

    def propose_with_setdown(state, th, fails):
        return [Tg("hold_bad_next", "hold:lift", True), Tg("let_go", "let_go:carry", False)] if len(seen) < 2 else \
               [Tg("hold_bad_next", "hold:lift", True), Tg("set_down", "set_down:start", False)]
    acc, log = R4.loop(None, THETA, propose_with_setdown, chk, max_rounds=3)
    assert acc is not None and acc.name == "set_down"
    assert seen.count("hold_bad_next") == 1                                    # never checked twice

    seen.clear()

    def propose_no_setdown(state, th, fails):
        return [Tg("hold_bad_next", "hold:lift", True), Tg("let_go", "let_go:carry", False)]
    acc, log = R4.loop(None, THETA, propose_no_setdown, chk, max_rounds=3)
    assert acc is None and len(log) >= 1 and log[-1].get("note") == "the proposer offered no new target"

    seen.clear()
    rounds = iter(range(100))

    def propose_endless(state, th, fails):
        return [Tg(f"bad{next(rounds)}", "let_go:x", False)]
    acc, log = R4.loop(None, THETA, propose_endless, chk, max_rounds=3)
    assert acc is None and len(log) == 3


# ---------------------------------------------------------------------------------------------------------- physics (box trap, closed_chain), slow
