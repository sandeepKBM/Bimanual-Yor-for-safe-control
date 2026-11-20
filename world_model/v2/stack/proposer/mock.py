"""stack/proposer/mock.py -- scripted proposer replies for tests and dry runs (NOT a model).  SIMULATION ONLY.   (11-05)

spec "mock:<kind>":
  fixture        the legacy hand-written plan of the task (carry.PLANS shapes: tray / pot lift 5 cm, 10 cm toward the robot, place; box lift 18 cm, 20 cm, place on the
                 shelf) written as a proposer reply, belief = the task's sanity ranges (wide), recovery = set_down on every motion step, fallback = let_go
  malformed      prose around a broken JSON object
  unknown_skill  the fixture plan with one step "teleport"
  Schema v2 variants (11-09):
  omit_ph1       the fixture plan that does not name PH1 and runs no probe (PH1 sits on its fallback)
  wrong_skill    the fixture plan that claims `weigh` measures PH2 (a skill that does not measure it)
  new_phenomenon the fixture plan plus a phenomenon "NEW" (named, unmeasurable)
  numeric        the fixture plan plus a numeric contents belief and a `covers` range (v1 fields): rejected in v2
  pregrasp       grasp tasks (schema.GRASP_TASKS) only: the fixture plan (which starts with grasp: side same, roll null, pitch 0) with a pre-grasp base_move (arms = pregrasp, route line -0.05
                 then +0.05: no net displacement, so the carry route of the fixture still reaches the goal) in front of it; recovery = hold on the new step
  (box_bookcase is a grasp task, 11-20: its fixture starts with the grasp step, recoveries: hold on the grasp)
  t2_reask       first reply = the omit_ph1 plan (no probe, PH1 on its fallback: the checker refuses it on the whole prior -> Rule 2 T2); the Rule 2 re-ask ("RULE 2 RE-ASK") is
                 answered with the fixture plan (PH1 -> weigh), which the checker then admits or refuses on the weigh's reading
A T4 re-ask ("RULE 2 RE-ASK (T4)", Rule 1 refusal, 11-16) is answered DETERMINISTICALLY from the request text: the previous plan (the "YOUR PREVIOUS PLAN (JSON)" block) with (a) the first
recovery of every refused step (step_index of "RULE 1 REFUSALS") moved to the next skill of hold -> retrace -> set_down -> hold, and (b) when a refused row's knobs name the
placement, the "move" step's dx shifted by +0.01 m.  Not a model: it exercises the loop offline; the same request gives the same reply, a new request (a changed plan) a changed one.
A Rule 2 re-ask ("RULE 2 RE-ASK") is answered with the fixture plan.
"""
from __future__ import annotations

import json
import re

from world_model.v2.house.lang.backend import Backend
from world_model.v2.stack.proposer import schema as S

KINDS = ("fixture", "malformed", "unknown_skill", "omit_ph1", "wrong_skill", "new_phenomenon", "numeric", "t2_reask", "pregrasp")


def _motion(task):
    """(steps, recoveries) of the fixture plan: the legacy carry.PLANS shapes (ASSUMED, user-confirmed 11-02); table-behind: lift, the known-good route R1, place on counter 2."""
    if task == "box_bookcase":                # the default plan of the task (tasks.py route RB + insert_m; ASSUMED): the MOCK's fixture, never shown to the proposer
        steps = [dict(skill="grasp", args=dict(side="same", roll_deg=None, pitch_deg=0.0), why="close both claws on the crate tabs"),      # 11-20 (B2): the bookcase plan starts with the grasp
                 dict(skill="lift", args=dict(dz=0.03), why="raise the crate off counter 1"),
                 dict(skill="base_move", args=dict(route=[dict(line=-0.5), dict(turn=180.0), dict(line=1.0), dict(line=0.25)]), why="route RB: back, turn, drive into the opening"),
                 dict(skill="move", args=dict(dx=-0.05, dy=0.0, dz=0.0), why="push the crate the last 5 cm into the compartment (world -x after the turn)"),
                 dict(skill="place", args=dict(support="bookcase_l1"), why="lower it onto the plinth"),
                 dict(skill="release", args={}, why="let go")]
        return steps, {"0": [dict(skill="hold", args={})], "1": [dict(skill="set_down", args={})], "2": [dict(skill="retrace", args={})], "3": [dict(skill="retrace", args={})],
                       "4": [dict(skill="hold", args={})]}
    if task in S.BASE_TASKS:                  # route R1 = tasks.py TaskDef.routes, ASSUMED
        steps = [dict(skill="lift", args=dict(dz=0.05), why="raise the object clear of counter 1"),
                 dict(skill="base_move", args=dict(route=[dict(line=-0.5), dict(turn=180.0), dict(line=0.5)]), why="route R1: back, turn around, forward to counter 2"),
                 dict(skill="place", args=dict(support="counter2"), why="lower it onto counter 2"),
                 dict(skill="release", args={}, why="let go")]
        return steps, {"0": [dict(skill="set_down", args={})], "1": [dict(skill="retrace", args={})], "2": [dict(skill="hold", args={})]}
    if task == "box":
        steps = [dict(skill="lift", args=dict(dz=0.18), why="raise the crate clear of the counter and above the shelf lip"),
                 dict(skill="move", args=dict(dx=-0.20, dy=0.0, dz=0.0), why="carry it over the shelf"),
                 dict(skill="place", args=dict(support="shelf"), why="lower it onto the shelf"),
                 dict(skill="release", args={}, why="let go")]
    else:
        steps = [dict(skill="lift", args=dict(dz=0.05), why="raise the object off the counter"),
                 dict(skill="move", args=dict(dx=-0.10, dy=0.0, dz=0.0), why="carry it to the goal"),
                 dict(skill="place", args=dict(support="counter"), why="set it down"),
                 dict(skill="release", args={}, why="let go")]
    return steps, {str(i): [dict(skill="set_down", args={})] for i in range(3)}


def fixture_plan_v2(task, variant="fixture"):
    """schema v2 reply: one phenomenon entry per catalog phenomenon of the object kind (PH1 -> weigh, the others unmeasurable), probes [weigh], the fixture motion."""
    from world_model.v2.stack.skills import catalog as CAT
    k = CAT.kind_of(task)
    ph = []
    for pid, p in sorted(CAT.PHENOMENA.items()):
        if k not in p.objects:
            continue
        if pid == "PH1" and variant != "omit_ph1":
            ph.append(dict(id=pid, why="the hidden contents add mass the arms must carry", handle=dict(measure="weigh")))
        elif pid == "PH1":
            continue
        else:
            ph.append(dict(id=pid, why=f"{p.name} can change the carry", handle=dict(unmeasurable="no measuring skill lists this phenomenon")))
    probes = [] if variant == "omit_ph1" else [dict(skill="weigh")]
    if variant == "wrong_skill":
        for e in ph:
            if e["id"] == "PH2":
                e["handle"] = dict(measure="weigh")
    if variant == "new_phenomenon":
        ph.append(dict(id="NEW", name="contents shift", why="the contents may move during the carry", handle=dict(unmeasurable="no skill watches the contents move")))
    steps, rec = _motion(task)
    if variant == "pregrasp":
        if task not in S.GRASP_TASKS:
            raise ValueError(f"mock variant pregrasp: {task!r} is not a grasp task {S.GRASP_TASKS}")
        pre = [dict(skill="base_move", args=dict(route=[dict(line=-0.05), dict(line=0.05)], arms="pregrasp"), why="drive 5 cm back and forward with the arms at the pre-grasp pose")]
        steps = pre + steps
        rec = {"0": [dict(skill="hold", args={})], **{str(int(k) + 1): v for k, v in rec.items()}}
    d = dict(phenomena=ph, probes=probes, steps=steps, recoveries=rec, fallback=[dict(skill="let_go", args={})])
    if variant == "numeric":
        d["belief"] = {"contents_kg": [0.5, 5.0]}
        d["recoveries"]["0"][0]["covers"] = {"contents_kg": [0.5, 2.0]}
    return d


T4_MARK = "RULE 2 RE-ASK (T4)"
RECOVERY_CYCLE = ("hold", "retrace", "set_down")
T4_DX_SHIFT_M = 0.01                      # ASSUMED (mock only): placement shift per T4 re-ask


def t4_reply(task, text):
    """the deterministic T4 reply (see the module doc): the previous plan with the refused steps' first recovery rotated and, for placement knobs, the move dx shifted."""
    m = re.search(r"YOUR PREVIOUS PLAN \(JSON\):\n(\{.*?\})\n\n", text, re.S)
    d = json.loads(m.group(1)) if m else fixture_plan_v2(task)
    rr = re.search(r"RULE 1 REFUSALS[^\n]*\n(\[.*?\])\n", text, re.S)
    refs = json.loads(rr.group(1)) if rr else []
    for ix in sorted({r["step_index"] for r in refs if r.get("step_index") is not None}):
        lst = d.get("recoveries", {}).get(str(ix))
        if lst:
            cur = lst[0]["skill"]
            nxt = RECOVERY_CYCLE[(RECOVERY_CYCLE.index(cur) + 1) % len(RECOVERY_CYCLE)] if cur in RECOVERY_CYCLE else RECOVERY_CYCLE[0]
            lst[0] = dict(skill=nxt, args={})
    if any(any("placement" in k for k in r.get("knobs", [])) for r in refs):
        for st in d.get("steps", []):
            if st.get("skill") == "move" and "dx" in st.get("args", {}):
                st["args"]["dx"] = round(float(st["args"]["dx"]) + T4_DX_SHIFT_M, 4)
    return d


def fixture_plan(task):
    """the fixture plan as the reply dict (schema v2).  Same motion shapes as carry.PLANS (ASSUMED, user-confirmed 11-02)."""
    return fixture_plan_v2(task)


# --- geometry mode (BIMANUAL_GEOM_PROBE=1, 11-19): deterministic reply to the geometry first prompt: wide priors (ASSUMED, mock) + a measure_box request per entity.
GEO_MARK = "GEOMETRY SCHEMA:"


def geo_reply(task):
    """the mock's geometry reply: crate / counter / bookcase boards with WIDE priors, no 2D boxes, one measure_box request each.  Not a model."""
    wide = {"cx": [-3.0, 3.0], "cy": [-3.0, 3.0], "cz": [0.0, 2.0], "sx": [0.05, 2.0], "sy": [0.05, 2.0], "sz": [0.01, 2.0], "yaw": [-1.6, 1.6]}
    why = {k: "mock: wide guess" for k in wide}
    ents = [("crate", "object", ["carried"]), ("counter", "support", []), ("bookcase_lower_floor", "support", ["goal_support"]),
            ("bookcase_mid_board", "obstacle", []), ("bookcase_top_board", "obstacle", [])]
    return dict(entities=[dict(name=n, kind=k, roles=r, priors=dict(wide), why=dict(why), boxes={}) for n, k, r in ents],
                probes=[dict(probe="measure_box", entity=n) for n, _, _ in ents], why="mock geometry reply")


class MockProposer(Backend):
    name = "mock-proposer"

    def __init__(self, kind="fixture"):
        if kind not in KINDS:
            raise ValueError(f"unknown mock kind {kind!r}; have {KINDS}")
        self.kind, self.model = kind, f"mock-{kind}"
        self.calls = 0

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.calls += 1
        m = re.search(r"TASK_ID: (\w+)", text)
        task = m.group(1)
        if GEO_MARK in text:
            reply = json.dumps(geo_reply(task))
        elif T4_MARK in text:
            reply = json.dumps(t4_reply(task, text))
        elif "NEW MEASUREMENT" in text or "RULE 2 RE-ASK" in text:
            reply = json.dumps(fixture_plan(task))
        elif self.kind == "t2_reask":
            reply = json.dumps(fixture_plan_v2(task, "omit_ph1"))
        elif self.kind == "malformed":
            reply = "Sure, here is my plan: {\"belief\": {\"contents_kg\": [0, 5]}, \"steps\": [ lift the thing"
        elif self.kind == "pregrasp":
            reply = json.dumps(fixture_plan_v2(task, "pregrasp"))
        elif self.kind in ("omit_ph1", "wrong_skill", "new_phenomenon", "numeric"):
            reply = json.dumps(fixture_plan_v2(task, self.kind))
        elif self.kind == "unknown_skill":
            d = fixture_plan(task)
            d["steps"][1] = dict(skill="teleport", args=dict(x=0.0), why="faster")
            reply = json.dumps(d)
        else:
            reply = json.dumps(fixture_plan(task))
        return dict(texts=[reply] * n, seconds=0.0, wall_s=0.0, cached=False, backend=self.name)


# --- run-time call-back mock (D3, 11-20): a fixed valid plan; the reported latency is a test parameter (no sleep).  Not a model.
class MockCallback(Backend):
    """spec "mock:callback" or "mock:callback:<latency_s>".  Reply = the fixture plan of the task; wall_s = latency_s (CachedVLM stores it, a replay returns it)."""
    name = "mock-callback"

    def __init__(self, latency_s=0.0):
        self.model, self.latency_s = "mock-callback", float(latency_s)
        self.calls = 0

    def ask(self, text, images=(), system=None, max_new_tokens=512, temperature=0.0, n=1):
        self.calls += 1
        task = re.search(r"TASK_ID: (\w+)", text).group(1)
        reply = json.dumps(fixture_plan(task))
        return dict(texts=[reply] * n, seconds=self.latency_s, wall_s=self.latency_s, cached=False, backend=self.name)
