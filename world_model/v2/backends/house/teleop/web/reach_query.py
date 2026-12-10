"""teleop/web/reach_query.py -- "can I pick <object> from here?" answered by an INJECTED pick planner on a COPY of the sim.  SIMULATION ONLY.

    rq = ReachQuery(planner)             # planner(model, data, target: dict) -> GraspPlan | PickRefusal   (duck-typed; may raise PlannerUnavailable)
    rq.submit(sim, job)                  # SIM THREAD only: copies sim.d (cheap mj_copyData), hands the copy to ONE worker thread; never touches the live data
    for r in rq.take(): ...              # any thread: finished `pick_reach_result` dicts (each once)

Read-only: nothing here selects, moves or arms anything.  The planner runs on a copy of the model and a copy of the data, off the sim thread
(one `reachwork` thread, the same pattern as PickSession's `pickwork`).  Answer rules (never guessed):
    GraspPlan                      -> YES   (arms, grasp summary, clearance_min_m, joint_margin_min_rad)
    PickRefusal (any code)         -> NO    (code, why, evidence, binding = the first numeric evidence item unless evidence has `binding`)
    PlannerUnavailable / exception -> UNKNOWN (why)      -- never YES without a plan
A job = dict(req=<echo>, chosen_id, label, target=dict(center, half_extents, yaw, mass_kg, name), stale=bool, rule=str).
"""
from __future__ import annotations

import copy
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from world_model.v2.backends.house.teleop.web.pick_link import clean
from world_model.v2.core.planner_unavailable import PlannerUnavailable


def _binding(evidence):
    if not isinstance(evidence, dict):
        return None
    if "binding" in evidence:
        return clean(evidence["binding"])
    for k, v in evidence.items():
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            return clean({"name": str(k), "value": v})
    return None


def summarise(res):
    """plan / refusal object -> the answer fields of `pick_reach_result` (duck-typed on the frozen planners/pick_grasp contract)."""
    if res is not None and hasattr(res, "code") and hasattr(res, "why"):
        ev = getattr(res, "evidence", None) or {}
        return dict(answer="NO", refusal=dict(code=str(res.code), why=str(res.why), evidence=clean(ev), binding=_binding(ev)))
    if res is not None and hasattr(res, "arms") and hasattr(res, "grasp"):
        g = getattr(res, "grasp", None)
        return dict(answer="YES", arms=list(res.arms), grasp=clean(g) if isinstance(g, dict) else None,
                    clearance_min_m=clean(getattr(res, "clearance_min_m", None)), clearance_pair=clean(getattr(res, "clearance_pair", None)),
                    joint_margin_min_rad=clean(getattr(res, "joint_margin_min_rad", None)),
                    n_candidates=clean(getattr(res, "n_candidates", None)), n_ik=clean(getattr(res, "n_ik", None)))
    return dict(answer="UNKNOWN", why=f"the planner returned neither a plan nor a refusal ({type(res).__name__})")


def _copy_model(m):
    try:
        return copy.copy(m)
    except Exception:      # noqa: BLE001  (read-only use then; the planner must not edit the model)
        return m


class ReachQuery:
    def __init__(self, planner):
        self.planner = planner
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reachwork")
        self._lock = threading.Lock()
        self._done = queue.Queue()
        self._pending = 0

    def busy(self):
        with self._lock:
            return self._pending > 0

    def submit(self, sim, job):
        """SIM THREAD.  Snapshot the data now (the world as the operator sees it), plan later on the worker thread."""
        d = mujoco.MjData(sim.m)
        mujoco.mj_copyData(d, sim.m, sim.d)
        m = sim.m
        with self._lock:
            self._pending += 1
        self._ex.submit(self._run, job, m, d)

    def _run(self, job, m, d):
        base = dict(type="pick_reach_result", req=job.get("req"), text=job.get("text"), status="CHOSEN", chosen_id=job.get("chosen_id"), label=job.get("label"),
                    rule=job.get("rule"), stale=bool(job.get("stale")))
        try:
            res = self.planner(_copy_model(m), d, job["target"])
            out = summarise(res)
        except PlannerUnavailable as e:
            out = dict(answer="UNKNOWN", why=str(e))
        except Exception as e:      # noqa: BLE001
            out = dict(answer="UNKNOWN", why=f"planner error: {type(e).__name__}: {str(e)[:160]}")
        base.update(out)
        if base["answer"] != "YES":
            base.setdefault("why", (base.get("refusal") or {}).get("why", ""))
        with self._lock:
            self._pending -= 1
        self._done.put(clean(base))

    def take(self):
        out = []
        while True:
            try:
                out.append(self._done.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        self._ex.shutdown(wait=False, cancel_futures=True)
