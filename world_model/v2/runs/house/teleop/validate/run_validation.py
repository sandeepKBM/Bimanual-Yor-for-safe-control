"""SafeTeleop validation runner.  Starts one loopback server per scenario group, runs the scripted WebSocket scenarios, writes
DIR/results.jsonl, DIR/summary.md, DIR/config.json and DIR/<group>_server.log.  Exits 0 even when scenarios fail (the table is the result).
SIMULATION ONLY: the servers bind 127.0.0.1; ports must be in 8850-8899.

  python -m world_model.v2.runs.house.teleop.validate.run_validation --port-base 8860 --out DIR [--only 1,10,13] [--fps 30]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

from world_model.v2.runs.house.teleop.validate import checks as K
from world_model.v2.runs.house.teleop.validate import scenarios as S
from world_model.v2.runs.house.teleop.validate.client import Client

READY_LINE = "listening on 127.0.0.1"


def git_head(cwd):
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:      # noqa: BLE001
        return None


def versions():
    out = dict(python=sys.version.split()[0], platform=platform.platform())
    for m in ("mujoco", "aiohttp", "numpy"):
        try:
            out[m] = __import__(m).__version__
        except Exception:      # noqa: BLE001
            out[m] = None
    return out


def start_server(group, port, fps, token, out, extra, env):
    log = open(out / f"{group}_server.log", "w")
    args = [sys.executable, "-u", "-m", "world_model.v2.runs.house.teleop.web.server", "--scene", "h5", "--shield", "--token", token, "--port", str(port),
            "--fps", str(fps), "--episode", "on"] + S.GROUPS[group]["args"] + list(extra)
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return p, args, log


def wait_ready(p, path, timeout=180.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            return False
        try:
            if READY_LINE in Path(path).read_text():
                return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


def stop_server(p):
    """terminate by PID / process group of the server this runner started (its render child shares the session)."""
    if p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(40):
        if p.poll() is not None:
            return
        time.sleep(0.25)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def count_tracebacks(path):
    try:
        return Path(path).read_text().count("Traceback (most recent call last)")
    except OSError:
        return None


async def run_group(group, port, a, out, only, cfg, results, env):
    items = [(ids, fn) for ids, fn in S.GROUPS[group]["items"] if only is None or set(ids) & only]
    if not items:
        return None
    p, args, log = start_server(group, port, a.fps, a.token, out, a.server_arg, env)
    info = dict(group=group, port=port, cmd=" ".join(args), pid=p.pid)
    try:
        if not wait_ready(p, out / f"{group}_server.log"):
            info["error"] = "server did not print the ready line"
            for ids, _ in items:
                results.extend(r.to_dict() for r in S.failed_result([i for i in ids if only is None or i in only], group, info["error"]))
            return info
        c = Client(port, a.token, wall_factor=a.wall_factor)
        try:
            info["sim_ready_wall_s"] = round(await c.open(ready_timeout=a.ready_timeout), 1)
            for ids, fn in items:
                t0 = time.time()
                try:
                    rs = await asyncio.wait_for(S.run_one(c, ids, fn, cfg, group), a.scenario_timeout)
                except asyncio.TimeoutError:
                    rs = S.failed_result(ids, group, f"scenario wall timeout {a.scenario_timeout:.0f} s")
                for r in rs:
                    d = r.to_dict()
                    if only is not None and d["id"] not in only:
                        continue
                    d["wall_s"] = round(time.time() - t0, 1)
                    d["group"] = group
                    problems = K.validate_result(d)
                    if problems:
                        d["notes"] += " | schema: " + "; ".join(problems)
                    results.append(d)
                    with open(out / "results.jsonl", "a") as f:
                        f.write(json.dumps(d) + "\n")
                    print(f"[{group}] {d['id']:>3} {'PASS' if d['passed'] else 'FAIL'}  {d['name']}  ({d['wall_s']} s)", flush=True)
            info["client_disconnects"], info["client_errors"] = c.disconnects, c.errors[:10]
        except Exception as e:      # noqa: BLE001
            info["error"] = f"{type(e).__name__}: {e}"
        finally:
            await c.close()
    finally:
        stop_server(p)
        log.close()
        info["server_tracebacks"] = count_tracebacks(out / f"{group}_server.log")
    return info


def write_summary(out, results, groups_info, cfg_meta):
    lines = ["# SafeTeleop validation run", "",
             f"host {cfg_meta['host']}, MUJOCO_GL={cfg_meta['MUJOCO_GL']}, CUDA_VISIBLE_DEVICES={cfg_meta['CUDA_VISIBLE_DEVICES']}, fps {cfg_meta['fps']}, git {cfg_meta['git_head']}", "",
             f"{sum(r['passed'] for r in results)} / {len(results)} scenarios passed", ""]
    lines.append(K.summary_table(results))
    for r in results:
        if not r["passed"]:
            lines.append(f"## {r['id']} {r['name']}: failed checks")
            for ch in r["checks"]:
                if not ch["ok"]:
                    lines.append(f"- {ch['what']}: value {ch['value']}, expected {ch['expect']}")
            if r["notes"]:
                lines.append(f"- notes: {r['notes']}")
            lines.append("")
    lines.append("## Servers")
    for g in groups_info:
        lines.append(f"- {g['group']}: port {g['port']}, tracebacks in server log {g.get('server_tracebacks')}, client disconnects {g.get('client_disconnects')}, "
                     f"error {g.get('error')}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port-base", type=int, required=True, help="first port; one port per group (8850-8899)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma-separated scenario ids, e.g. 1,10,13,7b")
    ap.add_argument("--fps", type=float, default=30.0, help="server render fps")
    ap.add_argument("--token", default="smoke123")
    ap.add_argument("--server-arg", action="append", default=[], help="extra server argument (repeatable)")
    ap.add_argument("--scenario-timeout", type=float, default=1800.0, help="wall seconds per scenario")
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    ap.add_argument("--wall-factor", type=float, default=12.0, help="wall seconds allowed per sim second in waits (raise on slow CPU hosts)")
    ap.add_argument("--transport-sim-s", type=float, default=240.0)
    ap.add_argument("--pick-sim-s", type=float, default=300.0)
    a = ap.parse_args(argv)
    if not 8850 <= a.port_base <= 8899 - len(S.GROUPS) + 1:
        sys.exit("ports must be in 8850-8899")
    only = None if a.only is None else {s.strip() for s in a.only.split(",") if s.strip()}
    if only is not None and not only <= set(S.all_ids()):
        sys.exit(f"unknown scenario ids {sorted(only - set(S.all_ids()))}; known {S.all_ids()}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("")
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env.setdefault(k, "1")
    here = Path(__file__).resolve().parents[6]
    env["PYTHONPATH"] = str(here) + os.pathsep + env.get("PYTHONPATH", "")
    meta = dict(host=platform.node(), MUJOCO_GL=env.get("MUJOCO_GL"), CUDA_VISIBLE_DEVICES=env.get("CUDA_VISIBLE_DEVICES"), fps=a.fps, git_head=git_head(here),
                versions=versions(), started=time.strftime("%Y-%m-%d %H:%M:%S"), argv=sys.argv, only=sorted(only) if only else "all",
                thresholds="ASSUMED harness test thresholds are the `expect` text of each check row")
    results, infos = [], []
    cfg = dict(transport_sim_s=a.transport_sim_s, pick_sim_s=a.pick_sim_s)
    for i, g in enumerate(S.GROUPS):
        info = asyncio.run(run_group(g, a.port_base + i, a, out, only, cfg, results, env))
        if info is not None:
            infos.append(info)
    meta["groups"] = infos
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "config.json").write_text(json.dumps(meta, indent=2, default=str))
    write_summary(out, results, infos, meta)
    print(f"{sum(r['passed'] for r in results)} / {len(results)} passed; summary {out / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
