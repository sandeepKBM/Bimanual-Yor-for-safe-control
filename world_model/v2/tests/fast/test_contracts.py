"""tests/fast/test_contracts.py: the sim classes stay under their core/contracts.py base classes (pure: reads source, imports nothing).

For each implementation: its class statement names the contract as a base, and its body defines every abstract method of the
contract (the implementations listed here are the roots of their families; subclasses inherit the methods).
"""
from __future__ import annotations

import ast
from pathlib import Path

V2 = Path(__file__).resolve().parents[2]

IMPLEMENTATIONS = [                       # (file, class, contract)
    ("backends/carry/carry.py", "CarryEpisode", "Episode"),
    ("backends/pan/segments.py", "Episode", "Episode"),
    ("robots/yor_base/drive.py", "BaseDriver", "BaseDriver"),
    ("controllers/flmpc/mpc_fl.py", "FLMPC", "MPC"),
    ("backends/hold_ctl.py", "Ctl", "Controller"),
    ("controllers/house/fl_ctl.py", "Ctl", "Controller"),
]


def _abstract_methods():
    tree = ast.parse((V2 / "core" / "contracts.py").read_text())
    out = {}
    for c in tree.body:
        if isinstance(c, ast.ClassDef):
            out[c.name] = {f.name for f in c.body if isinstance(f, ast.FunctionDef)
                           and any(getattr(d, "id", None) == "abstractmethod" for d in f.decorator_list)}
    return out


def test_implementations_subclass_their_contract():
    abstract = _abstract_methods()
    bad = []
    for path, cls, contract in IMPLEMENTATIONS:
        tree = ast.parse((V2 / path).read_text())
        node = next((c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls), None)
        if node is None:
            bad.append(f"{path}: no class {cls}")
            continue
        bases = {ast.unparse(b) for b in node.bases}
        if f"CT.{contract}" not in bases:
            bad.append(f"{path}:{node.lineno} {cls} bases {sorted(bases)} lack CT.{contract}")
        defined = {f.name for f in node.body if isinstance(f, ast.FunctionDef)}
        missing = abstract[contract] - defined
        if missing:
            bad.append(f"{path}:{node.lineno} {cls} lacks {sorted(missing)}")
    assert not bad, "\n".join(bad)
