"""nero/contents/geo_box_fixtures.py -- generate the mock proposer's 2D-box fixtures for box_bookcase worlds from the sim segmentation.  SIMULATION ONLY, no network.

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<free gpu> PYTHONPATH=. python -m world_model.v2.runs.carry.geo_box_fixtures --worlds 0-9
    (MUJOCO_GL=osmesa works too: CPU, slower)

One JSON per world -> the task fixture folder (proposer/mock.fixture_dir: the YAML mock.fixture_dir, else proposer/fixtures/geo_boxes_<task>)/w<ii>.json:
    {"task", "world", "size": [w, h], "segmentation", "photos": [labels], "entities": [{"name", "kind", "roles", "boxes": {photo: [u0, v0, u1, v1]}}, ...]}
`entities[i]` is the part of a GEO_REPLY_FORMAT entity that the photos decide (name, kind, roles, boxes); priors / why / probes are the mock's own.  Each box = the tight pixel box (a support's box also encloses the entities resting on it: CARRIES) of the
entity's visible segment in that photo (a photo where it has < MIN_VIS_PX pixels is omitted; an entity seen in no photo is omitted).  Names = the sim entity names; roles: crate carried,
counter start_support, bookcase_l1_floor goal_support.  Every written fixture is re-bound with geom_bind.bind_from_views and must bind with no refusal, else the generator stops.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


TASK = "box_bookcase"


def scene_names(task):
    """-> (roles, kinds, carries) of a task's scene, by sim entity name: the carried object (carried), the start support's geom (start_support), the goal support's geom (goal_support, none when the goal IS
    the start support: the fixed tray / pot tasks).  carries: a support's box also encloses what rests on it (an annotator boxes the whole counter; a tight box of the visible part is smaller than the
    crate's box and would win the crate's pixels)."""
    from world_model.v2.core.worlds import base_scene as B
    goal = next(s["geom"] for s in B.scene_of(task)["supports"] if s.get("goal"))
    roles = {B.CARRIED: ["carried"], B.START_GEOM: ["start_support"]}
    if goal != B.START_GEOM:
        roles[goal] = ["goal_support"]
    return roles, {B.CARRIED: "object", B.START_GEOM: "support", goal: "support"}, {B.START_GEOM: (B.CARRIED,)}


def out_dir_of(task):
    """the fixture folder of `task`: the one proposer/mock.fixture_dir reads (the task's YAML mock.fixture_dir, else proposer/fixtures/geo_boxes_<task>/)."""
    from world_model.v2.proposer import mock as MK
    return MK.fixture_dir(task)


def fixture_from_views(world_i, views, geom_ent, size, task=TASK):
    """-> the fixture dict for one world from segmentation views (pure: no simulation)."""
    from world_model.v2.backends import geom_bind as GB
    pix = GB._pixels(views, geom_ent)
    ROLES, KINDS, CARRIES = scene_names(task)
    ents = []
    for n in sorted(set(geom_ent.values())):
        boxes = {}
        for v in views:
            p = pix[v["label"]].get(n)
            if p is not None and len(p[0]) >= GB.MIN_VIS_PX:
                bx = GB._pbox(*p)
                for c in CARRIES.get(n, ()):
                    pc = pix[v["label"]].get(c)
                    if pc is not None:
                        cb = GB._pbox(*pc)
                        bx = [min(bx[0], cb[0]), min(bx[1], cb[1]), max(bx[2], cb[2]), max(bx[3], cb[3])]
                boxes[v["label"]] = bx
        if boxes:
            ents.append(dict(name=n, kind=KINDS.get(n, "obstacle"), roles=ROLES.get(n, []), boxes=boxes))
    return dict(task=task, world=int(world_i), size=list(size), segmentation="privileged sim segmentation (ASSUMED stand-in)", photos=[v["label"] for v in views], entities=ents)


def make(world_i, out_dir=None, size=None, task=TASK):
    from world_model.v2.backends import geom_bind as GB
    from world_model.v2.perception.carry import plan_images as PI
    from world_model.v2.envs.table_behind import worlds as SM
    from world_model.v2.runs.carry import box_score as BSC
    _, w = SM.behind_world(task, world_i)
    m, d = BSC._settled(w, task)
    size = PI.room_size() if size is None else size
    views = GB.segmentation_views(m, d, w, size=size)
    gm = GB.sim_geom_map(m, task)
    fx = fixture_from_views(world_i, views, gm, size, task)
    b = GB.bind_from_views(dict(entities=fx["entities"]), views, gm)
    if b.refusal is not None:
        raise RuntimeError(f"world {world_i}: the generated boxes do not bind: {b.refusal['evidence']}")
    out_dir = Path(out_dir) if out_dir is not None else out_dir_of(task)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"w{world_i:02d}.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(fx, indent=1) + "\n")
    os.replace(tmp, p)
    return p, fx


def _worlds(s):
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0-9")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--out", default=None, help="default: the task's fixture folder (geo_boxes/ for box_bookcase)")
    a = ap.parse_args(argv)
    for i in _worlds(a.worlds):
        p, fx = make(i, a.out, task=a.task)
        print(f"w{i:02d}: {len(fx['entities'])} entities -> {p}", flush=True)


if __name__ == "__main__":
    main()
