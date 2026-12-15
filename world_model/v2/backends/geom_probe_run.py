"""backends/geom_probe_run.py -- run a geometry probe request against the sim and write the READINGS into a GeometrySet.  SIMULATION ONLY.   (11-19)

Pipeline: Codex's request {probe, entity} -> sim target name (explicit mapping; Phase 8 will derive it from Codex's 2D boxes) -> geom_probe.lab_clouds (four lab cameras,
depth noise `noise`) -> geom_probe.measure_box -> one stack.geometry.Reading per OBSERVED field whose (target, field) has an error-table entry.

Fail closed: a field with no table entry gets NO reading (never a default error); a field the cameras did not observe gets none; a failed fit gives none.
Segmentation = the privileged sim segmentation (ASSUMED stand-in until Phase 8).  err_table = {target: {field: half_width}} (MEASURED once the noise study of
nero/results/geom_noise_2026-11-19/ exists; today the caller supplies it, e.g. a test table).
"""
from __future__ import annotations

import json
import math, re

import numpy as np

from world_model.v2.core import geometry as G

PROBES = ("measure_box", "measure_support")
EXTRA_FIELDS = (G.TOP,)            # study-table keys beside the box fields: the measured top height of a support


def err_table_from_study(path):
    """read the owner's study JSON {target: {field: {"max": half_width, "n": int}}} -> (err_table {target: {field: half_width}}, n_table {target: {field: n}})."""
    with open(path) as fh:
        raw = json.load(fh)
    errs, ns = {}, {}
    for tgt, fl in raw.items():
        errs[tgt], ns[tgt] = {}, {}
        for f, rec in fl.items():
            if f not in G.FIELDS and f not in EXTRA_FIELDS:
                raise ValueError(f"study {path}: {tgt}: unknown field {f!r}")
            errs[tgt][f] = float(rec["max"])
            ns[tgt][f] = rec.get("n")
    return errs, ns


def _observed_fields(res):
    """-> {field: (value, observed, faces_used)} from a geom_probe.measure_box result: the 'fields' form, or the flat form (fit_ok gates all seven)."""
    if isinstance(res.get("fields"), dict):
        return {f: (float(v["value"]), bool(v.get("observed", True)), v.get("faces_used")) for f, v in res["fields"].items() if f in G.FIELDS}
    if not res.get("fit_ok"):
        return {}
    return {f: (float(res[f]), True, None) for f in G.FIELDS if f in res}


def run_probe(request, m, d, world, gs, err_table, noise="clean", rng=None, mapping=None, n_table=None, clouds=None):
    """run one probe request; write the readings into `gs` and return them.
    request: dict(probe="measure_box"|"measure_support", entity=<Codex's name>, target=<sim entity name> optional; else mapping[entity]); optional support_top_z (m).
    err_table {target: {field: half_width}}; n_table {target: {field: n}} (optional, goes into Reading.n).  clouds: reuse a lab_clouds result (else rendered here)."""
    from world_model.v2.perception.carry import geom_probe as GP
    probe, entity = request.get("probe"), request.get("entity")
    if probe not in PROBES:
        raise ValueError(f"unknown probe {probe!r}; have {PROBES}")
    if entity not in gs.entities:
        raise ValueError(f"probe entity {entity!r} is not in the geometry set (have {sorted(gs.entities)})")
    target = request.get("target") or (mapping or {}).get(entity)
    if not target:
        raise ValueError(f"no sim target for entity {entity!r} (pass request['target'] or mapping)")
    ids = GP.entity_geoms(m, target)
    if clouds is None:
        clouds = GP.lab_clouds(m, d, world, noise=noise, rng=rng)
    res = GP.measure_box(clouds, ids, support_top_z=request.get("support_top_z"))
    tab, ntab = (err_table or {}).get(target, {}), (n_table or {}).get(target, {})
    nm = f"lab_clouds noise={noise if isinstance(noise, str) else 'custom'}; {GP.SEGMENTATION}"
    out = []
    for f, (val, observed, faces) in _observed_fields(res).items():
        if not observed or not math.isfinite(val) or f not in tab:     # no table entry = no reading (fail closed)
            continue
        note = f"{probe} on sim target {target!r}; n_points={res.get('n_points')}, n_cams={res.get('n_cams')}" + (f"; faces_used={faces}" if faces is not None else "")
        r = G.Reading(probe=probe, value=val, err=float(tab[f]), guarantee="sampled", noise_model=nm, n=ntab.get(f), source="MEASURED", note=note)
        gs.add_reading(entity, f, r)
        out.append(r)
    return out


# =================================================================================================================================================================================
# The SCENE probe -- every entity's seven fields from the four room cameras.
#
# Every support is a free-standing piece measured as one solid block.  Its vertical faces are often hidden or lost in the noise, so the rules below fill the fields a plain fit does not observe.
#
# MODEL (the rules; the study worlds satisfy them by construction, so the error table can NOT cover a violation):
#   C11 fallback when a slab's own vertical faces are not seen: the footprint = the minimum-area rectangle of the points on its top plane (geom_probe.top_footprint); a partly occluded top gives a smaller rectangle (the table carries it).
#   C7  a free slab (counter, pan_table): bottom edge = the 1st percentile of the z of its points on its best vertical face (geom_probe.face_bottom_z); sz = top_z - bottom.
#   C8  the crate rests on the counter: support_top_z = the counter's MEASURED top_z (not a truth value).
# MEASURED: plane offsets, top_z, yaw, floor z.  Segmentation is the privileged sim one (ASSUMED stand-in).  The error table is MEASURED per (entity, field) over a study run (max over n).
# =================================================================================================================================================================================
from world_model.v2.core.worlds import base_scene as _BSC
from world_model.v2.core import tasks as _TK
CARRIED = _BSC.CARRIED
SCENE_ENTITIES = (CARRIED,) + tuple(n for n in _BSC.all_entity_names() if n != CARRIED)      # every sim entity of every task scene (a task's own: GP.entity_names(task))
FREE_SLABS = SCENE_ENTITIES[1:]          # the free-standing supports (counters, stands, tables, wall shelf): measured as solid blocks (C7, C11)
TASK_DATA_PREFIXES = ("cup",)                  # USER 12-06 "Task data, not measured": the mug bodies (cup0, cup1, ...) of the tray scenes are never measured entities; they are known from the task


def _task_data(e):
    return any(e.startswith(p) for p in TASK_DATA_PREFIXES)


def scene_kind(task):
    """the prefix of the error-table keys of a task's scene: "stand" = the MolmoSpaces furniture scene (a support with `asset`), else TaskDef.kind: 'tray' (tray2 / tray4 / tray6 and their
    _behind forms), 'pot', 'box' (the wall shelf scene and the table-behind box)."""
    td = _TK.task(str(task))
    return "stand" if any(s.get("asset") for s in _BSC.scene_of(td)["supports"]) else td.kind


def table_key(kind, target):
    """error-table key of `target` in the scene of `kind`: '<kind>:<target>'."""
    return f"{kind}:{target}"


def scene_tables(errs, ns, kind):
    """(errs, ns) as run_scene reads them for a scene of `kind`: the entries '<kind>:<target>' under the plain <target> name.  A table measured in another kind of scene is never used."""
    return tuple({k.split(":", 1)[1]: v for k, v in tab.items() if k.startswith(kind + ":")} for tab in (errs, ns))


def measure_scene(clouds, m, entities=SCENE_ENTITIES, rng=None, scene_entities=None):
    """-> (derived, info).  derived = {entity: {field: dict(value, how)}} for the fields of G.FIELDS (+ 'top_z' where the entity's own fit observes it); a field that cannot be built is absent (MISSING).
    info = dict(notes) for the report.  No hidden truth is read: `m` is used for the segmentation ids only."""
    from world_model.v2.perception.carry import geom_probe as GP
    scene_entities = SCENE_ENTITIES if scene_entities is None else scene_entities
    ents = [e for e in entities if e in scene_entities and not _task_data(e)]
    ids = {e: GP.entity_geoms(m, e, GP.SCENE_ENTITY_NAMES) for e in ents}
    der = {e: {} for e in ents}
    info = dict(notes=[])

    def put(e, f, v, how):
        if v is not None and math.isfinite(v):
            der[e][f] = dict(value=float(v), how=how)

    r1 = {e: GP.measure_box(clouds, ids[e], rng=np.random.default_rng(0) if rng is None else rng) for e in ents if e != CARRIED}
    # ---- free slabs and the crate (C7, C8)
    for e in FREE_SLABS:
        if e not in r1:
            continue
        fl = r1[e]["fields"]
        for f in ("cx", "cy", "sx", "sy", "yaw", "top_z"):
            if fl[f]["observed"]:
                put(e, f, fl[f]["value"], "own fit: " + "/".join(fl[f]["faces_used"]))
        tf = None
        if fl["top_z"]["observed"] and not all(fl[f]["observed"] for f in ("cx", "cy", "sx", "sy", "yaw")):     # C11: the vertical faces are hidden by the noise: the footprint of the top plane
            tf = GP.top_footprint(clouds, ids[e], fl["top_z"]["value"])
            if tf is not None:
                for f in ("cx", "cy", "sx", "sy", "yaw"):
                    if f not in der[e]:
                        put(e, f, tf[f], f"C11 top-plane footprint ({tf['n_points']} points)")
        faces = r1[e]["faces"]
        if tf is not None:                                                  # the footprint's four edge planes serve as the vertical faces
            cc, ss = math.cos(tf["yaw"]), math.sin(tf["yaw"])
            faces = [dict(normal=[sg * cc, sg * ss], offset=sg * (tf["cx"] * cc + tf["cy"] * ss) + 0.5 * tf["sx"]) for sg in (1, -1)] + \
                    [dict(normal=[-sg * ss, sg * cc], offset=sg * (-tf["cx"] * ss + tf["cy"] * cc) + 0.5 * tf["sy"]) for sg in (1, -1)]
        bot = GP.face_bottom_z(clouds, ids[e], faces) if fl["top_z"]["observed"] else None
        if bot is not None:
            put(e, "sz", fl["top_z"]["value"] - bot["value"], f"C7 top_z - p{GP.BOTTOM_PCT:g} z of {bot['n_points']} face points")
            put(e, "cz", 0.5 * (fl["top_z"]["value"] + bot["value"]), "C7")
    if CARRIED in ents:
        sup = der.get(_BSC.START_GEOM, {}).get("top_z")
        rc = GP.measure_box(clouds, ids[CARRIED], support_top_z=None if sup is None else sup["value"], rng=np.random.default_rng(0) if rng is None else rng)
        for f in G.FIELDS:
            if rc["fields"][f]["observed"]:
                put(CARRIED, f, rc["fields"][f]["value"], "own fit: " + "/".join(rc["fields"][f]["faces_used"]) + ("; C8 support_top_z = measured counter top_z" if f in ("cz", "sz") else ""))
    return der, info


def probe_group(target, entities=None):
    """the sim entities one probe on `target` measures together: the crate and the counter it stands on (C8); every other target -> itself.
    entities = a scene's entity list (default None = no filter): the group is restricted to the members that are in it."""
    if target in (CARRIED, _BSC.START_GEOM):
        g = (CARRIED, _BSC.START_GEOM)
    else:
        g = (target,)
    return g if entities is None else tuple(e for e in g if e in entities)


def scene_reading(f, value, err, noise_model, n, note):
    """the Reading of one measured field of the scene probe.  A yaw is folded (the error table's yaw entry is a FOLDED error, mod YAW_PERIOD, as runs/geom_noise_study._err): its Reading is read
    modulo the period, so a v +- err that crosses the fold boundary covers the whole period instead of a linear interval that can miss the truth."""
    return G.Reading(probe="measure_scene", value=value, err=float(err), guarantee="sampled", noise_model=noise_model, n=n, source="MEASURED", note=note, fold=G.YAW_PERIOD if f == "yaw" else None)


def run_scene(m, d, world, gs, err_table, noise="clean", rng=None, mapping=None, n_table=None, clouds=None, probe_entity=None, scene_entities=None, task=None, missing=None):
    """fill `gs` from the four room cameras: one Reading per derived field of every entity of `gs` that has a sim target (name or mapping[name]) AND an error-table entry.  Fail closed: no table entry,
    no reading, no field.  -> list of (entity, field, Reading).  Never reads the true box (m / d only render and segment).
    probe_entity (a model entity name, e.g. the entity of a requested probe): restrict the measurement to the assembly of that entity's sim target (probe_group): only the model entities whose
    target is in the group are measured and written; the others get no reading from this probe.  None = every entity of gs (the whole scene).
    task: the task whose scene names the sim entities (GP.entity_names(task)) when scene_entities is not given; neither = every entity (SCENE_ENTITIES).
    missing: a list; a measured field of a set entity (G.FIELDS) whose target has NO error-table entry gets no reading (no half-width is invented) and is appended here as
    dict(entity, field, target, reason="err_table_missing"), so the record and the refusal can name it."""
    from world_model.v2.perception.carry import geom_probe as GP
    if scene_entities is None and task is not None:
        scene_entities = GP.entity_names(task)
    mapping = mapping or {}
    tgt = {e: mapping.get(e, e) for e in gs.entities}
    if probe_entity is not None:
        if probe_entity not in tgt:
            raise ValueError(f"probe entity {probe_entity!r} is not in the geometry set (have {sorted(gs.entities)})")
        grp = {g for e, t in tgt.items() if e == probe_entity or e.startswith(probe_entity + "#") for g in probe_group(t, scene_entities)}      # with the entity's own extra parts (geom_bind.expand_parts)
        tgt = {e: t for e, t in tgt.items() if t in grp}
    inv = {v: k for k, v in tgt.items()}
    if clouds is None:
        clouds = GP.lab_clouds(m, d, world, noise=noise, rng=rng)
    se = SCENE_ENTITIES if scene_entities is None else scene_entities
    der, info = measure_scene(clouds, m, [t for t in tgt.values() if t in se], **({} if scene_entities is None else dict(scene_entities=scene_entities)))
    nm = f"lab_clouds noise={noise if isinstance(noise, str) else 'custom'}; {GP.SEGMENTATION}"
    out = []
    for t, fl in der.items():
        e = inv[t]
        tab, ntab = (err_table or {}).get(t, {}), (n_table or {}).get(t, {})
        for f, rec in fl.items():
            if f not in (*G.FIELDS, G.TOP):
                continue
            if f not in tab:
                if missing is not None and f in G.FIELDS:
                    missing.append(dict(entity=e, field=f, target=t, reason="err_table_missing"))
                continue
            cids = sorted(set(re.findall(r"C\d+", rec["how"])))
            tag = f"MEASURED+MODEL({','.join(cids)})" if cids else "MEASURED"      # D-M4: derived through assumed contacts -> MODEL part named (G.Reading.source stays in its vocabulary)
            r = scene_reading(f, rec["value"], tab[f], nm, ntab.get(f), f"{tag}: {rec['how']} (MODEL rules C7, C8, C11 of adapters/geom_probe_run.py)")
            gs.add_reading(e, f, r)
            out.append((e, f, r))
    return out
