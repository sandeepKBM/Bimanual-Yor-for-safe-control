"""adapters/geom_probe_run.py -- run a geometry probe request against the sim and write the READINGS into a GeometrySet.  SIMULATION ONLY.   (11-19)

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
EXTRA_FIELDS = ("top_z",)          # study-table keys that are not Reading fields (they are not written into a GeometrySet)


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
# M7 (11-20): the SCENE probe -- every entity's seven fields from the four room cameras, for the box_bookcase scene.
#
# Why a per-entity measure_box is not enough (evidence: nero/results/geom_probe_fill_2026-11-20/DIAGNOSIS.md): a bookcase board's back end abuts the back board, its sides abut the side boards and its
# bottom is hidden, so the "both opposite faces seen" rule leaves cx, cy, cz, sx, sz of the boards unobserved.  What the cameras DO see: the front (x+) plane of every board, the outer AND inner
# y planes of the side boards, both x planes of the back board, every board's top, the floor plane.  The missing numbers are derived from those planes plus the contacts below.
#
# MODEL (rigid-assembly contacts of nero/base/scene._add_bookcase; the study worlds satisfy them by construction, so the error table can NOT cover a violation):
#   C1  the bookcase is one rigid yaw psi: the shared yaw = the median of the boards' own measured yaws (circular, mod 90 deg); every board is refitted in that frame (measure_box(yaw=psi)).
#   C2  the back end of every board and side board abuts the FRONT (x+) face of the back board:  u_back_end = u_in(back).  sx = u_front(own x+ plane) - u_in(back), cu = their mean.
#   C3  base / mid / top span the space between the side boards' INNER faces:  v-range = [v_in(right side), v_in(left side)].  The back board spans the side boards' OUTER faces (its own y pair is used when seen).
#   C4  floor / plinth: own y pair (measured); plinth top = floor-board bottom, plinth bottom = base top.
#   C5  all thin boards share one thickness T = the back board's measured x pair (u_in - u_out).  sz = T, cz = top_z - T/2 for floor / base / mid / top.
#   C6  side boards and back board: top flush with the top board's top_z; bottom = the measured floor plane (they stand on the floor).
#   C9  fallback when a board's own front plane is not seen: all boards' front edges are flush (one plane): the plinth's own front plane (a 0.13 m strip), else the front plane of the POOLED points of all the bookcase boards.
#   C10 fallback when a narrow board's own y pair is not seen: floor board and plinth share their y range: the y pair of the pooled points of both.
#   C11 fallback when a slab's own vertical faces are not seen: the footprint = the minimum-area rectangle of the points on its top plane (geom_probe.top_footprint); a partly occluded top gives a smaller rectangle (the table carries it).
#   C7  a free slab (counter, pan_table): bottom edge = the 1st percentile of the z of its points on its best vertical face (geom_probe.face_bottom_z); sz = top_z - bottom.
#   C8  the crate rests on the counter: support_top_z = the counter's MEASURED top_z (not a truth value).
# MEASURED: plane offsets, top_z, yaw, floor z.  Segmentation is the privileged sim one (ASSUMED stand-in).  The error table is MEASURED per (entity, field) over a study run (max over n).
# =================================================================================================================================================================================
BOOK_BACK = "bookcase_back"
BOOK_SIDES = ("bookcase_side_left", "bookcase_side_right")
BOOK_SPAN = ("bookcase_l1_base", "bookcase_mid", "bookcase_top")        # span the full inner width (C3)
BOOK_NARROW = ("bookcase_l1_floor", "bookcase_plinth")                  # own y pair (C4)
BOOK_TOPPED = ("bookcase_l1_floor", "bookcase_l1_base", "bookcase_mid", "bookcase_top")   # boards whose top_z is observed (C5)
BOOK_ALL = (BOOK_BACK,) + BOOK_SIDES + BOOK_SPAN + BOOK_NARROW
from world_model.v2.core.worlds import base_scene as _BSC
from world_model.v2.core import tasks as _TK
CARRIED = _BSC.CARRIED
SLABS = (_BSC.START_GEOM, _BSC.PAN_TABLE)
SCENE_ENTITIES = (CARRIED,) + SLABS + BOOK_ALL            # the default scene of measure_scene / run_scene: the bookcase scene (a task's own: GP.entity_names(task), passed as `task=`)
_EXTRA_SLABS = tuple(n for n in _BSC.all_entity_names() if n not in SCENE_ENTITIES)     # the other free slabs of the task scenes (wall shelf, counter 2 and its table): flat boxes like the counter (C7, C11)
FREE_SLABS = SLABS + _EXTRA_SLABS
SCENE_ENTITIES_ALL = SCENE_ENTITIES + _EXTRA_SLABS         # every sim entity of every task scene
TASK_DATA_PREFIXES = ("cup",)                  # USER 12-06 "Task data, not measured": the mug bodies (cup0, cup1, ...) of the tray scenes are never measured entities; they are known from the task
YAW_MIN_BOARDS = 3          # MODEL (our choice): the shared yaw needs this many boards with an observed own yaw


def _face_u(res, fam, sign):
    """coordinate along +axis (fam 'x'|'y' of the frame) of the kind=='side' face (fam, sign) of a measure_box result; None when not seen."""
    best = None
    for f in res.get("faces", []):
        if f.get("kind") == "side" and f.get("family") == fam:
            n = f["normal"]
            ax = n[0] if fam == "x" else n[1]
            if (ax > 0) == (sign > 0):
                if best is None or f["n_points"] > best["n_points"]:
                    best = f
    if best is None:
        return None
    return float(best["offset"]) * (1.0 if sign > 0 else -1.0)


def _circ_median_90(a):
    """median of angles modulo pi/2 (all within +-pi/4 of the circular mean)."""
    a = np.asarray(a, float)
    mu = np.angle(np.mean(np.exp(4j * a))) / 4
    d = (a - mu + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float((mu + np.median(d) + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def _task_data(e):
    return any(e.startswith(p) for p in TASK_DATA_PREFIXES)


def scene_kind(task):
    """the object kind of a task's scene, the prefix of the error-table keys of the NEW scenes: 'tray' (tray2 / tray4 / tray6 and their _behind forms), 'pot', 'box' (the fixed-base box scene: wall shelf, and
    the table-behind box) = TaskDef.kind; None = the bookcase scenes (a shelf_unit goal support), whose table keys are the plain target names (the 11-19/11-20 tables, unchanged)."""
    td = _TK.task(str(task))
    if _BSC.supports_of_type(_BSC.scene_of(td), "shelf_unit"):
        return None
    return td.kind


def table_key(kind, target):
    """error-table key of `target` in the scene of `kind`: '<kind>:<target>' (kind None -> the plain target name)."""
    return target if kind is None else f"{kind}:{target}"


def scene_tables(errs, ns, kind):
    """(errs, ns) as run_scene reads them for a scene of `kind`: an entry '<kind>:<target>' becomes <target> and overrides a plain <target> entry (the fallback: the plain key); the keys of other kinds are dropped.
    kind None -> the tables unchanged (box_bookcase: byte-identical behaviour)."""
    if kind is None:
        return errs, ns
    out = []
    for tab in (errs, ns):
        o = {k: v for k, v in tab.items() if ":" not in k}
        o.update({k.split(":", 1)[1]: v for k, v in tab.items() if k.startswith(kind + ":")})
        out.append(o)
    return tuple(out)


def measure_scene(clouds, m, entities=SCENE_ENTITIES, rng=None, scene_entities=None):
    """-> (derived, info).  derived = {entity: {field: dict(value, how)}} for the fields of G.FIELDS (+ 'top_z' where the entity's own fit observes it); a field that cannot be built is absent (MISSING).
    info = dict(psi, floor_z, notes) for the report.  No hidden truth is read: `m` is used for the segmentation ids only."""
    from world_model.v2.perception.carry import geom_probe as GP
    scene_entities = SCENE_ENTITIES if scene_entities is None else scene_entities
    ents = [e for e in entities if e in scene_entities and not _task_data(e)]
    ids = {e: GP.entity_geoms(m, e, GP.SCENE_ENTITY_NAMES) for e in ents}
    der = {e: {} for e in ents}
    info = dict(psi=None, floor_z=None, notes=[])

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
    # ---- the bookcase
    bk = [e for e in BOOK_ALL if e in r1]
    if not bk:
        return der, info
    yaws = [r1[e]["fields"]["yaw"]["value"] for e in bk if r1[e]["fields"]["yaw"]["observed"]]
    if len(yaws) < YAW_MIN_BOARDS:
        info["notes"].append(f"shared yaw: {len(yaws)} boards observed < {YAW_MIN_BOARDS}")
        return der, info
    psi = _circ_median_90(yaws)
    info["psi"] = psi
    c, s = math.cos(psi), math.sin(psi)
    r2 = {e: GP.measure_box(clouds, ids[e], rng=np.random.default_rng(0) if rng is None else rng, yaw=psi) for e in bk}
    pooled_ids = sorted(set(g for e in bk for g in ids[e]))
    rp = GP.measure_box(clouds, pooled_ids, rng=np.random.default_rng(0) if rng is None else rng, yaw=psi)
    u_front_pool = _face_u(rp, "x", +1)
    u_pl = _face_u(r2["bookcase_plinth"], "x", +1) if "bookcase_plinth" in r2 else None         # the plinth is 0.13 m tall: its front plane is seen when a 2 cm board's is not (zed2i_lab: pooled front plane is 2.7 cm off, plinth's 1 mm)
    u_front_ref, ref_name = (u_pl, "the plinth") if u_pl is not None else (u_front_pool, "the pooled boards")
    nar = [e for e in BOOK_NARROW if e in bk]
    rn = GP.measure_box(clouds, sorted(set(g for e in nar for g in ids[e])), rng=np.random.default_rng(0) if rng is None else rng, yaw=psi) if len(nar) == 2 else None
    fz = GP.measure_floor_z(clouds, m)
    info["floor_z"] = None if fz is None else fz["value"]
    for e in bk:
        put(e, "yaw", psi, f"C1 median of {len(yaws)} boards' own yaws")
        tz = r2[e]["fields"]["top_z"]
        if tz["observed"]:
            put(e, "top_z", tz["value"], "own top plane")

    def world(cu, cv):
        return cu * c - cv * s, cu * s + cv * c

    u_in = _face_u(r2[BOOK_BACK], "x", +1) if BOOK_BACK in r2 else None
    u_out = _face_u(r2[BOOK_BACK], "x", -1) if BOOK_BACK in r2 else None
    T = None if (u_in is None or u_out is None) else u_in - u_out
    if T is not None:
        put(BOOK_BACK, "sx", T, "own x pair (back x+ and x- planes)")
    pairs = {}
    for e in BOOK_SIDES:
        if e in r2:
            a, b = _face_u(r2[e], "y", +1), _face_u(r2[e], "y", -1)
            if a is not None and b is not None:
                put(e, "sy", a - b, "own y pair (outer and inner planes)")
                pairs[e] = (a, b)
    left = right = None
    if len(pairs) == 2:                                      # the +y side board (larger mean y coordinate): outer = its y+ plane, inner = its y- plane; the -y board the other way round
        left, right = sorted(pairs, key=lambda e: -(pairs[e][0] + pairs[e][1]))
        v_L_out, v_L_in = pairs[left]
        v_R_in, v_R_out = pairs[right]
    # sides: u-range (C2) and v from own pair; z (C6)
    top_board = r2.get("bookcase_top", {}).get("fields", {}).get("top_z", {})
    zt = top_board.get("value") if top_board.get("observed") else None
    zf = info["floor_z"]
    for e in bk:
        uf = _face_u(r2[e], "x", +1)
        how_u = "C2 own x+ plane - back x+ plane"
        if uf is None and u_front_ref is not None:
            uf, how_u = u_front_ref, f"C2+C9 front plane of {ref_name} (flush) - back x+ plane"
        if e != BOOK_BACK and uf is not None and u_in is not None:
            put(e, "sx", uf - u_in, how_u)
            cu = 0.5 * (uf + u_in)
        else:
            cu = None
        cv = sv = None
        if e in BOOK_SIDES and e in pairs:
            a, b = _face_u(r2[e], "y", +1), _face_u(r2[e], "y", -1)
            cv, sv = 0.5 * (a + b), a - b
        elif e in BOOK_SPAN and left is not None:
            cv, sv = 0.5 * (v_L_in + v_R_in), v_L_in - v_R_in
            put(e, "sy", sv, "C3 inner planes of the side boards")
        elif e in BOOK_NARROW:
            a, b = _face_u(r2[e], "y", +1), _face_u(r2[e], "y", -1)
            how_v = "C4 own y pair"
            if (a is None or b is None) and rn is not None:
                a, b, how_v = _face_u(rn, "y", +1), _face_u(rn, "y", -1), "C4+C10 pooled y pair of floor board and plinth"
            if a is not None and b is not None:
                cv, sv = 0.5 * (a + b), a - b
                put(e, "sy", sv, how_v)
        elif e == BOOK_BACK:
            a, b = _face_u(r2[e], "y", +1), _face_u(r2[e], "y", -1)
            if a is not None and b is not None:
                cv, sv = 0.5 * (a + b), a - b
                put(e, "sy", sv, "own y pair")
            elif left is not None:
                cv, sv = 0.5 * (v_L_out + v_R_out), v_L_out - v_R_out
                put(e, "sy", sv, "C3 outer planes of the side boards")
            cu = None if (u_in is None or u_out is None) else 0.5 * (u_in + u_out)
        if cu is not None and cv is not None:
            wx, wy = world(cu, cv)
            put(e, "cx", wx, "C1/C2/C3 u,v -> world")
            put(e, "cy", wy, "C1/C2/C3 u,v -> world")
        # z
        if e in BOOK_TOPPED and T is not None and e in der and "top_z" in der[e]:
            put(e, "sz", T, "C5 thickness of the back board")
            put(e, "cz", der[e]["top_z"]["value"] - 0.5 * T, "C5 top_z - T/2")
        elif e in (BOOK_SIDES + (BOOK_BACK,)) and zt is not None and zf is not None:
            put(e, "sz", zt - zf, "C6 top board top_z - floor plane z")
            put(e, "cz", 0.5 * (zt + zf), "C6")
    if "bookcase_plinth" in bk and T is not None and "bookcase_l1_floor" in der and "bookcase_l1_base" in der and "top_z" in der["bookcase_l1_floor"] and "top_z" in der["bookcase_l1_base"]:
        top = der["bookcase_l1_floor"]["top_z"]["value"] - T
        bot = der["bookcase_l1_base"]["top_z"]["value"]
        put("bookcase_plinth", "sz", top - bot, "C4 floor-board bottom - base top_z")
        put("bookcase_plinth", "cz", 0.5 * (top + bot), "C4")
    return der, info


def probe_group(target, entities=None):
    """the sim entities one probe on `target` measures together: the scene probe derives numbers from contacts INSIDE an assembly (C1-C6, C9-C11: the bookcase boards; C8: the crate on the
    counter), never across assemblies.  bookcase board -> all boards; crate / counter -> both; pan_table -> itself.  Unknown target -> itself.
    entities = a scene's entity list (default None = no filter): the group is restricted to the members that are in it."""
    if target in BOOK_ALL:
        g = BOOK_ALL
    elif target in (CARRIED, _BSC.START_GEOM):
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
    task: the task whose scene names the sim entities (GP.entity_names(task)) when scene_entities is not given; neither = the bookcase scene (SCENE_ENTITIES).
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
        grp = probe_group(tgt[probe_entity], scene_entities)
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
            if f not in G.FIELDS:
                continue
            if f not in tab:
                if missing is not None:
                    missing.append(dict(entity=e, field=f, target=t, reason="err_table_missing"))
                continue
            cids = sorted(set(re.findall(r"C\d+", rec["how"])))
            tag = f"MEASURED+MODEL({','.join(cids)})" if cids else "MEASURED"      # D-M4: derived through assumed contacts -> MODEL part named (G.Reading.source stays in its vocabulary)
            r = scene_reading(f, rec["value"], tab[f], nm, ntab.get(f), f"{tag}: {rec['how']} (MODEL contacts C1-C11 of adapters/geom_probe_run.py)")
            gs.add_reading(e, f, r)
            out.append((e, f, r))
    return out
