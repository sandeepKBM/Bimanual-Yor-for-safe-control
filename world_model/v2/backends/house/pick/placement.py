"""pick/placement.py -- resolve the pick-prop placement table (core/worlds/pick_placement.py) against the loaded scene MJCF.  SIMULATION ONLY.

`resolve(scene)` loads the static scene (house val_5, or the office), reads every furniture surface of the table and returns a `Resolved`:
  surfaces  name -> SurfaceInfo   top z (MODEL: mode of the downward-ray hits on the body, 1 mm bins), flat-top mask (1 cm cells), AABB, near-edge geometry
  standoffs name -> Standoff      base pose (x, y, yaw) in front of the surface + lift [m]
  props     name -> (x, y, z, yaw) world pose of the prop CENTRE standing on its surface (bottom SETTLE_GAP above the top)
  tray      (x, y, yaw, z)        the stowed tray (+ cup) pose, z = tray body height (plate bottom on the surface)
`check_footprint` is the one test used by the placement table's tests and by the layout search: the footprint lies on the flat top (rays at 1 cm samples hit
the surface body within 1.5 mm of its top) and clear of every other static collision geom that stands above the surface (house cups, bowls, walls, a monitor).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np
import mujoco

from world_model.v2.core.worlds import pick_placement as PD

RAY_MASK = np.array([0, 0, 0, 1, 1, 0], np.uint8)         # geom groups 3, 4 = the collision geoms (as house/nav.build_occupancy)
FLAT_TOL = 0.0015                                          # [m] a ray hit within this of the top counts as flat top
CELL = 0.01                                                # [m] resolution of the flat-top mask
CLUTTER_H = 0.35                                           # [m] static geoms reaching into [top, top + CLUTTER_H] are obstacles for a prop standing on the top
SENSOR_Z = 2.8                                             # [m] rays start here (above every furniture, below the ceiling of the house)


def _load_model(scene: str):
    if scene == "office":
        from world_model.v2.backends.house.office import scene as OS
        spec = OS.load_office_spec()
    elif scene == "h5":
        from world_model.v2.backends.house import build as B
        spec = B.load_house_spec(5, True)
    else:
        raise KeyError(scene)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


@functools.lru_cache(maxsize=4)
def static_model(scene: str):
    """(m, d) of the static scene (furniture only; no robot, no props).  Cached per process; treat as read-only."""
    return _load_model(scene)


def ray_down(m, d, x, y, z0=SENSOR_Z):
    """-> (z of the first collision-geom hit below z0, geom id) or (None, -1)."""
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([x, y, z0]), np.array([0.0, 0.0, -1.0]), RAY_MASK, 1, -1, gid)
    if dist < 0:
        return None, -1
    return z0 - dist, int(gid[0])


def geom_aabb_world(m, d, g):
    R = d.geom_xmat[g].reshape(3, 3)
    c = d.geom_xpos[g] + R @ m.geom_aabb[g, :3]
    h = np.abs(R) @ m.geom_aabb[g, 3:]
    return c - h, c + h


@dataclass
class SurfaceInfo:
    name: str
    body: str
    body_id: int
    top: float
    x0: float                      # lower-left corner of the flat-top mask [m]
    y0: float
    flat: np.ndarray               # [ny, nx] bool, CELL resolution: the cell centre is on the flat top of the body
    aabb: tuple                    # (xmin, xmax, ymin, ymax) of the flat cells
    clutter: list = field(default_factory=list)       # [(xmin, xmax, ymin, ymax, name)] other static geoms reaching above the top, AABB in world xy

    def on_flat(self, x, y):
        ix = np.floor((np.asarray(x) - self.x0) / CELL).astype(int)
        iy = np.floor((np.asarray(y) - self.y0) / CELL).astype(int)
        ny, nx = self.flat.shape
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        out = np.zeros(np.shape(ix), bool)
        out[ok] = self.flat[iy[ok], ix[ok]]
        return out


def read_surface(m, d, name: str, body: str) -> SurfaceInfo:
    """Read one furniture top from the MJCF.  MODEL: top = mode of the downward-ray hits on the body (1 mm bins); flat mask = hits within FLAT_TOL of it."""
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    if bid < 0:
        raise KeyError(f"body {body!r} is not in the scene")
    gs = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid and (m.geom_contype[g] or m.geom_conaffinity[g])]
    if not gs:
        raise KeyError(f"body {body!r} has no collision geom")
    lo = np.min([geom_aabb_world(m, d, g)[0] for g in gs], axis=0)
    hi = np.max([geom_aabb_world(m, d, g)[1] for g in gs], axis=0)
    x0, y0 = math.floor(lo[0] / CELL) * CELL, math.floor(lo[1] / CELL) * CELL
    nx, ny = int(math.ceil((hi[0] - x0) / CELL)) + 1, int(math.ceil((hi[1] - y0) / CELL)) + 1
    z = np.full((ny, nx), np.nan)
    for iy in range(ny):
        y = y0 + (iy + 0.5) * CELL
        for ix in range(nx):
            x = x0 + (ix + 0.5) * CELL
            zz, g = ray_down(m, d, x, y)
            if g >= 0 and int(m.geom_bodyid[g]) == bid:
                z[iy, ix] = zz
    zs = z[~np.isnan(z)]
    if zs.size == 0:
        raise ValueError(f"no ray hit body {body!r}")
    bins = np.round(zs * 1000).astype(int)
    vals, cnt = np.unique(bins, return_counts=True)
    top = float(vals[np.argmax(cnt)]) / 1000.0                          # mode, 1 mm bin
    flat = np.abs(np.nan_to_num(z, nan=-9.0) - top) <= FLAT_TOL
    iy_, ix_ = np.nonzero(flat)
    ext = (x0 + ix_.min() * CELL, x0 + (ix_.max() + 1) * CELL, y0 + iy_.min() * CELL, y0 + (iy_.max() + 1) * CELL)
    clutter = []
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == bid or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        a, b = geom_aabb_world(m, d, g)
        if b[2] > top + 0.002 and a[2] < top + CLUTTER_H and b[0] > ext[0] - 0.5 and a[0] < ext[1] + 0.5 and b[1] > ext[2] - 0.5 and a[1] < ext[3] + 0.5:
            clutter.append((float(a[0]), float(b[0]), float(a[1]), float(b[1]), m.body(m.geom_bodyid[g]).name or ""))
    return SurfaceInfo(name, body, bid, top, x0, y0, flat, ext, clutter)


def footprint_points(cx, cy, yaw, half_fwd, half_lat, step=CELL * 2):
    """world xy samples of a rectangle centred (cx, cy), rotated by yaw; half extents along the object's forward / left axes."""
    f = np.arange(-half_fwd, half_fwd + 1e-9, step)
    l = np.arange(-half_lat, half_lat + 1e-9, step)
    if f[-1] < half_fwd - 1e-9:
        f = np.append(f, half_fwd)
    if l[-1] < half_lat - 1e-9:
        l = np.append(l, half_lat)
    F, L = np.meshgrid(f, l)
    c, s = math.cos(yaw), math.sin(yaw)
    return cx + c * F.ravel() - s * L.ravel(), cy + s * F.ravel() + c * L.ravel()


def check_footprint(info: SurfaceInfo, cx, cy, yaw, half_fwd, half_lat, margin=0.02):
    """-> (ok, why).  ok: every footprint sample is on the flat top AND no static clutter geom (AABB inflated by `margin`) overlaps the footprint."""
    px, py = footprint_points(cx, cy, yaw, half_fwd, half_lat)
    if not bool(info.on_flat(px, py).all()):
        return False, "off the flat top"
    for (x0, x1, y0, y1, nm) in info.clutter:
        if np.any((px > x0 - margin) & (px < x1 + margin) & (py > y0 - margin) & (py < y1 + margin)):
            return False, f"clutter {nm[:30]}"
    return True, ""


@dataclass
class Standoff:
    name: str
    surface: str
    x: float
    y: float
    yaw: float
    lift: float

    @property
    def pose(self):
        return (self.x, self.y, self.yaw)


def standoff_of(info: SurfaceInfo, surf: PD.Surface, clear=PD.STANDOFF_CLEAR) -> Standoff:
    """Base pose in front of `info`: `u` along the edge, the chassis front `clear` m from the nearest flat-top cell over the chassis width."""
    yaw, f, l = PD.facing(surf.side)
    ch = PD.CHASSIS
    along = abs(f[1]) > 0.5                                    # facing +-y: the edge runs along x
    # across-coordinate of the nearest flat cell within the chassis lateral span at this u (distance measured along f)
    lat_lo, lat_hi = ch["y"]
    ys, xs = np.nonzero(info.flat)
    cx, cy = info.x0 + (xs + 0.5) * CELL, info.y0 + (ys + 0.5) * CELL
    u = surf.u
    if along:      # S / N: u = base x; lateral axis = world x; chassis lateral span in world x = u - lat*left_x ...
        wl = -l[0]                                              # world x of +lat is l[0]
        lo, hi = sorted((u + l[0] * lat_lo, u + l[0] * lat_hi))
        sel = (cx >= lo) & (cx <= hi)
        across = cy[sel]
        s_f = f[1]
    else:
        lo, hi = sorted((u + l[1] * lat_lo, u + l[1] * lat_hi))
        sel = (cy >= lo) & (cy <= hi)
        across = cx[sel]
        s_f = f[0]
    if across.size == 0:
        raise ValueError(f"surface {surf.name}: no flat top within the chassis width at u={u}")
    near = float(across.min() if s_f > 0 else across.max()) - 0.5 * CELL * s_f          # outer face of the nearest cell
    base_across = near - s_f * (PD.CHASSIS_FRONT + clear)
    x, y = (u, base_across) if along else (base_across, u)
    lift = float(min(max(info.top - PD.REF_TABLE_TOP, 0.0), PD.LIFT_RULE_MAX))
    return Standoff(surf.name, surf.name, x, y, yaw, lift)


def chassis_conflicts(m, d, so: Standoff, margin=0.02, z_lo=0.02, z_hi=0.60):
    """static collision geoms (AABB, world xy) that the YOR chassis box standing at the stand-off pose (inflated by `margin`) overlaps between z_lo and z_hi.
    Walls and furniture count; the floor plane does not.  -> [body names]"""
    ch = PD.CHASSIS
    c, s_ = math.cos(so.yaw), math.sin(so.yaw)
    cs = np.array([[ch["x"][i], ch["y"][j]] for i in (0, 1) for j in (0, 1)])
    w = np.stack([so.x + c * cs[:, 0] - s_ * cs[:, 1], so.y + s_ * cs[:, 0] + c * cs[:, 1]], axis=1)
    lo, hi = w.min(0) - margin, w.max(0) + margin           # exact for yaw a multiple of 90 deg (every stand-off), a bound otherwise
    out = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        a, b = geom_aabb_world(m, d, g)
        if b[2] > z_lo and a[2] < z_hi and b[0] > lo[0] and a[0] < hi[0] and b[1] > lo[1] and a[1] < hi[1]:
            out.append(m.body(m.geom_bodyid[g]).name or f"geom{g}")
    return sorted(set(out))


def _rects_overlap(a, b, margin):
    """oriented rectangles (cx, cy, yaw, half_fwd, half_lat): True when their footprints, grown by `margin`, overlap (separating-axis test)."""
    def corners(r):
        cx, cy, yw, hf, hl = r
        c, s = math.cos(yw), math.sin(yw)
        return np.array([[cx + c * f - s * l, cy + s * f + c * l] for f in (-hf, hf) for l in (-hl, hl)])
    ca, cb = corners(a), corners(b)
    for yw in (a[2], b[2]):
        for ang in (yw, yw + math.pi / 2):
            ax = np.array([math.cos(ang), math.sin(ang)])
            pa, pb = ca @ ax, cb @ ax
            if pa.max() + margin < pb.min() or pb.max() + margin < pa.min():
                return False
    return True


@dataclass
class Resolved:
    scene: str
    surfaces: dict
    standoffs: dict
    props: dict            # name -> (x, y, z_centre, yaw)
    tray: tuple            # (x, y, yaw_tray, z_body)
    problems: list = field(default_factory=list)     # footprints that fail check_footprint


def prop_half_extents(name):
    from world_model.v2.backends.house.pick import props as PP
    sx, sy, sz = PP.PROPS[name]["size"]
    return sx / 2, sy / 2, sz


@functools.lru_cache(maxsize=4)
def resolve(scene: str) -> Resolved:
    m, d = static_model(scene)
    table = PD.PLACEMENT[scene]
    infos = {s.name: read_surface(m, d, s.name, s.body) for s in table["surfaces"]}
    sf = PD.surfaces_of(scene)
    stands = {n: standoff_of(infos[n], sf[n]) for n in infos}
    props, problems = {}, []
    for name, slot in table["props"].items():
        so = stands[slot.surface]
        x, y = PD.slot_world((so.x, so.y), so.yaw, slot)
        hx, hy, hz = prop_half_extents(name)
        ok, why = check_footprint(infos[slot.surface], x, y, so.yaw, hx, hy)
        if not ok:
            problems.append((name, why))
        props[name] = (x, y, infos[slot.surface].top + hz / 2 + PD.SETTLE_GAP, so.yaw)
    tr = table["tray"]
    so = stands[tr.surface]
    x, y = PD.slot_world((so.x, so.y), so.yaw, tr)
    ok, why = check_footprint(infos[tr.surface], x, y, so.yaw, PD.TRAY_FOOTPRINT[0] / 2, PD.TRAY_FOOTPRINT[1] / 2)
    if not ok:
        problems.append(("tray", why))
    tray = (x, y, so.yaw + math.pi / 2, infos[tr.surface].top + 0.006)
    rects = {n: (props[n][0], props[n][1], props[n][3], *prop_half_extents(n)[:2]) for n in props}
    rects["tray"] = (tray[0], tray[1], so.yaw, PD.TRAY_FOOTPRINT[0] / 2, PD.TRAY_FOOTPRINT[1] / 2)
    sets = {tuple(sorted(a)) for a in ((n for n in props if n != "pp_basket" and n != "pp_crate"), (n for n in props if n != "pp_basket"), (n for n in props if n != "pp_crate"))}
    for names in sets:                                     # prop sets that can coexist (crate and basket never do): no two footprints overlap (3 cm margin)
        ks = list(names) + ["tray"]
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                if _rects_overlap(rects[ks[i]], rects[ks[j]], 0.03):
                    problems.append((f"{ks[i]}+{ks[j]}", "footprints overlap"))
    for n, so in stands.items():
        hit = chassis_conflicts(m, d, so)
        if hit:
            problems.append((f"standoff:{n}", "chassis overlaps " + ",".join(h[:24] for h in hit)))
    return Resolved(scene, infos, stands, props, tray, problems)
