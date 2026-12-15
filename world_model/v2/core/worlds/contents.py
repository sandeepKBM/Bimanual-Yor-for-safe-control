"""core/worlds/contents.py -- physics-free spec of the hidden-contents scenes: a tray with mugs, a closed box with a hidden block, and the covered
pot.  Worlds are dataclasses (Common, TrayWorld, BoxWorld, PotWorld); geometry helpers and constants are pure numpy.  The MuJoCo builder is
backends/scenes/contents.py (build_spec, compose, settle, object_truth).
SIMULATION ONLY.

Robot, floor and table are those of the pan scene (core/worlds/pan.py PanParams, same table pose).  A fixed "counter" block (top z = 0.82, same
height as the pan scene's stove pad) supports the carried object `obj` at (0.38, -0.30).  The claws grasp tabs at y = -0.30 +/- 0.186, outside the
counter's y half-width, so the lower finger passes beside it.

Frames: the `obj` body frame has its origin at `obj_ref` = centre of the base's bottom face, axes = world axes at the start.

Hidden contents:
  * tray: mug `cup{i}` (free body, collision cylinder `cup{i}_col`) + hidden fill geom `cup{i}_fill` (contype=conaffinity=0, mass only).
    The fill is a solid cylinder resting on the mug's inner bottom: right total mass and COM.  LIQUID SLOSH IS NOT MODELLED
    (the fill is rigid and rides with the mug); a mug is a solid cylinder (its COM sits at H/2, no hollow).
  * box: free body `contents` (box of half size contents_half) on the box floor.
  * pot: the covered pot (PLA pot body `obj` with two side handles, handle_len 0.11 m ASSUMED, as the `obj` body so the tab grasp points / hold pose
    are reused), a LOOSE LID (free body `lid`, friction x lid_mu_scale) and ONE hidden puck (free body `contents`).  Solid contents: no spill row.
object_truth() convention: "empty object" = tray alone / box shell / pot + lid; "contents" = mugs (incl. their fills) / the block / the puck.
Labels per AGENTS.md: MEASURED (source), MODEL (derived), ASSUMED (a number we chose).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from world_model.v2.core.worlds import pan as PS
from world_model.v2.core.worlds.pan import ASSUMED_COVERED
from world_model.v2.core.worlds.objects import TRAY, CUP

G = 9.81
_P = PS.PanParams()                                    # table pose / height defaults of the pan scene (MODEL: same table)
FRIC = 0.005, 0.0001                                   # torsional, rolling (ASSUMED, as in pan/scene)

GRASP_Y = 0.186        # MODEL: |y| of the grasp sites in the obj frame (matches the pot grasp points the arms reach)
# (11-03 nyu: tried 0.220 so the closed jaw tips (66 mm past the TCP) stop at the tray base edge: the right arm cannot reach it, 0 of 4 IK solutions clear; kept 0.186)
# 11-03 nyu jaw/body fix: the ee_grasp site sits nyu_hold.SHIFT_M (0.055 ASSUMED) outside the tab so the closed jaw tips stop short of the body.  The right arm
# (far tab) cannot reach |y| = 0.186 + 0.055 at the old position; the whole contents scene (object, counter, shelf) moves +y by this (ASSUMED).  Scan 11-03: 0.06 -> 3/3 IK solutions, joint margin 0.04; 0.08 -> 5/5, 0.088.
SCENE_DY = 0.08
GRASP_Z = 0.0355       # MODEL: tab centre height above the support top (pot handle centre height)
TAB_X, TAB_Z = 0.024, PS.HANDLE_T  # MODEL: tab cross-section (x, z) = pot handle section (20 mm ASSUMED, config.HANDLE_T)
WATER = 1000.0         # kg/m^3, MODEL
CUP_RIN = 0.035        # ASSUMED: mug inner radius (wall 5 mm)
CUP_BOT = 0.006        # ASSUMED: mug inner bottom 6 mm above the base


@dataclass
class Common:
    obj_xy: tuple = (0.38, -0.30 + SCENE_DY)                      # MODEL: pot start centre (pan_centre_xy)
    counter_half: tuple = (0.20, 0.15, 0.03)           # ASSUMED (11-02: y half 0.12 -> 0.15 so the tray COM set fits; claws at 0.186 still clear)
    counter_centre: tuple = (0.33, -0.30 + SCENE_DY, 0.79)        # ASSUMED; top z = 0.82
    counter_mu: float = 0.8                            # ASSUMED (= table_mu of pan scene)
    table_top_z: float = _P.table_top_z                # MODEL pan scene
    table_half: tuple = _P.table_half                  # MODEL pan scene
    table_centre_xy: tuple = _P.table_centre_xy        # MODEL pan scene
    table_mu: float = _P.table_mu
    gravcomp: bool = False                             # never gravity-compensate the held object
    tau_preset: str | None = None
    drop_eps: float = 1e-4                             # initial gap above support [m]
    obj_yaw: float = 0.0                               # object yaw about z at its start [rad] (base/geom_prior draws it; 0 = nominal)
    grasp_z: float = GRASP_Z                           # tab centre height above the object's base [m]: the height of the two grasp points (GRASP_Z = the low tabs of the tray / crate scenes)
    support_asset: str = ""                            # "" = the counter on the pan table; else the MolmoSpaces furniture model (backends/scenes/molmo_asset.py) that IS the counter (and counter 2):
                                                       # counter_centre / counter_half are then its top box, its other parts are added by the scene builder, and there is no pan table
    support_block: bool = False                        # True = the furniture stand as ONE solid box (counter_centre / counter_half = the whole block), as the measured-set scenes model it
    c2_yaw: float = 0.0                                # yaw [rad] of counter 2 about its centre, on top of the 180-deg mirror (base/geom_prior; 0 = nominal)
    c2_dxy: tuple = (0.0, 0.0)                         # counter2 offset [m] from the point mirror of the counter (table-behind tasks; base/geom_prior; 0 = nominal)
    base_dpose: tuple = (0.0, 0.0, 0.0)                # robot base offset from its nominal pose (dx m, dy m, dyaw deg about the base geometry centre), world frame: the planning world after a pre-grasp
                                                       # base_move (planners/waypoint_plan.planning_world); (0, 0, 0) = nominal.  Applied by build_spec (apply_base_pose).

    @property
    def grasp_y(self):
        """|y| of the grasp sites in the obj frame (tray / pot: the fixed GRASP_Y; BoxWorld follows its end wall)."""
        return GRASP_Y

    @property
    def counter_top(self):
        return self.counter_centre[2] + self.counter_half[2]

    @property
    def counter2_top(self):
        """table-behind scene (backends/scenes/base_scene.build_spec): counter2 = the point mirror of the counter, same height. MODEL."""
        return self.counter_top


@dataclass
class TrayWorld(Common):
    n_cups: int = 2
    cup_xy: list | None = None        # cup centres (x, y) in the tray frame (origin = obj_ref xy); None = centred default layout
    fills_kg: list | None = None      # per-cup fill [kg] in 0..0.25; None = empty
    cup_mu: float = 0.5               # ASSUMED ceramic on ceramic glaze
    tray_mu: float = 0.6              # ASSUMED
    tray_lx: float = TRAY["lx"]       # MODEL objects.TRAY
    tray_ly: float = TRAY["ly"]
    tray_mass: float = TRAY["mass"]
    base_t: float = 0.008             # MODEL build.py
    rim_t: float = 0.008              # MODEL build.py
    rim_h: float = TRAY["rim_h"]      # MODEL: rim height above the base top
    tab_inner_y: float = TRAY["ly"] / 2   # tab runs from the end wall out to |y| = 0.21 (11-02: follows the base edge)
    tab_outer_y: float = 0.21
    cup_D: float = CUP["D"]           # ASSUMED mug
    cup_H: float = CUP["H"]
    cup_mass: float = CUP["empty"]    # ASSUMED ceramic mug 0.30 kg

    def layout(self):
        n = self.n_cups
        if self.cup_xy is not None:
            xy = [tuple(map(float, q)) for q in self.cup_xy]
        else:   # default: cups in a row along y, equally spaced
            ys = (np.arange(n) - (n - 1) / 2) * (self.tray_ly - 0.02) / max(n, 1) if n > 1 else [0.0]
            xy = [(0.0, float(y)) for y in ys]
        fills = [0.0] * n if self.fills_kg is None else [float(f) for f in self.fills_kg]
        assert len(xy) == n and len(fills) == n
        return xy, fills


@dataclass
class BoxWorld(Common):
    contents_kg: float = 1.0
    contents_xy: tuple = (0.0, 0.0)   # contents centre xy in the box frame
    contents_half: tuple = (0.04, 0.06, 0.05)
    contents_mu: float = 0.4          # ASSUMED
    box_mu: float = 0.5               # ASSUMED cardboard
    box_outer: tuple = (0.20, 0.30, 0.15)   # ASSUMED crate (x, y, z)
    wall_t: float = 0.005             # ASSUMED
    box_mass: float = 0.25            # ASSUMED cardboard crate
    shelf: bool = True
    shelf_x: tuple = (0.06, 0.27)     # ASSUMED, wall-mounted (no post modelled)
    shelf_yc: float = -0.30 + SCENE_DY   # ASSUMED
    shelf_yhalf: float = 0.14         # ASSUMED (11-02: 0.09 -> 0.14; < box y half 0.15, claws at |dy| = 0.186 clear it)
    shelf_top: float = 0.97           # ASSUMED (11-02: counter top + 0.15; a 20 cm lift misses the right arm by 18 mm, 18 cm reaches)
    shelf_t: float = 0.02             # ASSUMED
    shelf_mu: float = 0.6             # ASSUMED

    # tabs follow the crate end wall (USER 11-19; MODEL, the nominal offsets kept: box_y 0.30 -> 0.15 / 0.21 / 0.186 bit for bit)
    @property
    def tab_inner_y(self):
        return self.box_outer[1] / 2

    @property
    def tab_outer_y(self):
        return self.box_outer[1] / 2 + 0.06

    @property
    def grasp_y(self):
        return self.box_outer[1] / 2 + 0.036


POT_HANDLE_LEN = 0.11   # ASSUMED m: envs/universes/pot.py NOMINAL (the THETA box has 0.09..0.13; 0.12-0.13 has no passing right pre-grasp with the NYU gripper, 11-04)


@dataclass
class PotWorld(Common):
    """covered pot (pan/covered.py geometry) with two side handles, a loose lid and one hidden puck.  Frames: obj frame = pan body frame (origin = centre
    of the underside, axes = world axes at the start, handle 1 along +y = left arm)."""
    handle_len: float = POT_HANDLE_LEN        # ASSUMED (see POT_HANDLE_LEN); fixed, not sampled
    puck_kg: float = ASSUMED_COVERED["hidden_mass"]   # ASSUMED (covered.py default 0.20 kg); the cert samples THETA "mass" 0.02..1.5 (ASSUMED)
    puck_uw: tuple = (0.0, 0.0)               # puck centre (u, w) in the PAN frame [m] (u along handle 1 = +y, w = z x u = -x); MODEL box: C_R = 0.06 disc
    lid: bool = True
    lid_mu_scale: float = 1.0                 # THETA "lid_mu_scale" 0.5..1.0 (ASSUMED, wet lid) x the pot friction (pan_mu 0.6, ASSUMED)
    mu_scale: float = 1.0                     # THETA "mu_scale" 0.4..1.2 (ASSUMED): scales the friction of pot, lid, puck and counter

    @property
    def contents_xy(self):
        u, w = self.puck_uw
        return (-float(w), float(u))          # obj frame (x, y): u -> +y, w -> -x

    def pan_params(self):
        return PS.PanParams(handle_len=self.handle_len, handle2_len=self.handle_len, food_n=0, with_spatula=False, with_plate=False)



def _vol(g_type, size):
    if g_type == "box":
        return 8.0 * float(np.prod(size[:3]))
    return float(np.pi * size[0] ** 2 * 2.0 * size[1])      # cylinder: size = [r, half height, 0]


def pot_parts(world):
    """(pot geoms, lid geoms): lists of dict(name, type, size, pos [obj frame], quat, density).  The lid origin sits on the rim (z_lid)."""
    p = world.pan_params()
    a = ASSUMED_COVERED
    geoms, _ = PS._pan_local(p)
    pot = [dict(g, density=p.pla_density) for g in geoms]
    lid = []
    if world.lid:
        R, t = p.pan_radius, p.pan_wall_t
        z_lid = p.pan_bottom_t + p.pan_wall_h + a["lid_t"] / 2 + 1e-4
        lid.append(dict(name="lid_disk", type="cylinder", size=[R + t, a["lid_t"] / 2, 0], pos=[0, 0, 0], quat=[1, 0, 0, 0],
                        density=p.pla_density))
        tx, ty, th = a["lid_tab"]
        for i in range(4):
            ang = np.pi / 4 + i * np.pi / 2
            c = np.array([np.cos(ang), np.sin(ang)]) * (R - tx - 0.001)
            q = PS._axis_angle_z(ang)
            lid.append(dict(name=f"lid_tab{i}", type="box", size=[tx, ty, th / 2], pos=[c[0], c[1], -a["lid_t"] / 2 - th / 2], quat=q,
                            density=p.pla_density))
        kr, kh = a["lid_knob"]
        lid.append(dict(name="lid_knob", type="cylinder", size=[kr, kh / 2, 0], pos=[0, 0, a["lid_t"] / 2 + kh / 2], quat=[1, 0, 0, 0],
                        density=p.pla_density))
        for g in lid:
            g["z_lid"] = z_lid
    return pot, lid


def pot_empty_props(world=None):
    """MODEL: mass [kg] and COM (obj frame [m]) of pot + lid without the puck, from geom volume x density (the same geoms the scene is built from)."""
    world = world or PotWorld()
    pot, lid = pot_parts(world)
    ms, cs = [], []
    for g in pot:
        ms.append(g["density"] * _vol(g["type"], g["size"])); cs.append(np.asarray(g["pos"], float))
    for g in lid:
        ms.append(g["density"] * _vol(g["type"], g["size"])); cs.append(np.asarray(g["pos"], float) + np.array([0, 0, g["z_lid"]]))
    ms = np.array(ms)
    return float(ms.sum()), (ms[:, None] * np.array(cs)).sum(0) / ms.sum()


POT_CONTENTS_KG = (0.02, 1.5)   # ASSUMED: pan/theta.py THETA "mass" (0.02 = an almost empty pot)


def pot_spec(c_lo=POT_CONTENTS_KG[0], c_hi=POT_CONTENTS_KG[1], world=None):
    """ObjectSpec of the covered pot: empty = pot + lid (MODEL, pot_empty_props), contents mass in [c_lo, c_hi] with the COM anywhere in the inner volume
    (circumscribed 16-gon of the inner radius: a SUPERSET of the THETA c_r disc C_R = 0.06 m), loose-lid slide limit a_max = mu_lid_min g (objects.pan_like)."""
    from world_model.v2.core.worlds.objects import pan_like
    m_e, c_e = pot_empty_props(world)
    sp = pan_like("pot", m_e, c_e, m_hi_sim=float(c_hi), m_lo_sim=float(c_lo))
    sp.sim_box = dict(m=(POT_CONTENTS_KG[0], POT_CONTENTS_KG[1]), r_com=0.06, note="pan/theta.py THETA (ASSUMED); c_r disc C_R = 0.06 m (MODEL puck)")
    return sp


def sample_tray_world(n, rng, fill_max=0.25, **kw):
    """n mugs, random non-overlapping centres (edge >= 2 mm from the inner rim, centres >= D + 2 mm apart), random fills in [0, fill_max]."""
    w0 = TrayWorld(n_cups=n, **kw)
    D = w0.cup_D
    hx = w0.tray_lx / 2 - w0.rim_t - D / 2 - 0.002
    hy = w0.tray_ly / 2 - w0.rim_t - D / 2 - 0.002
    for _ in range(2000):
        pts = []
        for _ in range(n):
            for _ in range(500):
                q = np.array([rng.uniform(-hx, hx), rng.uniform(-hy, hy)])
                if all(np.linalg.norm(q - p) >= D + 0.002 for p in pts):
                    pts.append(q); break
            else:
                break
        if len(pts) == n:
            fills = rng.uniform(0.0, fill_max, n)
            return TrayWorld(n_cups=n, cup_xy=[tuple(p) for p in pts], fills_kg=[float(f) for f in fills], **kw)
    raise RuntimeError("could not place %d cups" % n)


def _distribute(parts, total):
    """parts: list of (name, half, pos). Explicit masses proportional to volume, summing to total."""
    vol = np.array([8 * np.prod(h) for _, h, _ in parts])
    return total * vol / vol.sum()



def _tabs(w):
    yc, yh = (w.tab_inner_y + w.tab_outer_y) / 2, (w.tab_outer_y - w.tab_inner_y) / 2
    return [("tab_left", [TAB_X / 2, yh, TAB_Z / 2], [0, yc, w.grasp_z]),
            ("tab_right", [TAB_X / 2, yh, TAB_Z / 2], [0, -yc, w.grasp_z])]



def _qz(deg):
    a = np.deg2rad(deg) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])



def support_tops(world=None):
    """support top heights and xy extents: {'counter': dict(top, x, y), 'shelf': ...} (shelf only for a BoxWorld with shelf)."""
    c = world or Common()
    cx, cy, _ = c.counter_centre; hx, hy, _ = c.counter_half
    out = {"counter": dict(top=c.counter_top, x=(cx - hx, cx + hx), y=(cy - hy, cy + hy))}
    if isinstance(c, BoxWorld) and c.shelf:
        out["shelf"] = dict(top=c.shelf_top, x=tuple(c.shelf_x), y=(c.shelf_yc - c.shelf_yhalf, c.shelf_yc + c.shelf_yhalf))
    return out
