"""
Immortal Blades Tournament - procedural 3D prop library for the stage builders (stage_kit.py).

Every `p_*` builder returns a list of render tuples (verts, uvs, tris, material, vcol, ao) modelled in a *local*
frame (origin = centre of the base, +y up, +x or +z facing - see each docstring).  `place()` puts a prop in the scene.
All geometry is generated from primitives: ellipsoids, lathes, lofted tubes, extruded arches, noise-deformed rock.
"""
import math

import numpy as np

from stage_common import (box, cyl, ellipsoid, grid, lathe, mk, pagoda_roof, petal, rock, spike, tube, catenary)
from stage_common import e3d


def place(ms, x=0.0, y=0.0, z=0.0, s=1.0, ry=0.0, flip=False):
    c, sn = math.cos(ry), math.sin(ry)
    out = []
    for (v, u, t, m, vc, a) in ms:
        v2 = np.asarray(v, np.float32).copy()
        if flip:
            v2[:, 0] *= -1.0
        if ry:
            xx = v2[:, 0] * c + v2[:, 2] * sn
            zz = -v2[:, 0] * sn + v2[:, 2] * c
            v2[:, 0], v2[:, 2] = xx, zz
        v2 *= s
        v2 += np.array([x, y, z], np.float32)
        out.append((v2, u, (t[:, ::-1] if flip else t).copy(), m, vc, a))
    return out


def scatter_rng(seed):
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- classical / temple architecture
def p_column(h=6.0, r=0.45, mat="marble", broken=0.0, n_seg=18):
    """Doric/Ionic-ish shaft with entasis, torus base and echinus capital (broken>0 cuts the top)."""
    top = h * (1 - broken)
    prof = [(r * 1.28, 0.0), (r * 1.28, 0.16), (r * 1.1, 0.2), (r * 1.02, 0.34)]
    n = 7
    for i in range(1, n + 1):
        f = i / n
        y = 0.34 + f * (top - 0.34 - (0.0 if broken else 0.5))
        prof.append((r * (1.0 - 0.14 * f + 0.05 * math.sin(f * math.pi)), y))
    if not broken:
        prof += [(r * 0.86, top - 0.42), (r * 1.1, top - 0.3), (r * 1.22, top - 0.2)]
    else:
        prof += [(r * 0.5, top + 0.02), (0.0, top + 0.05)]
    out = [mk(lathe((0, 0), prof, n_seg, 0.5), mat)]
    if not broken:
        out.append(mk(box(0, top - 0.08, 0, r * 2.9, 0.18, r * 2.9), mat))
    return out


def p_drum(L=2.6, r=0.5, mat="marble", n_seg=16):
    """Fallen column section lying along x."""
    return [mk(tube([(-L / 2, r, 0), (-L / 4, r, 0), (0, r, 0), (L / 4, r, 0), (L / 2, r, 0)], [r * 0.98, r, r, r, r * 0.98], n_seg, 0.5), mat)]


def p_entablature(w=8.0, mat="marble", d=1.3, y=0.0):
    return [mk(box(0, y + 0.3, 0, w, 0.6, d), mat), mk(box(0, y + 0.8, 0, w + 0.3, 0.35, d + 0.25), mat),
            mk(box(0, y + 1.2, 0, w + 0.1, 0.4, d * 0.9), mat)]


def p_steps(w=6.0, n=5, rise=0.22, run=0.55, mat="marble"):
    return [mk(box(0, rise * (i + 0.5), -run * i * 0.5 - run * 0.5 + (n * run) * 0.25, w - i * 0.15, rise, run * (n - i)), mat) for i in range(n)]


def p_pagoda(tiers=5, base_w=6.0, wood="pagoda_wood", roof="pagoda_roof", trim="gold_trim", h_tier=1.5, lift=0.55):
    out = []
    y, w = 0.0, base_w
    out.append(mk(box(0, 0.35, 0, w * 1.15, 0.7, w * 1.15), wood))
    y = 0.7
    for i in range(tiers):
        out.append(mk(box(0, y + h_tier / 2, 0, w * 0.64, h_tier, w * 0.64), wood))
        out.append(mk(box(0, y + h_tier * 0.55, w * 0.33, w * 0.3, h_tier * 0.55, 0.05), "void"))
        out.append(mk(pagoda_roof(0, y + h_tier, 0, w * 0.55, w * 0.55, h_tier * 0.72, lift), roof))
        out.append(mk(box(0, y + h_tier - 0.05, 0, w * 0.7, 0.1, w * 0.7), trim))
        y += h_tier + h_tier * 0.45
        w *= 0.84
    out.append(mk(lathe((0, 0), [(0.18, y - 0.4), (0.12, y), (0.2, y + 0.4), (0.09, y + 1.0), (0.12, y + 1.4), (0.0, y + 2.2)], 10), trim))
    return out


def p_gopuram(mat="gopuram_stone", roof="gopuram_roof", trim="gold_trim", void="void", base_w=9.0, n=7):
    """Stepped South-Indian temple gateway tower: tiers of shrines, barrel vault crown, kalasha finials."""
    out = []
    y = 0.0
    w = base_w
    d = base_w * 0.62
    out.append(mk(box(0, 0.6, 0, w * 1.25, 1.2, d * 1.25), mat))
    y = 1.2
    out.append(mk(box(0, y + 0.9, d * 0.5, w * 0.25, 1.8, 0.35), void))   # doorway
    for i in range(n):
        h = 1.75 - i * 0.07
        out.append(mk(box(0, y + h / 2, 0, w, h, d), mat))
        out.append(mk(box(0, y + h + 0.1, 0, w * 1.07, 0.22, d * 1.07), mat))
        out.append(mk(box(0, y + h + 0.24, 0, w * 1.02, 0.08, d * 1.02), trim))
        k = max(2, int(w / 1.5))
        for j in range(k):
            fx = (j + 0.5) / k - 0.5
            px = fx * (w - 0.6)
            out.append(mk(box(px, y + h * 0.5, d * 0.5 + 0.12, 0.62, h * 0.62, 0.36), mat))
            out.append(mk(box(px, y + h * 0.45, d * 0.5 + 0.31, 0.3, h * 0.38, 0.06), void))
            out.append(mk(ellipsoid((px, y + h * 0.82, d * 0.5 + 0.12), (0.4, 0.26, 0.26), 12, 8), roof))
            out.append(mk(lathe((px, d * 0.5 + 0.12), [(0.06, y + h * 1.0), (0.04, y + h * 1.1), (0.0, y + h * 1.22)], 6), trim))
        y += h + 0.3
        w *= 0.885
        d *= 0.9
    out.append(mk(ellipsoid((0, y + 0.55, 0), (w * 0.62, 0.9, d * 0.62), 20, 12), roof))
    for k in range(5):
        px = (k - 2) * w * 0.28
        out.append(mk(lathe((px, 0), [(0.2, y + 1.2), (0.12, y + 1.45), (0.26, y + 1.7), (0.1, y + 2.05), (0.0, y + 2.45)], 8), trim))
    for s in (-1, 1):
        out.append(mk(spike((s * w * 0.62, y + 0.5, 0), (s * w * 0.8, y + 1.4, 0), 0.14, 6, bend=-s * 1.2), trim))
    return out


def p_gopuram_small(mat="gopuram_stone", roof="gopuram_roof", trim="gold_trim", void="void", w=3.0, n=4):
    return p_gopuram(mat, roof, trim, void, w, n)


# --------------------------------------------------------------------------- figures
def p_buddha(mat="buddha_stone", hair="buddha_hair", scale=1.0):
    """Seated meditating figure (dhyana), height ~2.4, facing +z."""
    S = scale
    out = []
    out.append(mk(ellipsoid((0, 0.34, 0), (1.05, 0.36, 0.78), 22, 12), mat))               # folded legs
    out.append(mk(lathe((0, 0), [(0.7, 0.45), (0.62, 0.85), (0.55, 1.25), (0.46, 1.62), (0.3, 1.86)], 18), mat))
    out.append(mk(ellipsoid((0, 1.58, 0), (0.64, 0.2, 0.36), 18, 10), mat))
    out.append(mk(ellipsoid((0, 2.06, 0.03), (0.27, 0.33, 0.29), 18, 12), mat))
    out.append(mk(ellipsoid((0, 2.36, 0.02), (0.17, 0.14, 0.17), 12, 8), hair))
    out.append(mk(ellipsoid((0, 2.22, 0.0), (0.285, 0.15, 0.3), 16, 8), hair))
    for s in (-1, 1):
        out.append(mk(ellipsoid((s * 0.285, 2.0, 0.0), (0.045, 0.19, 0.07), 8, 8), mat))
        out.append(mk(tube([(s * 0.6, 1.5, 0), (s * 0.72, 1.05, 0.1), (s * 0.5, 0.72, 0.4), (s * 0.15, 0.7, 0.5)], [0.15, 0.14, 0.12, 0.1], 9, 0.5), mat))
    out.append(mk(ellipsoid((0, 0.72, 0.52), (0.3, 0.09, 0.2), 12, 8), mat))
    return place(out, s=S)


def p_sage(mat="sage_stone", trim="gold_trim", plinth="sage_stone"):
    """Robed standing sage statue on a plinth (height ~4.6), facing +z."""
    out = [mk(box(0, 0.45, 0, 1.9, 0.9, 1.5), plinth), mk(box(0, 0.98, 0, 2.1, 0.16, 1.7), plinth)]
    out.append(mk(lathe((0, 0), [(0.78, 1.06), (0.72, 1.3), (0.58, 2.5), (0.52, 3.3), (0.44, 3.8), (0.3, 4.1)], 16), mat))
    out.append(mk(ellipsoid((0, 3.85, 0), (0.55, 0.2, 0.32), 16, 8), mat))
    out.append(mk(ellipsoid((0, 4.35, 0.0), (0.2, 0.27, 0.21), 14, 10), mat))
    out.append(mk(box(0, 4.68, 0, 0.62, 0.07, 0.42), mat))
    out.append(mk(ellipsoid((0, 4.64, 0), (0.18, 0.1, 0.18), 10, 6), mat))
    out.append(mk(spike((0, 4.2, 0.17), (0, 3.55, 0.24), 0.11, 6), mat))
    out.append(mk(ellipsoid((0, 3.15, 0.38), (0.52, 0.17, 0.15), 14, 8), mat))
    for s in (-1, 1):
        out.append(mk(ellipsoid((s * 0.56, 3.25, 0.1), (0.2, 0.62, 0.22), 10, 10), mat))
    out.append(mk(box(0, 3.25, 0.34, 0.12, 1.5, 0.05), trim))
    return out


def p_guardian_base(mat):
    return [mk(box(0, 0.5, 0, 2.4, 1.0, 2.0), mat)]


def p_colossus(mat="colossus_stone", crown="colossus_stone", scale=1.0):
    """Six-armed standing deity of cracked basalt (height ~9), facing +z.  Arms are lofted tubes with fists."""
    out = []
    out.append(mk(lathe((0, 0), [(1.7, 0.0), (1.6, 0.3), (1.15, 2.0), (0.95, 3.6), (0.8, 4.5)], 20), mat))
    out.append(mk(ellipsoid((0, 5.8, 0), (1.15, 1.55, 0.72), 22, 14), mat))
    out.append(mk(ellipsoid((0, 6.95, 0), (1.55, 0.42, 0.7), 20, 10), mat))
    out.append(mk(cyl(0, 7.2, 7.7, 0, 0.36, 0.3, 12), mat))
    out.append(mk(ellipsoid((0, 8.15, 0.05), (0.46, 0.6, 0.5), 18, 12), mat))
    for k in range(7):
        a = (k - 3) / 3.0 * 1.0
        out.append(mk(spike((a * 0.45, 8.5, 0), (a * 0.9, 9.6 - abs(a) * 0.7, -0.1), 0.1, 6), crown))
    arms = [
        [(1.1, 6.9, 0), (2.2, 7.5, 0.1), (2.55, 8.5, 0.25)],
        [(1.2, 6.5, 0.1), (2.5, 6.6, 0.5), (3.6, 6.4, 0.6)],
        [(1.05, 6.0, 0.1), (2.3, 5.6, 0.55), (3.0, 4.7, 0.7)],
    ]
    for arm in arms:
        for s in (-1, 1):
            pts = [(s * x, y, z) for (x, y, z) in arm]
            path = [np.array(pts[0]) * (1 - f) ** 2 + 2 * (1 - f) * f * np.array(pts[1]) + f * f * np.array(pts[2]) for f in np.linspace(0, 1, 8)]
            out.append(mk(tube(path, np.linspace(0.34, 0.22, 8), 10, 0.5), mat))
            out.append(mk(ellipsoid(tuple(path[-1] + np.array([0, 0.08, 0.05])), (0.3, 0.3, 0.3), 12, 8), mat))
    out.append(mk(box(0, 4.35, 0.6, 1.5, 0.35, 0.3), crown))
    return place(out, s=scale)


def p_elephant(mat="elephant_stone", cloth="elephant_cloth", gold="gold_trim", ivory="ivory", scale=1.0):
    """Armoured temple elephant, facing +x, height ~3.6."""
    out = [mk(ellipsoid((0, 2.35, 0), (1.65, 1.15, 0.88), 22, 14), mat),
           mk(ellipsoid((1.75, 2.6, 0), (0.64, 0.72, 0.58), 18, 12), mat),
           mk(ellipsoid((1.95, 3.1, 0), (0.45, 0.28, 0.5), 14, 8), mat)]
    for s in (-1, 1):
        out.append(mk(ellipsoid((1.45, 2.65, s * 0.66), (0.1, 0.6, 0.5), 12, 10), mat))
        out.append(mk(spike((2.0, 1.95, s * 0.3), (2.75, 1.55, s * 0.45), 0.09, 7, bend=0.5), ivory))
    trunk = [(2.1, 2.3, 0), (2.5, 1.5, 0), (2.5, 0.8, 0), (2.28, 0.3, 0.0), (2.0, 0.12, 0)]
    out.append(mk(tube(trunk, [0.32, 0.27, 0.22, 0.17, 0.12], 10, 0.5), mat))
    for (lx, lz) in ((1.0, 0.55), (1.0, -0.55), (-1.05, 0.55), (-1.05, -0.55)):
        out.append(mk(cyl(lx, 0.0, 1.9, lz, 0.34, 0.4, 12), mat))
        out.append(mk(cyl(lx, 0.0, 0.18, lz, 0.4, 0.4, 12), mat))
    out.append(mk(tube([(-1.6, 2.7, 0), (-1.95, 2.0, 0), (-2.0, 1.2, 0)], [0.1, 0.06, 0.04], 6, 0.5), mat))
    out.append(mk(ellipsoid((0.0, 2.55, 0), (1.25, 0.95, 0.93), 22, 12), cloth))
    out.append(mk(box(0.3, 3.4, 0, 0.9, 0.12, 0.8), gold))
    out.append(mk(ellipsoid((1.88, 3.0, 0), (0.5, 0.2, 0.52), 12, 6), cloth))
    return place(out, s=scale)


# --------------------------------------------------------------------------- hell / bone / basalt
def p_rib_arch(R=9.0, a0=-0.15, a1=math.pi + 0.15, ribs=11, bone="bone_black", rib_len=0.42, depth=1.6):
    """Giant colossal rib-cage arch: vertebral spine arc + comb of curved ribs on the inside (arc lies in the XY plane)."""
    angs = np.linspace(a0, a1, 40)
    spine = [(R * math.cos(a), R * math.sin(a), 0.0) for a in angs]
    rad = np.linspace(0.62, 0.34, 40) * (1 + 0.25 * np.abs(np.sin(np.arange(40) * 1.3))) * 0.8
    prof = lambda th, i, n: 1.0 + 0.2 * math.cos(th * 3) + 0.12 * math.sin(i * 1.6)
    out = [mk(tube(spine, rad, 12, 0.4, profile=prof), bone)]
    for k in range(ribs):
        a = a0 + (a1 - a0) * (0.06 + 0.88 * k / (ribs - 1))
        base = np.array([R * math.cos(a), R * math.sin(a), 0.0])
        cen = -np.array([math.cos(a), math.sin(a), 0.0])
        zdir = 1.0 if k % 2 == 0 else -1.0
        L = R * rib_len * (0.8 + 0.4 * math.sin(math.pi * k / (ribs - 1)))
        pts = []
        for f in np.linspace(0, 1, 9):
            p = base + cen * L * f + np.array([0, 0, zdir * depth * math.sin(f * math.pi * 0.9)])
            pts.append(p)
        out.append(mk(tube(pts, np.linspace(0.46, 0.14, 9), 8, 0.4), bone))
    return out


def p_crag(c, size, seed, mat="basalt", strata=0.5, jag=0.3):
    return [mk(rock(c, size, seed=seed, jag=jag, strata=strata, uv_scale=0.12), mat)]


def p_stalactite(x, y_top, z, length, r, mat="basalt", bend=0.0):
    return [mk(spike((x, y_top, z), (x + bend, y_top - length, z), r, 8, bend=0.0), mat)]


def p_lotus(scale=1.0, petal_mat="lotus_petal", core_mat="lotus_core", open_a=58, n=9):
    out = []
    for ring, (o, ln, wd) in enumerate(((open_a, 0.95, 0.27), (open_a * 0.55, 0.8, 0.24), (open_a * 0.2, 0.6, 0.2))):
        for k in range(n - ring):
            az = (k / (n - ring)) * 2 * math.pi + ring * 0.35
            out.append(mk(petal((0, 0.05 + ring * 0.07, 0), ln * scale, wd * scale, az, o, cup=0.3, curl=0.55), petal_mat))
    out.append(mk(ellipsoid((0, 0.18 * scale, 0), (0.17 * scale, 0.1 * scale, 0.17 * scale), 10, 6), core_mat))
    return out


# --------------------------------------------------------------------------- water / jungle
def p_root(path, r0, r1, mat="root_bark", n_seg=10, wobble=0.0, seed=1):
    rng = np.random.default_rng(seed)
    P = np.asarray(path, np.float32).copy()
    if wobble:
        for i in range(1, len(P) - 1):
            P[i] += rng.normal(0, wobble, 3).astype(np.float32) * np.array([1, 0.3, 1], np.float32)
    rad = np.linspace(r0, r1, len(P))
    prof = lambda th, i, n: 1.0 + 0.16 * math.sin(th * 3 + i * 0.7) + 0.08 * math.cos(th * 5 - i)
    return [mk(tube(P, rad, n_seg, 0.5, profile=prof), mat)]


def p_banyan(x, z, h=14.0, spread=3.0, seed=1, mat="root_bark", moss="moss", canopy=True, aerial=7):
    """A tangle of trunk-roots reaching up to a gnarled canopy with hanging aerial roots."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(5):
        ang = k / 5 * 2 * math.pi + rng.uniform(-0.3, 0.3)
        bx, bz = x + math.cos(ang) * spread * 0.8, z + math.sin(ang) * spread * 0.4
        pts = [(bx, -0.4, bz)]
        for f in np.linspace(0.2, 1.0, 7):
            pts.append((x + (bx - x) * (1 - f) * 0.7 + math.sin(f * 5 + k) * 0.35, f * h, z + (bz - z) * (1 - f) * 0.7))
        out += p_root(pts, 1.1 - k * 0.07, 0.6, mat, 10, 0.12, seed + k)
    if canopy:
        for k in range(7):
            a = k / 7 * 2 * math.pi
            cx, cy = x + math.cos(a) * spread * 2.2, h * (0.95 + 0.07 * math.sin(k * 2.0))
            out.append(mk(ellipsoid((cx, cy, z + math.sin(a) * 2.0), (spread * 1.9, 1.5, spread * 1.3), 14, 8,
                                    lambda xx, yy, zz, u, v, s=k: (xx * (1 + 0.15 * math.sin(yy * 3 + s)), yy, zz)), moss))
    for k in range(aerial):
        ax = x + rng.uniform(-spread * 2.4, spread * 2.4)
        az = z + rng.uniform(-1.5, 1.5)
        top = h * rng.uniform(0.75, 0.95)
        pts = [(ax + math.sin(f * 4 + k) * 0.25, top * (1 - f), az) for f in np.linspace(0, 1, 8)]
        out += p_root(pts, 0.12, 0.05, mat, 6, 0.0)
    return out


def p_lily(x, z, r, y=0.03, mat="lily"):
    return [mk(ellipsoid((x, y, z), (r, 0.02, r * 0.92), 14, 4), mat)]


def p_islet(R=5.0, depth=6.0, mat="islet_rock", seed=1, spikes=7, top_mat=None):
    """Floating island: flat top (y=0 plane), tapering craggy underside with hanging spires.  Centre at origin."""
    nz = rng = np.random.default_rng(seed)

    def deform(x, y, z, u, v):
        ph = math.sin(x * 1.3 + z * 0.7 + seed) * 0.12 + math.sin(z * 2.1 - x * 0.5) * 0.08
        if y > 0:
            return x * (1 + ph), y * 0.1, z * (1 + ph)
        t = 1.0 + y / depth
        return x * (max(t, 0.05) ** 0.75) * (1 + ph), y * 1.15, z * (max(t, 0.05) ** 0.75) * (1 + ph)
    out = [mk(ellipsoid((0, 0, 0), (R, depth, R * 0.8), 24, 14, deform, 0.25), mat)]
    r = np.random.default_rng(seed + 5)
    for k in range(spikes):
        a = r.uniform(0, 6.28)
        d = r.uniform(0.0, 0.55) * R
        out.append(mk(spike((math.cos(a) * d, -depth * 0.3 * r.uniform(0.3, 1.0), math.sin(a) * d * 0.7),
                            (math.cos(a) * d * 0.6, -depth * r.uniform(0.9, 1.3), math.sin(a) * d * 0.4), R * 0.09, 6), mat))
    return out


def p_waterfall_sheets(x, y_top, y_bot, z, w, mat="water_sheet", n=3):
    return [mk(box(x + (i - (n - 1) / 2) * w * 1.3, (y_top + y_bot) / 2, z, w, y_top - y_bot, 0.06), mat) for i in range(n)]


# --------------------------------------------------------------------------- bazaar / wood / cloth
def gable_roof(cx, y, cz, w, d, rise, over=0.35, mat="roof_tile", uv=0.3):
    hw, hd = w / 2 + over, d / 2 + over
    P = [(-hw, y, hd), (hw, y, hd), (hw, y + rise, 0), (-hw, y + rise, 0), (-hw, y, -hd), (hw, y, -hd)]
    V = np.array([[cx + p[0], p[1], cz + p[2]] for p in P], np.float32)
    T = np.array([[0, 1, 2], [0, 2, 3], [4, 3, 2], [4, 2, 5], [0, 3, 4], [1, 5, 2]], np.int32)
    UV = np.array([[p[0] * uv, p[2] * uv + p[1] * uv] for p in P], np.float32)
    ao = np.array([0.7, 0.7, 1.0, 1.0, 0.7, 0.7], np.float32)
    return mk((V, UV, T, ao), mat)


def p_stall(w=3.2, d=2.4, h=2.6, wood="wood_dark", roof="roof_tile", cloth="awning_red", lantern="lantern"):
    out = [mk(box(0, 0.08, 0, w + 0.4, 0.16, d + 0.4), wood)]
    for sx in (-1, 1):
        for sz in (-1, 1):
            out.append(mk(cyl(sx * w * 0.47, 0.1, h, sz * d * 0.45, 0.1, 0.09, 8), wood))
    out.append(mk(box(0, 0.62, d * 0.38, w * 0.9, 0.9, 0.5), wood))
    out.append(mk(box(0, h * 0.5, -d * 0.48, w, h, 0.12), wood))
    out.append(gable_roof(0, h, 0, w, d, 0.85, 0.4, roof))
    out.append(mk(box(0, h - 0.35, d * 0.62, w * 0.95, 0.5, 0.05), cloth))
    out.append(mk(ellipsoid((w * 0.3, h - 0.55, d * 0.5), (0.2, 0.26, 0.2), 10, 8), lantern))
    out.append(mk(ellipsoid((-w * 0.3, h - 0.55, d * 0.5), (0.2, 0.26, 0.2), 10, 8), lantern))
    return out


def p_umbrella(r=1.1, h=1.9, cloth="awning_red", wood="wood_dark"):
    return [mk(cyl(0, 0, h + 0.2, 0, 0.04, 0.035, 6), wood),
            mk(lathe((0, 0), [(0.02, h + 0.34), (r * 0.5, h + 0.28), (r * 0.9, h + 0.06), (r * 1.05, h - 0.08), (r * 0.98, h - 0.12)], 14), cloth)]


def p_lantern(r=0.22, mat="lantern", cap="wood_dark"):
    return [mk(ellipsoid((0, 0, 0), (r, r * 1.25, r), 10, 8), mat), mk(cyl(0, r * 1.2, r * 1.4, 0, r * 0.6, r * 0.4, 8), cap),
            mk(cyl(0, -r * 1.4, -r * 1.2, 0, r * 0.4, r * 0.55, 8), cap)]


def plank_deck(x0, x1, y, z, width, n, mat="plank_wood", gap=0.1, thick=0.09, sag=0.0, rise=0.0):
    """Planks along the world X axis from x0 -> x1 (optional sag / rise gradient).  Returns meshes."""
    out = []
    L = (x1 - x0) / n
    for i in range(n):
        f = (i + 0.5) / n
        yy = y + rise * f - sag * 4 * f * (1 - f)
        out.append(mk(box(x0 + L * (i + 0.5), yy, z, L - gap, thick, width, 0.5, 0.7, 1.0), mat))
    return out


def p_rope_bridge(x0, x1, y0, y1, z, width=1.5, sag=0.8, n=26, plank="plank_wood", rope="rope"):
    out = plank_deck(x0, x1, 0, z, width, n, plank, 0.08, 0.1, 0.0, 0.0)
    # rebuild at proper heights with sag
    out = []
    L = (x1 - x0) / n
    for i in range(n):
        f = (i + 0.5) / n
        yy = y0 + (y1 - y0) * f - sag * 4 * f * (1 - f)
        out.append(mk(box(x0 + L * (i + 0.5), yy, z, L * 0.88, 0.1, width, 0.5, 0.7, 1.0), plank))
    for sz in (-1, 1):
        pts = [(x0 + (x1 - x0) * f, y0 + (y1 - y0) * f - sag * 4 * f * (1 - f) + 1.0, z + sz * width / 2) for f in np.linspace(0, 1, 16)]
        out.append(mk(tube(pts, 0.04, 6, 0.5), rope))
        for f in np.linspace(0.04, 0.96, 9):
            yy = y0 + (y1 - y0) * f - sag * 4 * f * (1 - f)
            out.append(mk(cyl(x0 + (x1 - x0) * f, yy, yy + 1.0, z + sz * width / 2, 0.025, 0.025, 4), rope))
    return out


def p_chain(x, y_top, y_bot, z, r=0.1, mat="iron", n=34):
    pts = [(x, y_top + (y_bot - y_top) * f, z) for f in np.linspace(0, 1, n)]
    prof = lambda th, i, nn: 0.62 + 0.5 * abs(math.sin(i * 1.25 + (th * 0.0)))
    return [mk(tube(pts, r, 8, 0.8, profile=prof), mat)]


def p_brazier(r=0.55, h=1.1, mat="iron", leg=True):
    out = [mk(lathe((0, 0), [(0.14, 0.0), (0.11, 0.5 * h), (0.2, 0.7 * h), (r * 0.9, 0.92 * h), (r, h), (r * 0.82, 0.96 * h), (0.0, 0.88 * h)], 14), mat)]
    if leg:
        for k in range(3):
            a = k * 2.094
            out.append(mk(spike((math.cos(a) * 0.12, 0.45 * h, math.sin(a) * 0.12), (math.cos(a) * r * 0.8, 0.0, math.sin(a) * r * 0.8), 0.06, 5), mat))
    return out


def p_skull(r=0.5, bone="bone", void="void"):
    out = [mk(ellipsoid((0, 0, 0), (r, r * 0.92, r * 0.96), 14, 10), bone),
           mk(box(0, -r * 0.78, r * 0.2, r * 0.8, r * 0.36, r * 0.78), bone),
           mk(box(0, -r * 0.98, r * 0.55, r * 0.7, r * 0.1, r * 0.1), void)]
    for s in (-1, 1):
        out.append(mk(ellipsoid((s * r * 0.36, -r * 0.08, r * 0.82), (r * 0.22, r * 0.25, r * 0.2), 8, 8), void))
    out.append(mk(ellipsoid((0, -r * 0.38, r * 0.92), (r * 0.08, r * 0.14, r * 0.1), 6, 6), void))
    return out


def p_skull_throne(bone="throne_stone", skull="bone", void="void", cloth="carpet_red", trim="gold_trim", scale=1.0):
    out = []
    for i in range(5):
        out.append(mk(box(0, 0.22 * (i + 0.5), -0.7 * i * 0.5, 9.5 - i * 0.55, 0.22, 1.5 + 0.0), bone))
    out.append(mk(box(0, 1.6, -1.0, 4.4, 1.0, 2.8), bone))
    out.append(mk(box(0, 4.0, -1.9, 3.8, 5.2, 1.0), bone))
    out.append(mk(box(0, 4.2, -1.35, 2.6, 4.2, 0.1), cloth))
    for k in range(7):
        a = (k - 3) / 3.0
        out.append(mk(spike((a * 1.5, 6.4, -1.9), (a * 2.0, 8.2 - abs(a) * 1.3, -2.0), 0.28, 6), bone))
    out += place(p_skull(0.8, skull, void), 0, 7.0, -1.0)
    for s in (-1, 1):
        out.append(mk(box(s * 2.5, 2.4, -0.9, 0.9, 1.8, 2.2), bone))
        out += place(p_skull(0.55, skull, void), s * 2.5, 3.5, -0.2)
        out.append(mk(spike((s * 2.1, 6.1, -1.9), (s * 3.2, 7.9, -2.1), 0.3, 6, bend=s * 0.6), bone))
    out.append(mk(box(0, 1.2, 0.8, 2.6, 0.12, 0.1), trim))
    return place(out, s=scale)


def p_lancet_window_frame(cx, y_base, z, hw, spring, peak, mat="chapel_stone", depth=0.9, thick=0.35):
    from build_stage_v3 import _arch_extrude
    return [mk(_arch_extrude(cx, y_base, z + depth * 0.5, z - depth * 0.5, hw, spring, peak, thick, n_arc=14), mat)]


def p_rubble(n, area, seed, mat="rubble", size=(0.15, 0.55), y=0.0):
    r = np.random.default_rng(seed)
    area = (min(area[0], area[1]), max(area[0], area[1]), min(area[2], area[3]), max(area[2], area[3]))
    out = []
    for k in range(n):
        s = r.uniform(*size)
        out.append(mk(rock((r.uniform(area[0], area[1]), y + s * 0.25, r.uniform(area[2], area[3])), (s * 1.3, s * 0.6, s),
                           seed=seed + k, jag=0.35, uv_scale=0.2, n_u=9, n_v=6), mat))
    return out


def floor_plane(x0=-60, x1=60, z0=-70, z1=16, uv=0.18, mat="floor", nx=2, nz=2, y=0.0):
    return [mk(grid(x0, x1, z0, z1, nx, nz, lambda xx, zz: y, uv), mat)]
