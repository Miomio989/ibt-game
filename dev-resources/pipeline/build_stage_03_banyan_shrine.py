"""
Stage 3 - DROWNED SHRINE OF THE THOUSAND ROOTS (concept/stages.zip sheet-03: mangrove swamp, 5-tier pagoda island,
half-submerged meditating Buddhas, stepping-stone causeway, fireflies).
sky 0.04 | far 0.12 (pagoda island, banyans) | shafts/mist | floor 1.0 (flooded causeway) | mid 0.34 | row 0.68 | fg 1.38
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from stage_kit import *          # noqa: E402,F401
from stage_props import *        # noqa: E402,F401

st = Stage("drowned_banyan_shrine", "Drowned Shrine of the Thousand Roots", 3)
st.default_lights = lights((0.2, 0.6, 0.7), (0.62, 0.86, 0.78), (0.0, 0.3, -0.9), (0.55, 1.0, 0.85),
                           (0.10, 0.22, 0.22), (0.12, 0.30, 0.26))
FZ = -34.0
zf = floor_y_to_z(670)
mats, emis = {}, {}
mats["root_bark"] = M("root_bark", surface(21, [(20, 18, 14), (52, 44, 30), (96, 84, 56), (130, 120, 80)], 256, stripes=5, bump=4),
                      base=(0.95, 0.95, 0.9), shadow=(0.18, 0.26, 0.26), rim=(0.5, 1.0, 0.8), rim_s=0.6)
mats["moss"] = M("moss", surface(22, [(16, 38, 22), (38, 78, 40), (86, 130, 60), (140, 176, 90)], 256, bump=3), shadow=(0.14, 0.3, 0.26),
                 rim=(0.6, 1, 0.7), rim_s=0.5)
mats["buddha_stone"] = M("buddha_stone", surface(23, [(54, 66, 60), (104, 120, 104), (150, 164, 140), (190, 198, 170)], 256, bump=2),
                         shadow=(0.22, 0.32, 0.34), rim=(0.6, 1.0, 0.9), rim_s=0.7, rough=0.5)
mats["buddha_hair"] = M("buddha_hair", surface(24, [(24, 40, 34), (50, 76, 60), (84, 108, 80)], 128), shadow=(0.15, 0.25, 0.25))
mats["pagoda_wood"] = M("pagoda_wood", surface(26, [(40, 24, 16), (90, 56, 34), (130, 92, 60)], 256, stripes=6, bump=3),
                        shadow=(0.2, 0.26, 0.28), rim=(0.6, 1, 0.8))
mats["pagoda_roof"] = M("pagoda_roof", surface(27, [(22, 44, 36), (46, 84, 58), (90, 130, 80)], 256, bricks=12, bump=3.5),
                        shadow=(0.15, 0.3, 0.26), rim=(0.7, 1, 0.8), rim_s=0.6)
mats["gold_trim"] = M("gold_trim", None, base=(0.55, 0.46, 0.2), metal=0.85, rough=0.35, shadow=(0.2, 0.28, 0.22))
mats["void"] = M("void", None, base=(0.01, 0.02, 0.02), spec=(0, 0, 0), rim_s=0)
mats["water"] = M("water", surface(25, [(10, 34, 38), (20, 62, 64), (40, 100, 96)], 256, bump=1.6, k=1.2), base=(0.8, 1.0, 0.95),
                  rough=0.12, spec=(0.8, 1, 0.9), shadow=(0.12, 0.26, 0.28), rim_s=0.2)
mats["platform"] = M("platform", surface(28, [(40, 48, 44), (78, 92, 80), (120, 134, 112), (150, 164, 130)], 256, bricks=6, bump=3.2),
                     shadow=(0.18, 0.28, 0.28), rim=(0.6, 1, 0.8))
mats["lily"] = M("lily", surface(29, [(20, 60, 30), (40, 100, 44), (70, 140, 60)], 128), shadow=(0.1, 0.28, 0.2), rim=(0.8, 1, 0.6))
mats["lotus_petal"] = M("lotus_petal", None, base=(1.0, 0.82, 0.88), shadow=(0.45, 0.4, 0.55), rim=(1, 0.9, 0.9), rim_s=0.8, rough=0.3)
mats["lotus_core"] = E("lotus_core", (1.0, 0.8, 0.3))
emis["lotus_core"] = (None, (1.0, 0.85, 0.35))
st.save_textures(mats)


def fbm1d(w, seed, sig, amp=1.0):
    r = np.random.default_rng(seed).standard_normal(w + 8 * int(sig)).astype(np.float32)
    r = ndi.gaussian_filter1d(r, sig)[4 * int(sig): 4 * int(sig) + w]
    return r / (np.abs(r).max() + 1e-6) * amp


def sky_base(w):
    # Makoto Shinkai sunlit misty emerald rainforest depth (clean atmospheric planes, zero wall static!)
    a = vgrad(w, 768, [(0.0, (12, 34, 40)), (0.28, (30, 74, 76)), (0.56, (94, 166, 152)),
                       (0.76, (142, 212, 188)), (1.0, (46, 98, 94))])
    # Sunbreak clearing directly behind the sacred pagoda (balanced luminous emerald-gold, never clipped white)
    a = add_glow(a, w * 0.52, 175, w * 0.34, 340, (145, 218, 190), 0.52, 1.65)
    a = add_glow(a, w * 0.52, 110, w * 0.18, 190, (205, 245, 218), 0.28, 2.1)
    # Soft misty forest cloud-haze layers (clean low-freq glow)
    yy, xx = np.mgrid[0:768, 0:w].astype(np.float32)
    # 3 crisp receding misty jungle treeline silhouettes (Makoto Shinkai atmospheric perspective!)
    rng = np.random.default_rng(33)
    for layer_i, (base_y, col, trunk_w, count, haze_a) in enumerate([
        (360, (66, 128, 118), 18, 22, 0.52),
        (300, (32, 76, 72), 28, 16, 0.68),
        (230, (15, 42, 40), 42, 10, 0.80),
    ]):
        sil = np.zeros((768, w), np.float32)
        for k in range(count):
            tx = rng.uniform(-40, w + 40)
            # Leave bright sunlit clearing open near center behind the pagoda
            if layer_i >= 1 and abs(tx - w * 0.5) < w * (0.14 + 0.06 * layer_i):
                continue
            tw = trunk_w * rng.uniform(0.7, 1.4)
            lean = rng.uniform(-0.12, 0.12)
            # Tapered trunk silhouette
            dx = np.abs(xx - (tx + (yy - 500) * lean))
            trunk = np.clip((tw * (0.55 + 0.45 * np.clip(yy / 768.0, 0, 1)) - dx) / 2.2, 0, 1)
            sil = np.maximum(sil, trunk * (yy > base_y - 140))
            # Soft layered foliage canopy crown
            cy = base_y - rng.uniform(20, 130)
            rx, ry = tw * rng.uniform(3.2, 5.4), rng.uniform(55, 110)
            d = np.sqrt(((xx - tx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            sil = np.maximum(sil, np.clip((1.0 - d) / 0.12, 0, 1))
        # Upper canopy foliage border framing the top corners cleanly
        if layer_i == 2:
            edge = 68 + 46 * fbm1d(w, 14, 70) + 75 * np.clip(np.abs(xx[0] / w - 0.5) * 2.0, 0, 1) ** 1.6
            sil = np.maximum(sil, np.clip((edge[None, :] - yy) / 8.0, 0, 1))
        sil = ndi.gaussian_filter(sil, 1.2 + (2 - layer_i) * 1.1)
        m = (sil * haze_a)[..., None]
        a = a * (1.0 - m) + np.array(col, np.float32) * m
    # Diagonal Makoto Shinkai golden-emerald sunbeams piercing the canopy
    for bx, bw, ba in [(w * 0.54, 95, 0.20), (w * 0.42, 65, 0.14), (w * 0.66, 75, 0.15)]:
        beam_x = bx - (yy - 80) * 0.34
        beam = np.exp(-(((xx - beam_x) / (bw + yy * 0.14)) ** 2)) * np.clip(1.15 - yy / 768.0, 0, 1)
        a += beam[..., None] * np.array((210, 255, 224), np.float32) * ba
    return to_rgba(a)


st.layer("sky", 0.04, base=sky_base, opaque=True, seed=2,
         post=lambda im: tone(im, (0.97, 1.03, 1.0), 1.06, 1.04, 0.24, (4, 16, 16)))

# ---- far
far = floor_plane(-190, 190, -150, FZ - 0.01, 0.07, "water", y=-0.2)
far += p_crag((0, -0.5, -76), (24, 4.5, 13), 61, "moss", 0.4, 0.25)
far += place(p_pagoda(5, 6.0, "pagoda_wood", "pagoda_roof", "gold_trim", 1.5, 0.55), 0, 2.0, -76, 3.3)
far += p_banyan(-46, -84, 36, 6, 3, "root_bark", "moss")
far += p_banyan(48, -82, 34, 6, 4, "root_bark", "moss")
for k, (x, s) in enumerate([(-30, 2.6), (-18, 2.1), (19, 2.2), (31, 2.7)]):
    far += place(p_buddha("buddha_stone", "buddha_hair"), x, -1.0, -56 - k % 2 * 6, s)


def far_vec(V, c):
    px = c["px"]
    rng = np.random.default_rng(5)
    for k in range(34):                                   # hanging moss / vine threads
        x = rng.uniform(-70, 70)
        top = px((x, 38, -70))
        ln = rng.uniform(80, 250)
        pts = [(top[0] + math.sin(f * 5 + k) * 6, top[1] + f * ln) for f in np.linspace(0, 1, 12)]
        V.taper(pts, 5, 1.5, (20, 60, 40, 200))
    for k in range(22):                                   # soft firefly facets over the water
        p = px((rng.uniform(-50, 50), rng.uniform(1, 14), rng.uniform(-70, -40)))
        for r_, a_ in ((11, 28), (6, 70), (2.6, 235)):
            V.poly([(p[0] + math.cos(t) * r_, p[1] + math.sin(t) * r_) for t in np.linspace(0, 6.283, 14)], (230, 255, 150, a_))


st.layer("far", 0.12, far, mats, emissive=emis, vec=far_vec, seed=3,
         post=lambda im: tone(depth_haze(ground_haze(im, (120, 180, 160), 0.45, 440, 540), (70, 120, 112), 0, 520, 0.28), (0.97, 1.02, 1.0), 1.05, 1.05, 0.25),
         accent=lambda im: rim_accent(im, (150, 220, 190), 170, 3, 16, 40, -35, 0.28, 9))
shaft_sheet(os.path.join(st.out, "anim_shafts.png"), color=(170, 235, 200), x0=0.55, seed=4)
st.anim("shafts", "anim_shafts.png", 6, 3, 2, 3)
st.overlay("shafts", "shafts", 0.2, "add", 0.55, y=0)

# ---- mid / row / fg meshes (built first so the floor can mirror them)
mid = []
for s in (-1, 1):
    mid += place(p_buddha("buddha_stone", "buddha_hair"), s * 15, -1.0, -24, 3.1, flip=(s > 0))
    mid += p_banyan(s * 36, -30, 28, 4.5, 11 + int(s), "root_bark", "moss", aerial=5)
    mid += p_crag((s * 22, -0.2, -22), (4, 1.6, 3), 71 + int(s), "moss", 0.3, 0.3)
for k, (x, z) in enumerate([(-8, -28), (7, -27), (-24, -30), (24, -29), (0, -32)]):
    mid += p_lily(x, z, 1.6, y=-0.15)
row = []
for s in (-1, 1):
    row += place(p_buddha("buddha_stone", "buddha_hair"), s * 12.5, -0.8, zf - 9, 2.3, flip=(s > 0))
    row += p_root([(s * 17, 30, zf - 12), (s * 16.5, 20, zf - 12), (s * 17.5, 8, zf - 11), (s * 16, -0.3, zf - 10)], 1.0, 0.7, "root_bark", 10, 0.3, 5)
for k, (x, z, sc_) in enumerate([(-5, zf - 12, 1.9), (3.5, zf - 13, 1.6), (7.5, zf - 8, 1.5), (-8.5, zf - 7, 1.4)]):
    row += place(p_lotus(sc_, "lotus_petal", "lotus_core", 52), x, -0.1, z)
    row += p_lily(x + 1.3, z + 0.6, 1.4 * sc_ * 0.6, y=-0.15)
fl = floor_plane(-80, 80, FZ, 16, 0.08, "water", y=-0.22)
fl += [mk(box(0, -0.06, zf - 0.5, 48, 0.3, 12.0), "platform")]
rng_ = np.random.default_rng(3)
for k in range(9):
    z = zf - 7 - k * 2.9
    fl += [mk(box(math.sin(k * 1.7) * 1.2, -0.08, z, 3.6 - k * 0.1, 0.26, 2.3), "platform")]
for k in range(22):
    fl += p_lily(rng_.uniform(-26, 26), rng_.uniform(FZ + 2, zf - 8), rng_.uniform(0.7, 1.5), y=-0.18)


def floor_vec(V, c):
    rng = np.random.default_rng(9)
    for k in range(60):                                   # ripple rings on the water (perspective-squashed ellipses)
        y = rng.uniform(c["h"] * 0.0 + 520, 760)
        sc_ = (y - 480) / 280.0
        x = rng.uniform(0, c["w"])
        rx, ry = 26 * sc_ + 6, (26 * sc_ + 6) * 0.2
        V.line([(x + math.cos(t) * rx, y + math.sin(t) * ry) for t in np.linspace(0, 6.283, 28)], (190, 240, 220, 90), 1.6)


y_edge = floor_layer(st, fl, mats, FZ, (60, 110, 104), (14, 42, 46), emissive=emis, refl_meshes=row + mid,
                     refl_kw=dict(strength=(0.35, 0.12), ripple=3.5), vec=floor_vec,
                     post=lambda im: tone(im, (0.98, 1.03, 1.0), 1.05, 1.08, 0.3, (3, 12, 12)))

st.layer("mid", 0.34, mid, mats, emissive=emis, seed=5, post=lambda im: tone(ground_haze(im, (100, 160, 150), 0.25, 470, 560), (0.98, 1.03, 1.0), 1.05, 1.05, 0.15),
         accent=lambda im: rim_accent(im, (160, 230, 200), 190, 3, 16, 40, -30, 0.28, 11))
st.layer("row", 0.68, row, mats, emissive=emis, seed=6, post=lambda im: tone(im, (1.0, 1.04, 1.0), 1.06, 1.06, 0.1),
         accent=lambda im: rim_accent(im, (170, 235, 200), 170, 3, 16, 40, -25, 0.28, 13))
mist_sheet(os.path.join(st.out, "anim_mist.png"), color=(170, 215, 205), seed=9, density=0.55, band=(0.62, 0.35))
st.anim("mist", "anim_mist.png", 6, 3, 2, 3)
st.overlay("mist", "mist", 0.5, "alpha", 0.5, y=0)

fg = []
for s in (-1, 1):
    fg += p_root([(s * 9.5, 30, 6), (s * 9.0, 20, 6), (s * 10.3, 8, 5.5), (s * 9.2, -1, 5)], 0.9, 0.55, "root_bark", 10, 0.25, 7)
    fg += p_root([(s * 12.2, 30, 5), (s * 12.0, 18, 5), (s * 11.4, 6, 4), (s * 12.2, -1, 4)], 0.7, 0.4, "root_bark", 10, 0.25, 8)


def fg_vec(V, c):                                           # giant lily leaves (vector discs + veins)
    for (cx, cy, rx, ry) in [(150, 700, 220, 62), (330, 748, 150, 40), (c["w"] - 170, 712, 230, 66), (c["w"] - 360, 752, 150, 42)]:
        ring = [(cx + math.cos(t) * rx, cy + math.sin(t) * ry) for t in np.linspace(0.18, 6.1, 44)] + [(cx, cy)]
        V.poly(ring, (18, 60, 34, 245))
        V.poly([(cx + math.cos(t) * rx * 0.9, cy - 3 + math.sin(t) * ry * 0.85) for t in np.linspace(0.2, 6.1, 44)] + [(cx, cy)], (36, 100, 50, 235))
        for t in np.linspace(0.3, 6.0, 14):
            V.line([(cx, cy), (cx + math.cos(t) * rx * 0.9, cy + math.sin(t) * ry * 0.85)], (110, 170, 90, 150), 1.6)


st.foreground(meshes=fg, mats=mats, vec=fg_vec, seed=7, post=lambda im: tone(im, (0.8, 0.88, 0.84), 1.0, 1.05, 0.0))

st.particles(kind="firefly", count=70, colors=[[225, 255, 140], [170, 255, 200]], speed=[6, 20], size=[1.6, 3.6], sway=40)
st.particles(kind="mote", count=40, colors=[[190, 240, 210]], speed=[4, 12], size=[1, 2.2], sway=18)
st.finish(label="DROWNED SHRINE OF THE THOUSAND ROOTS", accent=[120, 230, 190], shadow=[3, 12, 12], music_hint="jade_serpent")
