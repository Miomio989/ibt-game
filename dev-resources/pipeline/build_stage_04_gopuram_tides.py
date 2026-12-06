"""
Stage 4 - GOPURAM OF THE TIDAL MIRROR (concept/stages.zip sheet-04: sunset sea, stepped temple gateway, armoured
elephants on a mirror-wet tidal flat).
sky 0.04 (sunset sky + sea) | far 0.12 (gopuram, shrine towers) | glow | floor 1.0 (wet sand + sky pools) | mid | row | fg
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from stage_kit import *          # noqa: E402,F401
from stage_props import *        # noqa: E402,F401

st = Stage("gopuram_tidal_flats", "Gopuram of the Tidal Mirror", 4)
st.default_lights = lights((-0.4, 0.5, 0.75), (0.78, 0.66, 0.62), (0.7, 0.22, -0.8), (1.7, 0.95, 0.42),
                           (0.34, 0.38, 0.58), (0.52, 0.36, 0.28))
FZ = -40.0
zf = floor_y_to_z(670)
mats = {}
mats["gopuram_stone"] = M("gopuram_stone", surface(31, [(60, 50, 44), (104, 88, 76), (150, 128, 104), (188, 160, 128)], 256, bricks=10, bump=3),
                          shadow=(0.36, 0.30, 0.46), rim=(1, 0.7, 0.4), rim_s=0.8)
mats["gopuram_roof"] = M("gopuram_roof", surface(32, [(50, 44, 48), (88, 78, 80), (130, 112, 106)], 256, bricks=14, bump=3.5),
                         shadow=(0.34, 0.3, 0.46), rim=(1, 0.7, 0.4), rim_s=0.8)
mats["gold_trim"] = M("gold_trim", None, base=(0.78, 0.58, 0.24), metal=0.9, rough=0.28, rim=(1, 0.85, 0.5), rim_s=0.9, shadow=(0.4, 0.3, 0.3))
mats["void"] = M("void", None, base=(0.02, 0.015, 0.02), spec=(0, 0, 0), rim_s=0)
mats["elephant_stone"] = M("elephant_stone", surface(33, [(58, 60, 66), (96, 100, 106), (140, 142, 146), (176, 174, 170)], 256, bump=2.5),
                           shadow=(0.34, 0.34, 0.5), rim=(1, 0.72, 0.42), rim_s=1.0, rough=0.5)
mats["elephant_cloth"] = M("elephant_cloth", surface(34, [(80, 18, 22), (140, 36, 34), (200, 150, 60)], 256, stripes=8, bump=2),
                           shadow=(0.4, 0.2, 0.3), rim=(1, 0.7, 0.4))
mats["ivory"] = M("ivory", None, base=(0.9, 0.84, 0.7), shadow=(0.5, 0.42, 0.5), rim=(1, 0.8, 0.5))
mats["wet_sand"] = M("wet_sand", surface(35, [(70, 64, 60), (120, 100, 86), (176, 142, 110)], 256, bump=2, k=1.3), base=(0.95, 0.92, 0.95),
                     rough=0.15, spec=(1, 0.85, 0.6), shadow=(0.4, 0.34, 0.5), rim_s=0.3)
mats["sea_far"] = M("sea_far", surface(36, [(40, 74, 96), (80, 118, 136), (160, 160, 160)], 256, bump=1.5), rough=0.1, spec=(1, 0.8, 0.6))
mats["rock"] = M("rock", surface(37, [(30, 32, 36), (60, 62, 68), (104, 100, 100), (150, 130, 112)], 256, bump=4), shadow=(0.3, 0.3, 0.48),
                 rim=(1, 0.7, 0.4), rim_s=1.0)
st.save_textures(mats)
HY = 468


def sky_base(w):
    a = vgrad(w, 768, [(0, (46, 56, 100)), (0.28, (150, 110, 124)), (0.5, (250, 178, 104)), (0.61, (255, 214, 150)), (0.612, (92, 130, 150)),
                       (0.75, (46, 86, 118)), (1, (24, 56, 90))])
    sx = w * 0.78
    a = add_glow(a, sx, 440, w * 0.36, 300, (255, 170, 80), 0.75, 1.3)
    cl = cloud_field(w, 468, 12, base=44, thr=0.46, soft=0.22, stretch=3.0)
    lit = np.clip(blob(w, 468, sx, 450, w * 0.7, 380, 1.1), 0, 1)[..., None]
    ccol = np.array((120, 96, 128), np.float32) * (1 - lit) + np.array((255, 176, 112), np.float32) * lit
    top = a[:468]
    top = top * (1 - 0.88 * cl[..., None]) + cl[..., None] * ccol * 0.88
    a[:468] = top
    sea = a[470:]
    yy = np.arange(sea.shape[0], dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    glit = np.exp(-(((xx - sx) / (60 + yy * 1.6)) ** 2)) * np.clip(0.5 + 0.5 * np.sin(yy * 0.9 + xx * 0.03), 0, 1) * np.exp(-yy / 230.0)
    sea += glit[..., None] * np.array((255, 200, 120), np.float32) * 0.9
    sea += (np.sin(yy * 0.5 + 3 * np.sin(xx / 70.0)) * 4)[..., None]
    a = add_glow(a, sx, 452, 90, 90, (255, 235, 180), 1.0, 2.2)
    return to_rgba(a)


st.layer("sky", 0.04, base=sky_base, opaque=True, seed=2, paint_kw=dict(passes=[(18, 54, 0.9), (9, 30, 1.0), (4, 14, 0.5)]),
         post=lambda im: tone(im, (1.02, 1.0, 0.98), 1.1, 1.06, 0.25, (30, 20, 40)))

far = floor_plane(-190, 190, -150, FZ - 0.01, 0.06, "sea_far")
far += place(p_gopuram("gopuram_stone", "gopuram_roof", "gold_trim", "void", 9.0, 7), 0, 0, -66, 2.45)
for s in (-1, 1):
    far += place(p_gopuram_small("gopuram_stone", "gopuram_roof", "gold_trim", "void", 3.4, 4), s * 27, 0, -62, 2.3)
    far += p_crag((s * 46, 2.5, -72), (11, 4, 7), 41 + int(s), "rock", 0.5, 0.3)
    far += p_crag((s * 14, 1.2, -50), (5, 2.2, 3.5), 45 + int(s), "rock", 0.4, 0.3)


def far_vec(V, c):
    px = c["px"]
    rng = np.random.default_rng(3)
    for k in range(10):                                     # sunlit gold edge lines on the tower tiers (vector detail)
        y = 0.4 + k * 1.9
        a, b = px((-5.5 + k * 0.28, y + 1.9, -63.4)), px((5.5 - k * 0.28, y + 1.9, -63.4))
        V.line([a, b], (255, 214, 140, 90), 2)
    for k in range(7):                                      # gulls
        x, y = px((rng.uniform(-30, 40), rng.uniform(12, 30), -80))
        V.line([(x - 12, y + 4), (x - 5, y - 4), (x, y), (x + 5, y - 4), (x + 12, y + 4)], (60, 44, 60, 220), 2.2)


st.layer("far", 0.12, far, mats, vec=far_vec, seed=3,
         post=lambda im: tone(ground_haze(im, (255, 190, 130), 0.4, 440, 530), (1.02, 1.0, 0.98), 1.08, 1.05, 0.2, (30, 20, 40)),
         accent=lambda im: rim_accent(im, (255, 200, 130), 200, 3, 16, 40, -35, 0.3, 9))
pulse_sheet(os.path.join(st.out, "anim_glow.png"), color=(255, 150, 70), band=0.62, thickness=0.18, seed=4)
st.anim("glow", "anim_glow.png", 6, 3, 2, 3)
st.overlay("sun_glow", "glow", 0.12, "add", 0.6, y=40)

mid = []
for s in (-1, 1):
    mid += place(p_elephant("elephant_stone", "elephant_cloth", "gold_trim", "ivory"), s * 18, 0, -25, 2.0, flip=(s > 0))
    mid += p_crag((s * 28, 1.2, -22), (4, 2.4, 3), 51 + int(s), "rock", 0.4, 0.3)
row = []
row += place(p_elephant("elephant_stone", "elephant_cloth", "gold_trim", "ivory"), 14, 0, zf - 11, 1.6, flip=True)
row += place(p_elephant("elephant_stone", "elephant_cloth", "gold_trim", "ivory"), -15, 0, zf - 15, 1.4)
for k, (x, z, s) in enumerate([(-8, zf - 5, 1.2), (9, zf - 7, 1.0), (0, zf - 14, 1.5), (-21, zf - 7, 1.1), (22, zf - 7, 1.2)]):
    row += p_crag((x, s * 0.5, z), (s * 1.6, s, s * 1.2), 61 + k, "rock", 0.3, 0.3)
fl = floor_plane(-80, 80, FZ, 16, 0.07, "wet_sand")
fl += p_rubble(18, (-26, 26, FZ + 6, zf - 4), 31, "rock", (0.2, 0.6))


def floor_vec(V, c):                                          # tide pools mirroring the sunset sky (vector gradients)
    rng = np.random.default_rng(21)
    sx = c["w"] * 0.62
    for k in range(26):
        y = rng.uniform(40, 270) + 0
        t = y / 276.0
        rx = (60 + 360 * t ** 1.4) * rng.uniform(0.5, 1.0)
        ry = rx * 0.16
        x = rng.uniform(0, c["w"])
        ring = [(x + math.cos(a) * rx * (1 + 0.15 * math.sin(a * 3 + k)), y + 500 - 460 * 0 + math.sin(a) * ry) for a in np.linspace(0, 6.283, 36)]
        ring = [(p[0], p[1] - 480 + 468 + 0) for p in ring]
        # sky reflection bands inside the pool
        V.poly(ring, (255, 190, 120, 70))
        V.poly([(x + (p[0] - x) * 0.75, y + (p[1] - y) * 0.75 - 480 + 468 + 12) for p in ring[:30]], (255, 226, 160, 60))
        V.line(ring + ring[:1], (255, 236, 190, 90), 1.6)
    for k in range(120):                                      # sun glitter streaks
        y = rng.uniform(30, 270)
        x = sx + rng.normal(0, 40 + y * 2.0)
        V.line([(x, y + 30), (x + rng.uniform(14, 60) * (0.3 + y / 270), y + 30)], (255, 224, 160, 150), 1.6)


floor_layer(st, fl, mats, FZ, (214, 150, 116), (88, 108, 128), refl_meshes=row + mid, refl_kw=dict(strength=(0.45, 0.14), ripple=2.5),
            vec=floor_vec, post=lambda im: tone(im, (1.02, 1.0, 1.0), 1.08, 1.07, 0.28, (24, 16, 34)))
st.layer("mid", 0.34, mid, mats, seed=5, post=lambda im: tone(ground_haze(im, (255, 190, 130), 0.2, 470, 560), (1.02, 1.0, 0.98), 1.06, 1.05, 0.15),
         accent=lambda im: rim_accent(im, (255, 200, 130), 190, 3, 16, 40, -30, 0.3, 11))
st.layer("row", 0.68, row, mats, seed=6, post=lambda im: tone(im, (1.02, 1.0, 0.98), 1.06, 1.06, 0.1),
         accent=lambda im: rim_accent(im, (255, 210, 140), 170, 3, 16, 40, -25, 0.3, 13))
mist_sheet(os.path.join(st.out, "anim_mist.png"), color=(255, 206, 170), seed=11, density=0.4, band=(0.7, 0.3))
st.anim("mist", "anim_mist.png", 6, 3, 2, 3)
st.overlay("mist", "mist", 0.5, "alpha", 0.45, y=0)

fg = []
for s in (-1, 1):
    fg += p_crag((s * 10.2, -0.5, 6), (3.0, 4.2, 3), 71 + int(s), "rock", 0.5, 0.4)
    fg += p_crag((s * 12.4, 1.5, 4), (2.4, 6.5, 3), 77 + int(s), "rock", 0.6, 0.4)
st.foreground(meshes=fg, mats=mats, seed=7, post=lambda im: tone(im, (0.72, 0.62, 0.62), 1.0, 1.05, 0.0))

st.particles(kind="mote", count=46, colors=[[255, 214, 150], [255, 190, 120]], speed=[6, 18], size=[1, 2.6], sway=26)
st.particles(kind="petal", count=14, colors=[[255, 160, 90], [255, 120, 80]], speed=[14, 30], size=[2, 4], sway=40)
st.finish(label="GOPURAM OF THE TIDAL MIRROR", accent=[255, 176, 100], shadow=[20, 10, 26], music_hint="crimson_pulse")
