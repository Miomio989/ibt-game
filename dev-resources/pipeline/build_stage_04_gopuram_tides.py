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
    # Makoto Shinkai golden-violet twilight sunset sky + tranquil shimmering ocean
    a = vgrad(w, 768, [(0.0, (26, 40, 88)), (0.22, (74, 68, 116)), (0.40, (186, 112, 112)),
                       (0.54, (252, 174, 102)), (0.608, (255, 224, 160)), (0.612, (98, 128, 152)),
                       (0.75, (48, 86, 122)), (1.0, (22, 50, 84))])
    sx = w * 0.78
    a = add_glow(a, sx, 442, w * 0.42, 290, (255, 176, 88), 0.78, 1.45)
    # Sculpted Makoto Shinkai sunset cumulus clouds (lit gold-apricot underside, cool violet shadow)
    crgb, ca = shinkai_clouds(w, 468, 12, y_base=395, height=270, sun_x=sx,
                              lit=(255, 226, 168), mid=(236, 142, 108), shd=(86, 70, 114),
                              puffs=24, spread=1.35, rim_boost=0.55)
    a[:468] = a[:468] * (1.0 - 0.86 * ca[..., None]) + crgb * (0.86 * ca[..., None])
    # Clean sunset ocean horizon with glittering solar reflection path
    sea = a[470:]
    yy = np.arange(sea.shape[0], dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    # Subtle reflected rose-gold sky tint on the ocean
    sea_refl = np.exp(-yy / 95.0)[..., None] * np.array((255, 188, 124), np.float32) * 0.32
    sea += sea_refl
    glit = np.exp(-(((xx - sx) / (46 + yy * 1.35)) ** 2)) * (0.45 + 0.55 * np.clip(np.sin(yy * 0.85 + np.sin(xx * 0.04) * 2.0), 0, 1)) * np.exp(-yy / 210.0)
    sea += glit[..., None] * np.array((255, 224, 155), np.float32) * 1.05
    a = add_glow(a, sx, 448, 85, 85, (255, 246, 208), 1.0, 2.2)
    a = add_glow(a, sx, 448, 28, 28, (255, 255, 240), 0.9, 2.4)
    return to_rgba(a)


st.layer("sky", 0.04, base=sky_base, opaque=True, seed=2,
         post=lambda im: tone(im, (1.02, 1.0, 0.99), 1.10, 1.05, 0.20, (24, 16, 38)))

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


def floor_vec(V, c):                                          # glassy mirror tide-pool sky reflections + golden sunset shimmer
    rng = np.random.default_rng(21)
    y0 = int(sc.proj((0, 0, FZ), c["w"])[1])
    sx = c["w"] * 0.76
    for k in range(18):
        ty = rng.uniform(0.08, 0.94)
        y = y0 + ty * (760 - y0)
        rx = (90 + 340 * ty ** 1.35) * rng.uniform(0.55, 1.0)
        ry = rx * 0.11
        x = rng.uniform(0, c["w"])
        ring = [(x + math.cos(a) * rx * (1 + 0.12 * math.sin(a * 3 + k)), y + math.sin(a) * ry) for a in np.linspace(0, 6.283, 40)]
        V.poly(ring, (255, 188, 124, 34))
        inner = [(x + (p[0] - x) * 0.72, y + (p[1] - y) * 0.65) for p in ring]
        V.poly(inner, (255, 228, 170, 28))
    for k in range(135):                                      # crisp horizontal sunset water glints
        ty = rng.uniform(0.04, 0.96)
        y = y0 + ty * (762 - y0)
        x = sx + rng.normal(0, 55 + ty * 440)
        ln = rng.uniform(16, 72) * (0.35 + ty * 0.85)
        V.line([(x, y), (x + ln, y)], (255, 232, 175, int(70 + 115 * (1 - abs(x - sx) / (c["w"] * 0.85)))), 1.3 + ty * 0.8)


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
