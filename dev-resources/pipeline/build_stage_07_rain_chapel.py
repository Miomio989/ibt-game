"""
Stage 7 - RAIN CHAPEL OF THE BLACK LOTUS (concept/stages.zip sheet-07: flooded Gothic chapel, lancet windows with
multi-armed bodhisattva stained glass, candles, black lotuses on wet flagstones, falling rain).
sky 0.04 (vault gloom) | far 0.12 (arcade wall + vector stained glass) | floor 1.0 (flooded flags) | mid | row | fg
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from stage_kit import *          # noqa: E402,F401
from stage_props import *        # noqa: E402,F401

st = Stage("rain_chapel_black_lotus", "Rain Chapel of the Black Lotus", 7)
st.default_lights = lights((0.0, 0.5, 0.85), (0.40, 0.48, 0.72), (0.0, 0.3, -0.9), (0.75, 0.52, 0.95), (0.10, 0.12, 0.22), (0.46, 0.30, 0.12))
FZ = -40.0
zf = floor_y_to_z(670)
mats, emis = {}, {}
CS = [(26, 28, 34), (52, 56, 64), (88, 92, 100), (120, 124, 126)]
mats["chapel_stone"] = M("chapel_stone", surface(71, CS, 256, bricks=8, bump=4), shadow=(0.22, 0.24, 0.40), rim=(0.7, 0.55, 1.0), rim_s=0.8)
mats["wet_flag"] = M("wet_flag", surface(72, [(22, 24, 30), (44, 48, 58), (74, 78, 88)], 256, bricks=5, bump=3), base=(0.9, 0.95, 1.0), rough=0.12,
                     spec=(0.8, 0.9, 1.0), shadow=(0.18, 0.22, 0.36), rim_s=0.4)
mats["void"] = M("void", None, base=(0.01, 0.01, 0.03), spec=(0, 0, 0), rim_s=0)
mats["candle_wax"] = M("candle_wax", None, base=(0.9, 0.85, 0.7), shadow=(0.4, 0.3, 0.3), rim=(1, 0.7, 0.4))
mats["lily"] = M("lily", surface(73, [(14, 40, 30), (28, 70, 46), (50, 100, 60)], 128), shadow=(0.1, 0.2, 0.3))
mats["lotus_petal"] = M("lotus_petal", None, base=(0.11, 0.05, 0.16), shadow=(0.08, 0.05, 0.16), rough=0.25, metal=0.2, rim=(0.75, 0.5, 1.0), rim_s=1.5, spec=(0.8, 0.6, 1))
mats["lotus_core"] = E("lotus_core", (1.0, 0.75, 0.4))
emis["lotus_core"] = (None, (1.2, 0.85, 0.4))
st.save_textures(mats)


def sky_base(w):
    a = vgrad(w, 768, [(0, (6, 8, 16)), (0.5, (16, 20, 34)), (1, (34, 38, 58))])
    a = add_glow(a, w * 0.5, 330, w * 0.4, 300, (60, 60, 120), 0.5, 1.4)
    img = to_rgba(a)
    d = ImageDraw.Draw(img)
    for k in range(-3, 4):                                    # groin-vault ribs fading into the dark
        cx = w / 2 + k * 380
        for off in (0, 26):
            pts = [(cx - 420 + off + 840 * t, 40 + 380 * (1 - math.sin(math.pi * t)) ** 1.4) for t in np.linspace(0, 1, 40)]
            d.line(pts, fill=(54, 58, 82, 255), width=10)
    return img


st.layer("sky", 0.04, base=sky_base, opaque=True, seed=2,
         post=lambda im: tone(im, (0.95, 0.98, 1.05), 1.05, 1.05, 0.28, (4, 4, 10)))

WZ, WY0, HW, SP, PK = -45.0, 8.0, 3.2, 11.0, 17.0
WX = [-30, -20, -10, 0, 10, 20, 30]
far = [mk(box(0, 30, -47.4, 150, 60, 1.6), "chapel_stone")]
far += floor_plane(-150, 150, -80, FZ - 0.01, 0.1, "wet_flag")
for x in WX:
    far += [mk(box(x, WY0 + 7, WZ - 1.0, HW * 2, 14, 0.1), "void")]
    far += p_lancet_window_frame(x, WY0, WZ, HW + 0.2, SP, PK, "chapel_stone", 1.2, 0.7)
    far += [mk(cyl(x + 5, 0, 44, WZ + 0.2, 1.05, 0.9, 14), "chapel_stone"), mk(box(x + 5, 40, WZ + 0.2, 2.6, 0.6, 2.6), "chapel_stone")]
    far += [mk(box(x, 5.0, WZ + 0.8, 8.4, 0.5, 1.4), "chapel_stone")]
far += [mk(box(0, 0.8, WZ + 1.4, 150, 1.6, 2.2), "chapel_stone")]

GL = [((50, 36, 130), (244, 206, 112)), ((26, 66, 140), (236, 232, 222)), ((84, 34, 120), (214, 96, 76)), ((24, 90, 120), (248, 214, 140))]


def far_vec(V, c):
    px = c["px"]

    def arch(cx, inset):
        L = [(cx - HW + inset, WY0 + 0.0), (cx - HW + inset, WY0 + SP)]
        for t in np.linspace(0, 1, 9)[1:]:
            L.append((cx - HW + inset + (HW - inset) * t, WY0 + SP + (PK - SP - inset * 0.7) * (1 - (1 - t) ** 2.2)))
        R = [(2 * cx - x, y) for (x, y) in L[::-1]]
        return L + R

    for i, x in enumerate(WX):
        base, robe = GL[i % 4]
        z = WZ + 0.2
        glow = [px((a, b, z)) for (a, b) in arch(x, -0.9)]
        V.poly(glow, (*base, 38))
        V.poly([px((a, b, z)) for (a, b) in arch(x, 0.0)], (*base, 255))
        V.poly([px((a, b, z)) for (a, b) in arch(x, 0.45)], (int(base[0] * 1.4) + 14, int(base[1] * 1.4) + 14, int(base[2] * 1.25) + 20, 255))
        cy = WY0 + 13.2
        V.poly([px((x + math.cos(t) * 1.55, cy + 0.2 + math.sin(t) * 1.55, z)) for t in np.linspace(0, 6.283, 28)], (255, 224, 140, 255))   # halo
        V.poly([px((x + math.cos(t) * 1.15, cy + 0.2 + math.sin(t) * 1.15, z)) for t in np.linspace(0, 6.283, 28)], (*base, 255))
        V.poly([px((x + math.cos(t) * 0.55, cy + 0.15 + math.sin(t) * 0.62, z)) for t in np.linspace(0, 6.283, 20)], (238, 206, 168, 255))   # face
        V.poly([px((x - 1.0, cy - 1.0, z)), px((x + 1.0, cy - 1.0, z)), px((x + 2.3, WY0 + 2.0, z)), px((x - 2.3, WY0 + 2.0, z))], (*robe, 255))
        V.poly([px((x - 0.35, cy - 0.6, z)), px((x + 0.35, cy - 0.6, z)), px((x + 0.7, WY0 + 2.0, z)), px((x - 0.7, WY0 + 2.0, z))], (255, 244, 220, 160))
        for s in (-1, 1):                                    # six graceful arms tucked cleanly INSIDE the lancet arch
            for j, ang in enumerate((0.28, -0.18, -0.62)):
                sh = (x + s * 0.68, cy - 1.05 - j * 0.38)
                hand = (sh[0] + s * 1.52 * math.cos(ang), sh[1] + 1.52 * math.sin(ang) + 0.55)
                mid_ = ((sh[0] + hand[0]) / 2, (sh[1] + hand[1]) / 2 + 0.32)
                V.line([px((sh[0], sh[1], z)), px((mid_[0], mid_[1], z)), px((hand[0], hand[1], z))], (*robe, 245), 4.6)
                p = px((hand[0], hand[1], z))
                V.poly([(p[0] + math.cos(t) * 3.8, p[1] + math.sin(t) * 3.8) for t in np.linspace(0, 6.283, 8)], (238, 206, 168, 250))
        for gx in (-HW * 0.5, HW * 0.5):                     # lead cames
            V.line([px((x + gx, WY0, z)), px((x + gx, WY0 + SP + 2, z))], (14, 12, 22, 235), 2.4)
        for gy in np.arange(WY0 + 2.5, WY0 + PK - 2, 3.0):
            V.line([px((x - HW, gy, z)), px((x + HW, gy, z))], (14, 12, 22, 215), 2.0)
        V.line([px((a, b, z)) for (a, b) in arch(x, 0.0)] + [px((x - HW, WY0, z))], (14, 12, 22, 255), 4.2)


st.layer("far", 0.12, far, mats, vec=far_vec, vec_bloom=0.28, seed=3,
         post=lambda im: tone(ground_haze(im, (46, 56, 98), 0.24, 440, 540), (0.98, 1.0, 1.05), 1.12, 1.06, 0.26, (4, 4, 10)),
         accent=lambda im: rim_accent(im, (185, 155, 245), 170, 3, 16, 40, -35, 0.30, 9))

mid, row = [], []
for s in (-1, 1):
    for k, px_ in enumerate((14, 23, 32)):
        mid += place(p_column(26.0, 1.15, "chapel_stone"), s * px_, 0, -28)
    for k in range(2):
        mid += p_lancet_window_frame(s * (18.5 + 9 * k), 15.0, -28.2, 3.7, 4.0, 8.0, "chapel_stone", 1.0, 0.7)
    mid += place(p_steps(8.0, 4, 0.32, 0.8, "chapel_stone"), s * 20, 0, -23)
    for k in range(6):
        mid += [mk(cyl(s * (17 + k * 0.9), 1.28, 1.9 + (k % 3) * 0.15, -22 + (k % 2) * 0.5, 0.1, 0.1, 6), "candle_wax")]
for k in range(12):
    a = k / 12 * 6.283
    x, z = math.cos(a) * 11.5, zf - 9 + math.sin(a) * 4.0
    row += place(p_lotus(1.4 + 0.5 * math.sin(k * 1.7), "lotus_petal", "lotus_core", 56), x, 0.03, z)
    if k % 2:
        row += p_lily(x + 1.0, z + 0.7, 1.0, y=0.03)
for s in (-1, 1):
    row += p_rubble(8, (s * 9, s * 16, zf - 12, zf - 5), 5 + int(s), "chapel_stone", (0.2, 0.5))
    for k in range(5):
        row += [mk(cyl(s * (14 + k * 0.7), 0.0, 0.5 + (k % 2) * 0.2, zf - 6 - (k % 3), 0.1, 0.1, 6), "candle_wax")]
fl = floor_plane(-80, 80, FZ, 16, 0.1, "wet_flag")


def floor_vec(V, c):
    rng = np.random.default_rng(7)
    y0 = int(sc.proj((0, 0, FZ), c["w"])[1])
    cx = c["w"] / 2
    for k in range(75):                                       # glistening Garden-of-Words rain ripple rings on flooded floor
        t_y = rng.uniform(0.05, 0.96)
        y = y0 + t_y * (762 - y0)
        sc_ = 0.35 + t_y * 0.95
        x = rng.normal(cx, c["w"] * 0.26)
        rx = (14 + rng.uniform(0, 26)) * sc_
        V.line([(x + math.cos(t) * rx, y + math.sin(t) * rx * 0.19) for t in np.linspace(0, 6.283, 24)], (188, 212, 255, 95), 1.4)


floor_layer(st, fl, mats, FZ, (30, 34, 52), (12, 14, 24), refl_meshes=row + mid, refl_kw=dict(strength=(0.55, 0.2), ripple=3.0), emissive=emis,
            vec=floor_vec, post=lambda im: tone(im, (0.96, 0.99, 1.04), 1.05, 1.08, 0.32, (4, 4, 10)))
st.layer("mid", 0.34, mid, mats, emissive=emis, seed=5, post=lambda im: tone(ground_haze(im, (60, 70, 110), 0.2, 470, 560), (0.97, 0.99, 1.04), 1.05, 1.06, 0.2),
         accent=lambda im: rim_accent(im, (190, 160, 240), 190, 3, 16, 40, -30, 0.28, 11))
st.layer("row", 0.68, row, mats, emissive=emis, seed=6, emi_gain=1.2, post=lambda im: tone(im, (0.98, 1.0, 1.04), 1.06, 1.06, 0.1),
         accent=lambda im: rim_accent(im, (200, 170, 250), 170, 3, 16, 40, -25, 0.28, 13))
flame_sheet(os.path.join(st.out, "anim_candle.png"), 48, 82, 8, core=(255, 250, 220), mid=(255, 190, 90), outer=(220, 100, 40), seed=9, width=0.62, lean=0.1)
st.anim("candle", "anim_candle.png", 8, 8, 1, 10)
for s in (-1, 1):
    for k in range(6):
        st.emitter("candle", 0.34, (s * (17 + k * 0.9), 1.9 + (k % 3) * 0.15 + 0.42, -22 + (k % 2) * 0.5), 0.8, after="mid")
    for k in range(5):
        st.emitter("candle", 0.68, (s * (14 + k * 0.7), 0.5 + (k % 2) * 0.2 + 0.42, zf - 6 - (k % 3)), 1.1, after="row")
mist_sheet(os.path.join(st.out, "anim_mist.png"), color=(70, 80, 120), seed=23, density=0.5, band=(0.7, 0.4))
st.anim("mist", "anim_mist.png", 6, 3, 2, 3)
st.overlay("mist", "mist", 0.3, "alpha", 0.5, y=0)

fg = [mk(lathe((s * 10.6, 5.0), [(1.9, -1), (1.9, 1.0), (1.4, 1.4), (1.35, 30), (1.7, 31)], 16), "chapel_stone") for s in (-1, 1)]


def fg_vec(V, c):
    rng = np.random.default_rng(2)
    for k in range(70):                                       # water drips down the foreground columns
        x = rng.choice([rng.uniform(0, 340), rng.uniform(c["w"] - 340, c["w"])])
        y = rng.uniform(0, 700)
        V.line([(x, y), (x + 1, y + rng.uniform(26, 90))], (170, 190, 240, 120), 1.8)


st.foreground(meshes=fg, mats=mats, vec=fg_vec, seed=7, post=lambda im: tone(im, (0.7, 0.72, 0.84), 1.0, 1.05, 0.0))
st.particles(kind="rain", count=190, colors=[[170, 190, 235]], speed=[560, 760], size=[1.0, 1.6], sway=0)
st.particles(kind="mote", count=24, colors=[[255, 200, 130]], speed=[6, 14], size=[1, 2], sway=16)
st.finish(label="RAIN CHAPEL OF THE BLACK LOTUS", accent=[190, 160, 250], shadow=[4, 4, 10], music_hint="obsidian_moonrise")
