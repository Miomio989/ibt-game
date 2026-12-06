"""
Stage 8 - THRONE HALL OF JADE CHAINS (concept/stages.zip sheet-08: vaulted hall of jade pillars, robed sage statues,
hanging chains with braziers, green spirit-fire, red carpet to a skull throne, black mirror floor).
sky 0.04 (vault) | far 0.12 (throne dais, pillars, hanging braziers) | floor 1.0 (black marble + carpet) | mid | row | fg
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from stage_kit import *          # noqa: E402,F401
from stage_props import *        # noqa: E402,F401

st = Stage("jade_chain_throne", "Throne Hall of Jade Chains", 8)
st.default_lights = lights((0.0, 0.5, 0.85), (0.50, 0.62, 0.56), (0.0, 0.3, -0.9), (0.45, 1.0, 0.6), (0.06, 0.12, 0.10), (0.42, 0.14, 0.10))
FZ = -34.0
zf = floor_y_to_z(670)
mats, emis = {}, {}
mats["jade"] = M("jade", surface(81, [(12, 48, 34), (26, 92, 62), (70, 150, 100), (130, 200, 150)], 256, veins=0.7, bump=2.5), rough=0.2, metal=0.1,
                 shadow=(0.12, 0.28, 0.24), rim=(0.5, 1.0, 0.7), rim_s=1.0, spec=(0.8, 1, 0.9))
mats["sage_stone"] = M("sage_stone", surface(82, [(60, 64, 56), (110, 114, 100), (156, 158, 138)], 256, bump=3), shadow=(0.2, 0.28, 0.26), rim=(0.5, 1, 0.65), rim_s=0.9)
mats["throne_stone"] = M("throne_stone", surface(83, [(16, 18, 22), (36, 39, 44), (66, 68, 74)], 256, bricks=10, bump=2.2), shadow=(0.12, 0.18, 0.18), rim=(0.95, 0.35, 0.25), rim_s=0.85)
mats["bone"] = M("bone", surface(84, [(120, 116, 100), (180, 174, 150), (228, 220, 190)], 128, bump=2), shadow=(0.3, 0.3, 0.3), rim=(0.6, 1, 0.7))
mats["carpet_red"] = M("carpet_red", surface(85, [(70, 10, 16), (120, 22, 28), (160, 40, 40)], 256, stripes=14, bump=2), shadow=(0.3, 0.1, 0.16), rim=(1, 0.4, 0.3), rim_s=0.5)
mats["gold_trim"] = M("gold_trim", None, base=(0.7, 0.55, 0.25), metal=0.9, rough=0.3, rim=(0.8, 1, 0.6), rim_s=0.9)
mats["void"] = M("void", None, base=(0.005, 0.01, 0.01), spec=(0, 0, 0), rim_s=0)
mats["iron"] = M("iron", None, base=(0.2, 0.22, 0.2), metal=0.8, rough=0.35, rim=(0.5, 1, 0.6), rim_s=1.0)
mats["marble_black"] = M("marble_black", surface(86, [(10, 12, 14), (20, 24, 26), (44, 50, 50)], 256, veins=0.8, bricks=6, bump=2), rough=0.08, spec=(0.8, 1, 0.9),
                         shadow=(0.1, 0.16, 0.14), rim=(0.5, 1, 0.7), rim_s=0.5)
st.save_textures(mats)


def sky_base(w):
    a = vgrad(w, 768, [(0, (3, 8, 7)), (0.55, (12, 28, 24)), (1, (26, 48, 40))])
    a = add_glow(a, w * 0.5, 380, w * 0.3, 260, (40, 120, 80), 0.45, 1.5)
    img = to_rgba(a)
    d = ImageDraw.Draw(img)
    for k in range(-4, 5):                                    # pointed vault arches receding into the dark
        cx = w / 2 + k * 300
        for sc_, col in ((1.0, (22, 44, 36)), (0.8, (30, 58, 46))):
            L = [(cx - 160 * sc_ + 160 * sc_ * t, 700 - 520 * sc_ * (1 - (1 - t) ** 2.0)) for t in np.linspace(0, 1, 24)]
            d.line(L + [(2 * cx - x, y) for (x, y) in L[::-1]], fill=col + (255,), width=9)
    return img


st.layer("sky", 0.04, base=sky_base, opaque=True, seed=2,
         post=lambda im: tone(im, (0.95, 1.03, 0.99), 1.06, 1.05, 0.28, (2, 6, 4)))

far = floor_plane(-150, 150, -80, FZ - 0.01, 0.1, "marble_black")
far += [mk(box(0, 30, -62, 150, 60, 1.6), "throne_stone")]
far += place(p_skull_throne("throne_stone", "bone", "void", "carpet_red", "gold_trim"), 0, 0, -52, 2.3)
far += [mk(box(0, 0.03, (-50 + FZ) / 2, 7.6, 0.06, abs(-50 - FZ)), "carpet_red")]
for s in (-1, 1):
    for k, px_ in enumerate((13, 22, 31, 40)):
        far += place(p_column(30.0, 1.0, "jade"), s * px_, 0, -44 - k * 0.4)
        far += [mk(box(s * px_, 12.0, -44 - k * 0.4, 2.6, 0.5, 2.6), "gold_trim")]
    for k, x in enumerate((17, 27, 36)):
        far += p_chain(s * x, 62, 26, -47, 0.16, "iron")
        far += place(p_brazier(1.1, 1.8, "iron"), s * x, 24.4, -47)


def far_vec(V, c):
    px = c["px"]
    cx, cy = px((0, 14.5, -54))
    for k in range(18):                                       # red embroidered banner trim + sigil glow behind the throne
        t = k / 18 * 6.283
        V.line([(cx + math.cos(t) * 150, cy + math.sin(t) * 150), (cx + math.cos(t) * 190, cy + math.sin(t) * 190)], (210, 40, 40, 80), 3)
    ring = [(cx + math.cos(a) * 150, cy + math.sin(a) * 150) for a in np.linspace(0, 6.283, 70)]
    V.line(ring + ring[:1], (230, 60, 50, 90), 2.5)
    for sgn in (-1, 1):                                       # gold rune ladders on the jade shafts (vector inlay)
        for k, x in enumerate((13, 22, 31, 40)):
            for y in np.arange(2, 28, 2.2):
                a_ = px((sgn * x - 0.5, y, -43.2 - k * 0.4))
                b_ = px((sgn * x + 0.5, y, -43.2 - k * 0.4))
                V.line([a_, b_], (230, 200, 110, 140), 1.8)


st.layer("far", 0.12, far, mats, emissive=emis, vec=far_vec, vec_bloom=0.40, seed=3,
         post=lambda im: tone(ground_haze(im, (28, 92, 72), 0.26, 440, 540), (0.97, 1.03, 0.99), 1.08, 1.06, 0.26, (2, 6, 4)),
         accent=lambda im: rim_accent(im, (130, 242, 172), 170, 3, 16, 40, -35, 0.30, 9))
flame_sheet(os.path.join(st.out, "anim_flame_green.png"), 96, 170, 8, core=(230, 255, 210), mid=(90, 255, 130), outer=(10, 130, 70), seed=8, width=0.8, lean=0.22)
st.anim("flame_green", "anim_flame_green.png", 8, 8, 1, 12)
for s in (-1, 1):
    for x in (17, 27, 36):
        st.emitter("flame_green", 0.12, (s * x, 26.2, -47), 0.55, after="far")

mid, row = [], []
for s in (-1, 1):
    for px_ in (15, 24):
        mid += place(p_column(28.0, 1.2, "jade"), s * px_, 0, -27)
        mid += [mk(box(s * px_, 3.0, -27, 3.0, 0.5, 3.0), "gold_trim"), mk(box(s * px_, 12.0, -27, 3.0, 0.5, 3.0), "gold_trim")]
    mid += place(p_sage("sage_stone", "gold_trim", "sage_stone"), s * 19.5, 0, -22, 1.9, flip=False)
    mid += [mk(box(s * 8.5, 0.7, -21, 1.8, 1.4, 1.8), "throne_stone")] + place(p_brazier(0.8, 1.2, "iron"), s * 8.5, 1.4, -21)
    st.emitter("flame_green", 0.34, (s * 8.5, 2.3, -21), 0.75, after="mid")
for s in (-1, 1):
    row += place(p_sage("sage_stone", "gold_trim", "sage_stone"), s * 13.5, 0, zf - 9, 1.8)
    row += [mk(box(s * 7.0, 0.5, zf - 7, 1.4, 1.0, 1.4), "throne_stone")] + place(p_brazier(0.7, 1.0, "iron"), s * 7.0, 1.0, zf - 7)
    row += p_chain(s * 17.5, 40, 6, zf - 10, 0.13, "iron")
    st.emitter("flame_green", 0.68, (s * 7.0, 1.9, zf - 7), 1.0, after="row")
fl = floor_plane(-80, 80, FZ, 16, 0.08, "marble_black")
cz0, cz1 = FZ, zf + 8
fl += [mk(box(0, 0.04, (cz0 + cz1) / 2, 7.4, 0.08, cz1 - cz0), "carpet_red")]
for s in (-1, 1):
    fl += [mk(box(s * 3.85, 0.07, (cz0 + cz1) / 2, 0.22, 0.1, cz1 - cz0), "gold_trim")]


def floor_vec(V, c):
    rng = np.random.default_rng(5)
    y0 = int(sc.proj((0, 0, FZ), c["w"])[1])
    # Soft glossy emerald spirit-fire reflection pools under the left & right brazier rows
    for sgn in (-1, 1):
        for bx_off, by_t, rx, ry in [(260, 0.14, 95, 22), (430, 0.32, 130, 32), (560, 0.56, 155, 40)]:
            cx = c["w"] / 2 + sgn * bx_off
            cy = y0 + by_t * (760 - y0)
            for sc_r, al in [(1.35, 18), (0.85, 30), (0.45, 42)]:
                ring = [(cx + math.cos(t) * rx * sc_r, cy + math.sin(t) * ry * sc_r) for t in np.linspace(0, 6.283, 28)]
                V.poly(ring, (85, 255, 155, al))


floor_layer(st, fl, mats, FZ, (20, 32, 30), (6, 10, 10), refl_meshes=row + mid, refl_kw=dict(strength=(0.55, 0.22), ripple=1.2), vec=floor_vec,
            post=lambda im: tone(im, (0.97, 1.02, 0.99), 1.06, 1.08, 0.32, (2, 6, 4)))
st.layer("mid", 0.34, mid, mats, seed=5, post=lambda im: tone(ground_haze(im, (30, 90, 70), 0.2, 470, 560), (0.97, 1.02, 0.99), 1.05, 1.06, 0.2),
         accent=lambda im: rim_accent(im, (130, 235, 170), 190, 3, 16, 40, -30, 0.26, 11))
st.layer("row", 0.68, row, mats, seed=6, post=lambda im: tone(im, (0.98, 1.03, 1.0), 1.06, 1.06, 0.1),
         accent=lambda im: rim_accent(im, (140, 240, 180), 170, 3, 16, 40, -25, 0.26, 13))
mist_sheet(os.path.join(st.out, "anim_mist.png"), color=(30, 90, 66), seed=29, density=0.5, band=(0.7, 0.4))
st.anim("mist", "anim_mist.png", 6, 3, 2, 3)
st.overlay("mist", "mist", 0.3, "alpha", 0.5, y=0)

fg = [mk(cyl(s * 10.5, -1, 32, 5, 1.5, 1.4, 16), "jade") for s in (-1, 1)]
fg += [mk(box(s * 10.5, 7.0, 5, 3.4, 0.7, 3.4), "gold_trim") for s in (-1, 1)]
for s in (-1, 1):
    fg += p_chain(s * 8.2, 40, -0.5, 4.2, 0.2, "iron") + p_chain(s * 12.6, 40, 3, 3.6, 0.17, "iron")
st.foreground(meshes=fg, mats=mats, seed=7, post=lambda im: tone(im, (0.72, 0.8, 0.76), 1.0, 1.05, 0.0))
st.particles(kind="ember", count=44, colors=[[120, 255, 160], [80, 230, 130], [200, 255, 200]], speed=[18, 52], size=[1.0, 3.0], sway=22)
st.particles(kind="ash", count=24, colors=[[60, 90, 74]], speed=[8, 20], size=[1, 2], sway=14)
st.finish(label="THRONE HALL OF JADE CHAINS", accent=[110, 240, 160], shadow=[2, 6, 4], music_hint="crimson_sanctum")
