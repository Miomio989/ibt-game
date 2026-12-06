"""
Stage 6 - LANTERN BAZAAR OF THE BROKEN MOON (concept/stages.zip sheet-06: cliff-hung night market, rope bridges over a
misty chasm, paper lanterns, prayer-flag bunting, cracked moon).
sky 0.04 (night, cracked moon) | far 0.12 (cliffs, far stalls, bridge) | floor 1.0 (plank deck) | mid | row | fg
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from stage_kit import *          # noqa: E402,F401
from stage_props import *        # noqa: E402,F401

st = Stage("lantern_chasm_bazaar", "Lantern Bazaar of the Broken Moon", 6)
st.default_lights = lights((-0.3, 0.4, 0.8), (0.55, 0.64, 0.86), (0.3, 0.3, -0.9), (0.5, 0.65, 0.95), (0.14, 0.18, 0.30), (0.62, 0.34, 0.14))
FZ = -26.0
zf = floor_y_to_z(670)
mats, emis = {}, {}
mats["wood_dark"] = M("wood_dark", surface(61, [(24, 16, 12), (56, 36, 24), (96, 64, 40)], 256, stripes=6, bump=3), shadow=(0.25, 0.22, 0.34), rim=(1, 0.6, 0.3), rim_s=0.7)
mats["plank_wood"] = M("plank_wood", surface(62, [(40, 28, 20), (86, 60, 40), (130, 96, 62)], 256, stripes=10, bump=3), shadow=(0.3, 0.26, 0.36), rim=(1, 0.6, 0.3), rim_s=0.5)
mats["roof_tile"] = M("roof_tile", surface(63, [(30, 26, 30), (62, 52, 56), (100, 80, 76)], 256, bricks=12, bump=3), shadow=(0.24, 0.22, 0.34), rim=(0.6, 0.7, 1.0), rim_s=0.8)
mats["awning_red"] = M("awning_red", surface(64, [(90, 16, 18), (150, 30, 28), (200, 70, 50)], 256, stripes=10, bump=2), shadow=(0.4, 0.2, 0.3), rim=(1, 0.5, 0.3))
mats["lantern"] = E("lantern", (1.0, 0.62, 0.22))
emis["lantern"] = (None, (1.0, 0.62, 0.22))
mats["rope"] = M("rope", None, base=(0.45, 0.36, 0.26), shadow=(0.2, 0.18, 0.26))
mats["cliff_rock"] = M("cliff_rock", surface(65, [(26, 32, 42), (52, 62, 76), (92, 100, 110)], 256, bump=4), shadow=(0.22, 0.26, 0.42), rim=(0.6, 0.75, 1.0), rim_s=0.9)
mats["iron"] = M("iron", None, base=(0.18, 0.18, 0.22), metal=0.7, rough=0.4)
st.save_textures(mats)
FLAGS = [(190, 50, 50, 235), (230, 190, 70, 235), (60, 110, 170, 235), (230, 230, 220, 235), (60, 140, 90, 235)]


def sky_base(w):
    # Makoto Shinkai crystal indigo night sky + misty chasm glow + luminous shattered moon
    a = vgrad(w, 768, [(0.0, (6, 10, 26)), (0.34, (18, 30, 62)), (0.66, (44, 62, 92)), (1.0, (30, 38, 56))])
    mx, my, mr = w * 0.5, 172, 104
    # Crisp subtle night starfield in upper sky
    rng = np.random.default_rng(66)
    for _ in range(110):
        sx = int(rng.uniform(0, w))
        sy = int(rng.uniform(8, 340))
        br = rng.uniform(130, 235)
        a[max(0, sy - 1):sy + 2, max(0, sx - 1):sx + 2] += np.array((br * 0.85, br * 0.92, br), np.float32) * 0.35
        a[sy, sx] = np.clip(a[sy, sx] + np.array((br * 0.9, br * 0.95, br), np.float32), 0, 255)
    a = add_glow(a, mx, my, 420, 380, (124, 194, 246), 0.78, 1.48)
    a = add_glow(a, w * 0.5, 650, w * 0.55, 220, (255, 134, 48), 0.34, 1.8)
    # Sculpted moonlit night clouds framing the lower chasm smoothly
    crgb, ca = shinkai_clouds(w, 768, 18, y_base=465, height=235, sun_x=mx,
                              lit=(165, 198, 224), mid=(82, 112, 140), shd=(26, 40, 62),
                              puffs=22, spread=1.35, rim_boost=0.4)
    a = a * (1.0 - 0.68 * ca[..., None]) + crgb * (0.68 * ca[..., None])
    yy, xx = np.mgrid[0:768, 0:w].astype(np.float32)
    d = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
    n = ndi.gaussian_filter(fbm(768, w, 4, 21, base=75, tile=False), 2.5)
    moon = np.array((236, 244, 252), np.float32) * (0.80 + 0.24 * n[..., None]) * (1.0 - 0.16 * np.clip(d / mr, 0, 1)[..., None])
    disc = np.clip((mr - d) / 1.8, 0, 1)[..., None]
    a = a * (1.0 - disc) + moon * disc
    # Crisp luminous moon rim halo
    a += np.exp(-(((d - mr) / 8.0) ** 2))[..., None] * np.array((190, 226, 255), np.float32) * 0.42
    return to_rgba(a)


def sky_vec(V, c):
    rng = np.random.default_rng(8)
    cx, cy, r = c["w"] * 0.5, 175, 104
    for i in range(11):                                    # fracture network of the broken moon (branching random walks)
        ang = rng.uniform(0, 6.283)
        x, y = cx + math.cos(ang) * r * 0.15, cy + math.sin(ang) * r * 0.15
        pts = [(x, y)]
        for s in range(15):
            ang += rng.normal(0, 0.4)
            x += math.cos(ang) * r / 9
            y += math.sin(ang) * r / 9
            if math.hypot(x - cx, y - cy) > r * 0.96:
                break
            pts.append((x, y))
            if s in (3, 8) and rng.random() < 0.7:
                bp = [(x, y)]
                a2 = ang + rng.choice([-1, 1]) * 0.8
                bx, by = x, y
                for t in range(5):
                    a2 += rng.normal(0, 0.4)
                    bx += math.cos(a2) * r / 14
                    by += math.sin(a2) * r / 14
                    if math.hypot(bx - cx, by - cy) > r * 0.96:
                        break
                    bp.append((bx, by))
                V.line(bp, (36, 46, 60, 230), 2)
        V.line(pts, (170, 200, 225, 110), 6)
        V.line(pts, (34, 44, 58, 240), 3)


st.layer("sky", 0.04, base=sky_base, vec=sky_vec, vec_bloom=0.22, opaque=True, seed=2,
         post=lambda im: tone(im, (0.97, 1.0, 1.05), 1.06, 1.04, 0.24, (6, 10, 18)))

far = []
for s in (-1, 1):
    far += p_crag((s * 40, 10, -72), (15, 32, 11), 11 + int(s), "cliff_rock", 0.8, 0.3)
    far += [mk(box(s * 32, 13.5, -62, 12, 0.5, 6), "plank_wood")]
    for k in range(3):
        far += place(p_stall(3.2, 2.4, 2.6, "wood_dark", "roof_tile", "awning_red", "lantern"), s * (28 + k * 4.2), 13.8, -62, 1.5, flip=(s > 0))
    far += p_crag((s * 20, -6, -66), (8, 22, 7), 21 + int(s), "cliff_rock", 0.7, 0.3)
far += p_rope_bridge(-26, 26, 12.5, 12.5, -84, 2.0, 4.0, 30, "plank_wood", "rope")


def far_vec(V, c):
    px = c["px"]
    bunting(V, px((-34, 20, -62)), px((34, 22, -66)), 70, FLAGS, 22, 22)
    bunting(V, px((-34, 17, -62)), px((34, 18, -66)), 50, FLAGS, 18, 18)
    rng = np.random.default_rng(3)
    for k in range(60):                                      # warm lantern glints scattered over the cliff faces
        sx = -1 if k % 2 else 1
        p = px((sx * rng.uniform(18, 46), rng.uniform(4, 26), -62))
        for r_, a_ in ((9, 36), (4.5, 90), (2.2, 240)):
            V.poly([(p[0] + math.cos(t) * r_, p[1] + math.sin(t) * r_) for t in np.linspace(0, 6.283, 12)], (255, 170, 80, a_))


st.layer("far", 0.12, far, mats, emissive=emis, vec=far_vec, vec_bloom=0.28, seed=3, emi_gain=1.25,
         post=lambda im: tone(depth_haze(ground_haze(im, (105, 136, 156), 0.42, 440, 540), (65, 88, 110), 0, 520, 0.22), (0.97, 1.0, 1.04), 1.06, 1.05, 0.22, (6, 10, 18)),
         accent=lambda im: rim_accent(im, (165, 208, 245), 170, 3, 16, 40, -35, 0.30, 9))

mid, row = [], []
for s in (-1, 1):
    mid += p_crag((s * 31, 2, -20), (9, 9, 7), 31 + int(s), "cliff_rock", 0.7, 0.3)
    mid += [mk(box(s * 24, 5.4, -20, 11, 0.4, 6.4), "plank_wood")]
    for lx in (-3.5, 0, 3.5):
        mid += [mk(cyl(s * 24 + lx, -6, 5.2, -20 + (1 if lx == 0 else -1.2), 0.18, 0.2, 8), "wood_dark")]
    for k, off in enumerate((-2.6, 2.6)):
        mid += place(p_stall(3.2, 2.4, 2.6, "wood_dark", "roof_tile", "awning_red", "lantern"), s * 24 + off, 5.6, -20, 1.25, flip=(s > 0))
    mid += place(p_umbrella(1.2, 1.9, "awning_red", "wood_dark"), s * 18.5, 5.6, -19, 1.1)
    mid += place(p_lantern(0.4), s * 20, 12.5, -18)
mid += p_rope_bridge(-20, 20, 9.0, 9.0, -34, 1.6, 2.4, 28, "plank_wood", "rope")
for s in (-1, 1):
    row += place(p_stall(3.2, 2.4, 2.6, "wood_dark", "roof_tile", "awning_red", "lantern"), s * 12.5, 0, zf - 10, 1.5, flip=(s > 0))
    row += place(p_umbrella(1.3, 2.0, "awning_red", "wood_dark"), s * 7.2, 0, zf - 9, 1.2)
    row += [mk(cyl(s * 16.5, 0, 6.2, zf - 8, 0.12, 0.1, 8), "wood_dark")] + place(p_lantern(0.45), s * 16.5, 5.9, zf - 8)
    row += [mk(cyl(s * 4.5, 0, 0.9, zf - 12, 0.5, 0.55, 12), "wood_dark")]
fl = floor_plane(-80, 80, FZ, 16, 0.3, "plank_wood")
for x in np.arange(-24, 25, 6):
    fl += [mk(cyl(x, 0, 1.3, FZ + 0.6, 0.12, 0.1, 6), "wood_dark")]
fl += [mk(tube([(x, 1.1, FZ + 0.6) for x in np.linspace(-24, 24, 12)], 0.04, 6, 0.5), "rope")]


def floor_vec(V, c):
    y0 = int(sc.proj((0, 0, FZ), c["w"])[1])
    for k in range(14):                                       # perspective wooden deck plank seams
        t = (k / 13.0) ** 1.35
        y = y0 + 6 + t * (762 - y0)
        V.line([(0, y), (c["w"], y)], (18, 12, 9, 75), 1.4 + t * 1.2)


floor_layer(st, fl, mats, FZ, (70, 82, 94), (44, 36, 30), vec=floor_vec, refl_meshes=None, emissive=emis,
            post=lambda im: tone(im, (1.06, 0.96, 0.90), 1.12, 1.10, 0.34, (14, 10, 18)),
            lights_=lights((-0.3, 0.5, 0.8), (0.62, 0.62, 0.8), (0.3, 0.3, -0.9), (0.5, 0.65, 0.95), (0.16, 0.2, 0.3), (0.78, 0.42, 0.16)))
st.layer("mid", 0.34, mid, mats, emissive=emis, seed=5, emi_gain=1.2,
         post=lambda im: tone(ground_haze(im, (100, 124, 140), 0.25, 470, 560), (0.98, 1.0, 1.03), 1.05, 1.05, 0.15),
         accent=lambda im: rim_accent(im, (255, 190, 120), 190, 3, 16, 40, -30, 0.3, 11))
st.layer("row", 0.68, row, mats, emissive=emis, seed=6, emi_gain=1.25, post=lambda im: tone(im, (1, 0.99, 0.98), 1.06, 1.06, 0.08),
         accent=lambda im: rim_accent(im, (255, 196, 130), 170, 3, 16, 40, -25, 0.3, 13))
mist_sheet(os.path.join(st.out, "anim_fog.png"), color=(96, 120, 140), seed=19, density=0.6, band=(0.55, 0.4))
st.anim("fog", "anim_fog.png", 6, 3, 2, 3)
st.overlay("fog", "fog", 0.25, "alpha", 0.55, y=0)

fg = [mk(cyl(s * 10.4, -1, 30, 5, 0.5, 0.45, 10), "wood_dark") for s in (-1, 1)]
for s in (-1, 1):
    fg += [mk(box(s * 10.4, 9.0, 5, 1.8, 0.4, 1.8), "wood_dark")]
    fg += place(p_lantern(0.55), s * 9.2, 7.8, 5.4)


def fg_vec(V, c):
    px = c["px"]
    bunting(V, px((-10.4, 12.5, 5)), px((10.4, 13.5, 5)), 90, FLAGS, 20, 34, w=4)
    bunting(V, px((-10.4, 9.0, 5)), px((10.4, 9.6, 5)), 60, FLAGS[::-1], 16, 30, w=4)
    for k in range(8):
        f = (k + 0.5) / 8
        x = px((-10.4, 0, 5))[0] * (1 - f) + px((10.4, 0, 5))[0] * f
        y = px((-10.4, 12.5, 5))[1] * (1 - f) + px((10.4, 13.5, 5))[1] * f + 90 * 4 * f * (1 - f) + 6
        for r_, a_ in ((26, 40), (15, 110), (8, 255)):
            V.poly([(x + math.cos(t) * r_, y + 14 + math.sin(t) * r_ * 1.2) for t in np.linspace(0, 6.283, 14)], (255, 150, 60, a_))


st.foreground(meshes=fg, mats=mats, emissive=emis, vec=fg_vec, seed=7, post=lambda im: tone(im, (0.78, 0.8, 0.88), 1.0, 1.05, 0.0))
st.particles(kind="mote", count=50, colors=[[255, 196, 120], [255, 160, 90]], speed=[8, 24], size=[1, 2.6], sway=26)
st.particles(kind="firefly", count=18, colors=[[255, 190, 110]], speed=[6, 14], size=[1.6, 3.2], sway=30)
st.finish(label="LANTERN BAZAAR OF THE BROKEN MOON", accent=[255, 176, 100], shadow=[6, 10, 18], music_hint="black_lotus")
