"""
Stage 5 - SKYFALL AGORA (concept/stages.zip sheet-05: ruined white-marble agora above a cloud sea, floating islands with
waterfalls, a burning shattered island, sun beside a black eclipse).
sky 0.04 (sky, cloud sea, sun, eclipse) | far 0.12 (floating islands, burning island) | floor 1.0 (marble slab) | mid | row | fg
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from stage_kit import *          # noqa: E402,F401
from stage_props import *        # noqa: E402,F401

st = Stage("skyfall_agora", "Skyfall Agora", 5)
st.default_lights = lights((0.4, 0.7, 0.6), (1.04, 0.86, 0.68), (0.6, 0.3, -0.8), (1.0, 0.72, 0.42), (0.28, 0.34, 0.62), (0.42, 0.36, 0.48))
FZ = -34.0
zf = floor_y_to_z(670)
mats, emis = {}, {}
MP = [(150, 150, 158), (196, 196, 200), (228, 226, 220), (246, 244, 238)]
mats["marble"] = M("marble", surface(51, MP, 256, veins=0.8, bump=2), shadow=(0.55, 0.6, 0.85), rim=(1, 0.9, 0.7), rim_s=0.6, rough=0.4)
mats["marble_floor"] = M("marble_floor", surface(52, MP, 256, veins=1.0, bricks=6, bump=2.5), shadow=(0.55, 0.6, 0.85), rim=(1, 0.9, 0.7), rough=0.25,
                         spec=(1, 0.95, 0.85), rim_s=0.3)
mats["moss"] = M("moss", surface(53, [(40, 70, 36), (70, 112, 50), (120, 160, 70)], 256, bump=3), shadow=(0.3, 0.45, 0.5))
mats["islet_rock"] = M("islet_rock", surface(54, [(80, 76, 78), (120, 112, 108), (166, 150, 130)], 256, bump=4), shadow=(0.4, 0.44, 0.62), rim=(1, 0.9, 0.7))
mats["scorched"] = M("scorched", surface(55, [(24, 20, 22), (52, 44, 44), (90, 70, 60)], 256, bump=4, cracks=0.7), shadow=(0.2, 0.18, 0.26), rim=(1, 0.6, 0.3), rim_s=0.9)
mats["gold_trim"] = M("gold_trim", None, base=(0.8, 0.64, 0.3), metal=0.9, rough=0.3)
mats["void"] = M("void", None, base=(0.05, 0.05, 0.08), spec=(0, 0, 0), rim_s=0)
mats["grass"] = M("grass", surface(56, [(40, 90, 40), (84, 140, 56), (150, 190, 80)], 128), shadow=(0.3, 0.5, 0.45))
st.save_textures(mats)


def sky_base(w):
    # v8 Dramatic SMT / Heretic Eclipse-Twilight Sanctuary Sky: deep astral indigo zenith -> burnished amber-violet horizon!
    a = vgrad(w, 768, [(0.0, (10, 18, 56)), (0.28, (24, 46, 114)), (0.56, (68, 86, 152)),
                       (0.78, (156, 118, 146)), (1.0, (218, 158, 118))])
    sx, ex = w * 0.62, w * 0.84
    a = add_glow(a, sx, 148, w * 0.34, 280, (255, 196, 116), 0.58, 1.5)
    a = add_glow(a, ex, 188, w * 0.28, 240, (255, 142, 72), 0.45, 1.6)
    # Dramatic twilight cumulonimbus lit with warm gilded eclipse rims & deep violet-indigo shadows!
    c1_rgb, c1_a = shinkai_clouds(w, 768, 14, y_base=505, height=340, sun_x=sx,
                                  lit=(252, 218, 174), mid=(146, 134, 176), shd=(42, 46, 86),
                                  spread=1.05, rim_boost=0.64, thr=0.48)
    a = a * (1.0 - 0.88 * c1_a[..., None]) + c1_rgb * (0.88 * c1_a[..., None])
    c2_rgb, c2_a = shinkai_clouds(w, 768, 29, y_base=595, height=185, sun_x=sx,
                                  lit=(248, 206, 162), mid=(132, 126, 168), shd=(52, 54, 96),
                                  spread=1.2, rim_boost=0.52, thr=0.46)
    a = a * (1.0 - 0.82 * c2_a[..., None]) + c2_rgb * (0.82 * c2_a[..., None])
    # Radiant sun + dramatic velvety black solar eclipse orb with warm amber-gold corona
    yy, xx = np.mgrid[0:768, 0:w].astype(np.float32)
    d = np.sqrt((xx - ex) ** 2 + (yy - 188) ** 2)
    a += (np.exp(-(((d - 64) / 36) ** 2)) * 0.68)[..., None] * np.array((255, 196, 108), np.float32)
    a += (np.exp(-(((d - 64) / 6.5) ** 2)) * 1.05)[..., None] * np.array((255, 242, 206), np.float32)
    disc = np.clip((63.0 - d) / 1.8, 0, 1)[..., None]
    a = a * (1.0 - disc) + np.array((12, 11, 20), np.float32) * disc
    a = add_glow(a, sx, 148, 72, 72, (255, 248, 220), 0.78, 2.2)
    a = add_glow(a, sx, 148, 22, 22, (255, 255, 245), 0.85, 2.6)
    return to_rgba(a)


def sky_vec(V, c):
    ex, ey = c["w"] * 0.84, 188
    for k in range(28):                                    # soft golden eclipse corona petals
        t = k / 28 * 6.283
        l = 52 + 38 * abs(math.sin(k * 2.3))
        a0, a1 = t - 0.045, t + 0.045
        V.poly([(ex + math.cos(a0) * 63, ey + math.sin(a0) * 63), (ex + math.cos(t) * (63 + l), ey + math.sin(t) * (63 + l)),
                (ex + math.cos(a1) * 63, ey + math.sin(a1) * 63)], (255, 212, 132, 62))


st.layer("sky", 0.04, base=sky_base, vec=sky_vec, vec_bloom=0.32, opaque=True, seed=2,
         post=lambda im: tone(im, (0.98, 0.99, 1.01), 1.10, 1.05, 0.16, (20, 42, 92)))

far = []
isl = [(-36, 22, -92, 1.9, 1), (34, 14, -86, 1.7, 2), (-8, 30, -110, 1.5, 3)]
for (x, y, z, s, sd) in isl:
    far += place(p_islet(7.0, 8.0, "islet_rock", sd, 8), x, y, z, s)
    for k in range(4):
        far += place(p_column(5.5, 0.4, "marble", broken=0.0 if k % 3 else 0.4), x + (k - 1.5) * 2.6 * s * 0.5, y + 0.1, z, s * 0.9)
    far += place(p_entablature(7.0, "marble", 1.1), x - 1.0 * s, y + 5.2 * s * 0.9, z, s * 0.5)
    far += [mk(ellipsoid((x + 4 * s, y + 0.3, z + 2), (2.4 * s, 0.7 * s, 1.6 * s), 12, 6), "moss")]
bx, by, bz = 6, 40, -118
far += place(p_islet(9.0, 10.0, "scorched", 9, 9), bx, by, bz, 1.8)
far += p_rubble(16, (bx - 10, bx + 10, bz - 3, bz + 3), 7, "scorched", (0.5, 1.4), y=by + 0.6)
for k in range(5):
    far += place(p_column(6.0, 0.5, "scorched", broken=0.3 + 0.1 * k), bx + (k - 2) * 4, by + 0.4, bz, 1.1)


def far_vec(V, c):
    px = c["px"]
    for (x, y, z, s, sd) in isl[:2]:
        for k in range(3):                                  # waterfalls: vector streaks pouring off the island rim
            top = px((x + (k - 1) * 5.2 * s, y - 0.5, z + 3))
            bot = (top[0] + 6, top[1] + 330)
            pts = [(top[0] + (bot[0] - top[0]) * f + math.sin(f * 9 + k) * 2, top[1] + (bot[1] - top[1]) * f) for f in np.linspace(0, 1, 14)]
            V.taper(pts, 15, 8, (255, 255, 255, 60))
            V.taper(pts, 7, 3, (240, 250, 255, 210))
    sm = px((bx, by + 4, bz))                                # smoke plume from the burning island
    for k in range(6):
        pts = [(sm[0] + math.sin(f * 4 + k) * 26 * f + k * 14 - 36, sm[1] - f * 190) for f in np.linspace(0, 1, 12)]
        V.taper(pts, 10, 46, (38, 34, 40, 90))


st.layer("far", 0.12, far, mats, vec=far_vec, seed=3,
         post=lambda im: tone(depth_haze(im, (190, 214, 240), 0, 520, 0.28), (1.0, 1.0, 1.0), 1.06, 1.04, 0.1, (30, 50, 100)),
         accent=lambda im: rim_accent(im, (255, 236, 190), 200, 3, 16, 40, -35, 0.3, 9))
flame_sheet(os.path.join(st.out, "anim_flames.png"), 96, 170, 8, core=(255, 244, 190), mid=(255, 140, 40), outer=(190, 50, 20), seed=6, width=0.85)
st.anim("flames", "anim_flames.png", 8, 8, 1, 12)
for dx in (-9, -3, 4, 10):
    st.emitter("flames", 0.12, (bx + dx, by + 2.5, bz), 0.5, after="far")
shaft_sheet(os.path.join(st.out, "anim_shafts.png"), color=(255, 240, 200), x0=0.7, seed=6)
st.anim("shafts", "anim_shafts.png", 6, 3, 2, 3)
st.overlay("shafts", "shafts", 0.2, "add", 0.5, y=0)

mid, row = [], []
for s in (-1, 1):
    for k in range(5 if s < 0 else 3):
        mid += place(p_column(12.0, 0.85, "marble", broken=0.0 if k % 3 != 2 else 0.35), s * (12 + k * 5.4), 0, -27)
    mid += place(p_entablature(24.0 if s < 0 else 12.0, "marble", 1.6), s * (19 if s < 0 else 17), 11.6, -27)
    mid += place(p_steps(14.0, 5, 0.3, 0.9, "marble"), s * 20, 0, -22, 1.0)
    mid += [mk(ellipsoid((s * 30, 0.2, -23), (3.0, 0.7, 2.0), 12, 6), "moss")]
mid += place(p_sage("marble", "gold_trim", "marble"), -19, 0.5, -22, 1.9)
mid += place(p_drum(3.4, 0.8, "marble"), 18, 0.8, -20, 1.0, 0.3)
mid += place(p_drum(3.0, 0.8, "marble"), 24, 0.8, -23, 1.0, -0.5)
for s in (-1, 1):
    row += place(p_column(7.5, 0.7, "marble", broken=0.5), s * 11.5, 0, zf - 8)
    row += place(p_drum(2.8, 0.65, "marble"), s * 6.5, 0.65, zf - 10, 1.0, 0.4 * s)
    row += p_rubble(8, (s * 8, s * 15, zf - 12, zf - 5), 3 + int(s), "marble", (0.15, 0.45))
for k in range(16):
    x = -16 + k * 2.1 + math.sin(k * 3.1)
    row += [mk(ellipsoid((x, 0.12, zf - 8 - (k % 4) * 1.2), (0.7, 0.28, 0.6), 8, 5), "grass")]
fl = floor_plane(-80, 80, FZ, 16, 0.07, "marble_floor")
fl += [mk(box(0, 0.05, zf - 2, 70, 0.1, 0.18), "gold_trim")]


def floor_vec(V, c):
    y0 = int(sc.proj((0, 0, FZ), c["w"])[1])
    for k in range(9):                                      # inlaid gold line work: perspective guide lines on marble floor
        x = 160 + k * (c["w"] - 320) / 8
        V.line([(c["w"] / 2 + (x - c["w"] / 2) * 0.35, y0 + 6), (x, 764)], (230, 196, 112, 75), 1.6)


floor_layer(st, fl, mats, FZ, (108, 106, 138), (156, 144, 152), vec=floor_vec, refl_meshes=row, refl_kw=dict(strength=(0.24, 0.08), ripple=1.2),
            post=lambda im: tone(im, (0.94, 0.88, 0.96), 1.12, 1.08, 0.26, (22, 24, 58)))
st.layer("mid", 0.34, mid, mats, seed=5, post=lambda im: tone(ground_haze(im, (220, 232, 248), 0.22, 470, 560), (1, 1, 1), 1.05, 1.04, 0.1),
         accent=lambda im: rim_accent(im, (255, 238, 196), 190, 3, 16, 40, -30, 0.3, 11))
st.layer("row", 0.68, row, mats, seed=6, post=lambda im: tone(im, (1, 1, 1), 1.06, 1.05, 0.08),
         accent=lambda im: rim_accent(im, (255, 240, 200), 170, 3, 16, 40, -25, 0.3, 13))
mist_sheet(os.path.join(st.out, "anim_clouds.png"), color=(244, 248, 255), seed=13, density=0.7, band=(0.88, 0.3))
st.anim("clouds", "anim_clouds.png", 6, 3, 2, 3)
st.overlay("clouds", "clouds", 0.5, "alpha", 0.6, y=0)

fg = []
for s in (-1, 1):
    fg += place(p_column(34.0, 1.5, "marble", broken=0.0), s * 10.8, -1.0, 4)


def fg_vec(V, c):
    rng = np.random.default_rng(4)
    for k in range(18):                                     # drifting cloud wisps in the foreground (vector ellipses)
        x, y = rng.uniform(0, c["w"]), rng.uniform(690, 760)
        for j in range(4):
            rx, ry = rng.uniform(60, 150), rng.uniform(14, 30)
            V.poly([(x + j * 40 + math.cos(t) * rx, y + math.sin(t) * ry) for t in np.linspace(0, 6.283, 20)], (255, 255, 255, 50))


st.foreground(meshes=fg, mats=mats, vec=fg_vec, seed=7, post=lambda im: tone(im, (0.86, 0.88, 0.94), 1.0, 1.04, 0.0))
st.particles(kind="mote", count=44, colors=[[255, 250, 230], [255, 236, 190]], speed=[6, 18], size=[1, 2.4], sway=26)
st.particles(kind="ash", count=18, colors=[[70, 60, 66]], speed=[10, 24], size=[1, 2.2], sway=20)
st.finish(label="SKYFALL AGORA", accent=[255, 236, 170], shadow=[20, 30, 60], music_hint="jade_serpent")
