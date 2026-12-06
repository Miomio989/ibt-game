"""
Choreography for Baek Yeon-hwa (Crimson Bell Reaper - heavy sweeping scythe, sultry/languid menace, hip-driven
Taekkyeon / Korean-folk sword-dance flow, Muay-Thai style elbow-and-hip power, Capoeira-like spins) and
Yoon Seol-rin (Obsidian Glaive Arbiter - cold aristocratic precision, Kendo / Naginatajutsu suriashi footwork,
Wing-Chun straight-line economy, fencing lunges, Taekwondo crescent kicks).

Every animation starts from and returns to the character's fighting stance (translated by its root motion), so the
game's state machine can chain anything into anything with a minimal pop.  Feet are authored as contact schedules.
"""
import math

import numpy as np

from motion_core import D2R, R2D
from motion_kit import Anim, Plant, walk_cycle

S = math.sin
C = math.cos


class Ch:
    pass


def make_char(cid, solver):
    ch = Ch()
    ch.id = cid
    ch.yeon = cid in ("baek_yeonhwa", "shin_ahrin", "kwon_yoojin", "jang_soyeon", "heo_jihye", "cha_hyejin")
    ch.dual = cid in ("han_chaeryeon", "shin_ahrin", "kang_yeseul", "song_haeun", "kwon_yoojin", "jo_ayoung", "jang_soyeon", "yoo_eunchae", "heo_jihye", "cha_hyejin")
    ch.lm_base = 0.0 if ch.dual else 1.0
    if cid == "baek_yeonhwa":
        ch.fr, ch.fl = (-0.19, -0.12, -22.0), (0.14, 0.24, -5.0)
        ch.pel = (-0.02, 0.832, 0.05)
        ch.pr, ch.cr, ch.hr = (-24.0, 5.0, 0.0), (-14.0, 8.0, 2.0), (10.0, 4.0, -3.0)
        ch.wh, ch.hl = (-30.0, -66.0, 0.37), (-4.0, -20.0, 0.43)
        ch.roll = 0.0
    elif cid == "yoon_seolrin":
        ch.fr, ch.fl = (-0.17, -0.20, -28.0), (0.13, 0.28, -8.0)
        ch.pel = (-0.02, 0.84, 0.04)
        ch.pr, ch.cr, ch.hr = (-30.0, 3.0, 0.0), (-20.0, 4.0, 0.0), (14.0, 2.0, 0.0)
        ch.wh, ch.hl = (-34.0, -70.0, 0.37), (-10.0, -8.0, 0.45)
        ch.roll = 0.0
    elif cid == "han_chaeryeon":
        ch.fr, ch.fl = (-0.17, -0.18, -24.0), (0.13, 0.26, -6.0)
        ch.pel = (-0.01, 0.818, 0.05)
        ch.pr, ch.cr, ch.hr = (-26.0, 7.0, 0.0), (-16.0, 9.0, 1.0), (12.0, 3.0, -2.0)
        ch.wh, ch.hl = (-20.0, -8.0, 0.42), (16.0, 6.0, 0.38)
        ch.roll = 0.0
    elif cid == "ryu_seolah":
        ch.fr, ch.fl = (-0.20, -0.14, -20.0), (0.15, 0.22, -4.0)
        ch.pel = (-0.02, 0.842, 0.04)
        ch.pr, ch.cr, ch.hr = (-22.0, 3.0, 0.0), (-12.0, 4.0, 1.0), (10.0, 2.0, -1.0)
        ch.wh, ch.hl = (-34.0, -56.0, 0.38), (-6.0, -16.0, 0.42)
        ch.roll = 0.0
    elif cid == "kang_yeseul":
        ch.fr, ch.fl = (-0.16, -0.15, -20.0), (0.14, 0.24, -6.0)
        ch.pel = (-0.01, 0.848, 0.04)
        ch.pr, ch.cr, ch.hr = (-20.0, 2.0, 0.0), (-12.0, 3.0, -1.0), (10.0, 2.0, 2.0)
        ch.wh, ch.hl = (-26.0, -22.0, 0.40), (22.0, 8.0, 0.36)
        ch.roll = 0.0
    elif cid == "seo_jiyeon":
        # Commanding lunar halberdier stance (two-handed wide balance!)
        ch.fr, ch.fl = (-0.19, -0.18, -26.0), (0.15, 0.26, -6.0)
        ch.pel = (-0.02, 0.834, 0.04)
        ch.pr, ch.cr, ch.hr = (-26.0, 5.0, 0.0), (-16.0, 6.0, 1.0), (12.0, 2.0, -1.0)
        ch.wh, ch.hl = (-32.0, -64.0, 0.38), (-6.0, -14.0, 0.44)
        ch.roll = 0.0
    elif cid == "song_haeun":
        # Graceful wuxia Jian-sword (R) + elevated Crane War-Fan (L) asymmetric poise!
        ch.fr, ch.fl = (-0.16, -0.17, -22.0), (0.14, 0.25, -6.0)
        ch.pel = (-0.01, 0.844, 0.04)
        ch.pr, ch.cr, ch.hr = (-24.0, 3.0, 0.0), (-14.0, 4.0, -1.0), (12.0, 2.0, 2.0)
        ch.wh, ch.hl = (-26.0, -26.0, 0.41), (28.0, 18.0, 0.37)
        ch.roll = 0.0
    elif cid == "kwon_yoojin":
        # Low predatory cyber-mantis crouch stance with twin forearm blades ready!
        ch.fr, ch.fl = (-0.20, -0.20, -28.0), (0.15, 0.28, -8.0)
        ch.pel = (-0.02, 0.794, 0.06)
        ch.pr, ch.cr, ch.hr = (-28.0, 11.0, 0.0), (-18.0, 13.0, 2.0), (14.0, 4.0, -2.0)
        ch.wh, ch.hl = (-24.0, -12.0, 0.41), (22.0, 10.0, 0.37)
        ch.roll = 0.0
    elif cid == "lim_dohee":
        # Regal Valkyrie war-spear guard stance (extended spear reach!)
        ch.fr, ch.fl = (-0.18, -0.20, -26.0), (0.14, 0.28, -8.0)
        ch.pel = (-0.02, 0.840, 0.04)
        ch.pr, ch.cr, ch.hr = (-28.0, 4.0, 0.0), (-18.0, 5.0, 0.0), (12.0, 2.0, -1.0)
        ch.wh, ch.hl = (-34.0, -68.0, 0.38), (-8.0, -10.0, 0.44)
        ch.roll = 0.0
    elif cid == "jo_ayoung":
        # Buoyant playful Prism Moth Star-Mage hover-poise (wand held gracefully forward, left hand expressive!)
        ch.fr, ch.fl = (-0.15, -0.14, -18.0), (0.14, 0.22, -4.0)
        ch.pel = (-0.01, 0.858, 0.04)
        ch.pr, ch.cr, ch.hr = (-18.0, 2.0, 0.0), (-12.0, 3.0, -2.0), (10.0, 3.0, 3.0)
        ch.wh, ch.hl = (-24.0, -14.0, 0.40), (26.0, 18.0, 0.36)
        ch.roll = 0.0
    elif cid == "moon_garam":
        # Energetic planted Obsidian Flame Greatsword two-handed warrior stance!
        ch.fr, ch.fl = (-0.21, -0.18, -26.0), (0.16, 0.26, -6.0)
        ch.pel = (-0.02, 0.822, 0.05)
        ch.pr, ch.cr, ch.hr = (-28.0, 7.0, 0.0), (-18.0, 8.0, 1.0), (12.0, 3.0, -2.0)
        ch.wh, ch.hl = (-34.0, -60.0, 0.38), (-6.0, -16.0, 0.44)
        ch.roll = 0.0
    elif cid == "jang_soyeon":
        # Low predatory Kalaripayattu / Solar Temple Dancer crouch-poise with curved Talwar swept low!
        ch.fr, ch.fl = (-0.22, -0.22, -30.0), (0.16, 0.28, -8.0)
        ch.pel = (-0.02, 0.788, 0.06)
        ch.pr, ch.cr, ch.hr = (-30.0, 12.0, 0.0), (-20.0, 14.0, 2.0), (14.0, 4.0, -2.0)
        ch.wh, ch.hl = (-36.0, -22.0, 0.42), (24.0, 12.0, 0.38)
        ch.roll = 10.0
    elif cid == "yoo_eunchae":
        # Poised Recurve Archer stance: left bow arm extended forward aiming, right hand near cheek drawing arrow!
        ch.fr, ch.fl = (-0.18, -0.18, -24.0), (0.14, 0.26, -6.0)
        ch.pel = (-0.01, 0.846, 0.04)
        ch.pr, ch.cr, ch.hr = (-32.0, 2.0, 0.0), (-22.0, 3.0, -1.0), (16.0, 2.0, 1.0)
        ch.wh, ch.hl = (-26.0, 18.0, 0.34), (10.0, 14.0, 0.48)
        ch.roll = 0.0
    else:  # shin_ahrin
        ch.fr, ch.fl = (-0.20, -0.18, -28.0), (0.15, 0.28, -8.0)
        ch.pel = (-0.02, 0.798, 0.06)
        ch.pr, ch.cr, ch.hr = (-28.0, 10.0, 0.0), (-18.0, 12.0, 2.0), (14.0, 4.0, -3.0)
        ch.wh, ch.hl = (-32.0, -24.0, 0.42), (24.0, 10.0, 0.38)
        ch.roll = 18.0
    sh = solver.sh_chest

    def pv(p, side):
        az, el, r = p
        v = np.array([math.sin(az * D2R) * math.cos(el * D2R), math.sin(el * D2R), math.cos(az * D2R) * math.cos(el * D2R)])
        return sh[side] + v * r
    d = pv(ch.hl, "l") - pv(ch.wh, "r")
    ch.lg0 = max(0.24, float(np.linalg.norm(d)))
    if cid == "kang_yeseul":
        ch.ax0 = (-6.0, 74.0)
    elif cid == "shin_ahrin":
        ch.ax0 = (16.0, 14.0)
    elif cid == "han_chaeryeon":
        ch.ax0 = (0.0, 10.0)
    elif cid == "song_haeun":
        ch.ax0 = (-4.0, 28.0)
    elif cid == "kwon_yoojin":
        ch.ax0 = (4.0, 14.0)
    elif cid == "jo_ayoung":
        ch.ax0 = (-6.0, 48.0)
    elif cid == "jang_soyeon":
        ch.ax0 = (14.0, 22.0)
    elif cid == "yoo_eunchae":
        ch.ax0 = (4.0, 2.0)
    else:
        ch.ax0 = (math.atan2(d[0], d[2]) * R2D, math.asin(np.clip(d[1] / ch.lg0, -0.99, 0.99)) * R2D)
    ch.B = dict(pel=ch.pel, pr=ch.pr, cr=ch.cr, hr=ch.hr, wh=ch.wh, hl=ch.hl, wa=(ch.ax0[0], ch.ax0[1], ch.roll),
                lg=(ch.lg0,), lm=(ch.lm_base,), hlf=(14.0, 0.0), wx=(0.0,))
    return ch


def K(a, ch, f, **kw):
    a.key(f, **{**ch.B, **kw})


def two(ch, **kw):
    """two-hand mode override (respects dual-wield/one-handed stances cleanly)"""
    if ch.dual:
        kw.setdefault("wa", (ch.ax0[0], ch.ax0[1], ch.roll))
        kw["wx"] = (0.0,)
        kw["lm"] = (0.0,)
    else:
        kw.setdefault("wa", (0.0, 0.0, ch.roll))
        kw["wx"] = (1.0,)
        kw["lm"] = (1.0,)
    return kw


def feet0(a, ch, t0, t1, d=0.0, dr=0.0, **kw):
    a.plant("r", t0, t1, ch.fr[0], ch.fr[1] + d + dr, yaw=ch.fr[2], **kw)
    a.plant("l", t0, t1, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], **kw)


def pel(ch, dx=0.0, y=None, dz=0.0):
    return (ch.pel[0] + dx, ch.pel[1] if y is None else y, ch.pel[2] + dz)


# =================================================================== LOCOMOTION / STANCE
def idle(ch):
    a = Anim("idle", 24, 12, loop=True)
    feet0(a, ch, -2, 26)
    y = ch.yeon
    for f in range(0, 24, 3):
        p = 2 * math.pi * f / 24
        sw = 0.014 if y else 0.005
        K(a, ch, f, **two(ch,
            pel=(ch.pel[0] + sw * S(p), ch.pel[1] + (0.007 if y else 0.005) * (C(p) - 1) * 0.5, ch.pel[2] + 0.004 * S(p)),
            pr=(ch.pr[0] + (3.0 if y else 1.2) * S(p), ch.pr[1] + 0.8 * S(p), (1.8 if y else 0.6) * S(p)),
            cr=(ch.cr[0] + (2.0 if y else 0.8) * S(p + 0.5), ch.cr[1] + 1.4 * S(p + 0.8), (2.2 if y else 0.5) * S(p)),
            hr=(ch.hr[0] + (3.0 if y else 0.6) * S(p - 0.6), ch.hr[1] + 1.2 * S(p), (3.0 if y else 0.0) * S(p - 0.5)),
            wh=(ch.wh[0] + 1.5 * S(p + 0.4), ch.wh[1] + 1.5 * S(p), ch.wh[2] + 0.008 * S(p)),
            hl=(ch.hl[0] + 1.5 * S(p), ch.hl[1] + 1.2 * S(p + 0.4), ch.hl[2])))
    a.expr = [(10, 11, "blink")] + ([(15, 20, "smirk")] if y else [(17, 17, "blink")])
    return a


def walk(ch, back=False):
    y = ch.yeon
    n = 16
    D = (1.12 if y else 1.25) * (-0.84 if back else 1.0)
    a = Anim("walk_back" if back else "walk_fwd", n, 16, loop=True, travel=(0.0, D))
    w = 0.16 if y else 0.12
    walk_cycle(a, D, w=w, duty=0.64, yaw_out=6.0, apex=0.075, y_mid=ch.pel[1] + 0.012, y_flight=ch.pel[1] - 0.014,
               sway=0.03 if y else 0.012, pel_yaw=9.0 if y else 4.0, ch_yaw=-8.0 if y else -3.5, lean=ch.pr[1] + (1.0 if back else 2.5),
               back=back, z0=ch.pel[2], bp=ch.pr[0], bc=ch.cr[0], bh=ch.hr[0], hs=0.12, to=0.2, p_to=26.0 if not back else 20.0)
    # re-centre planted feet around the stance (bladed stance carried through the walk)
    for side, fp in (("r", ch.fr), ("l", ch.fl)):
        for p in a.feet[side]:
            p.x += fp[0] * 0.5 + (0.0 if side == "r" else 0.0)
            p.yaw += fp[2] * 0.5
            p.z += 0.5 * (fp[1] - (-0.12 if side == "r" else 0.24)) * 0.4
    for f in range(0, n, 4):
        p = 2 * math.pi * f / n
        K(a, ch, f, **two(ch, wh=(ch.wh[0] + 3 * S(p), ch.wh[1] + 2 * C(p), ch.wh[2]), hl=(ch.hl[0] + 2 * C(p), ch.hl[1] + 2 * S(p), ch.hl[2]),
                          pel=None) if False else {})
    for k, v in list(a.keys["pel"].items()):
        a.keys["pel"][k] = (v[0] + ch.pel[0], v[1], v[2])
    for f in range(0, n, 4):
        p = 2 * math.pi * f / n
        a.key(f, wh=(ch.wh[0] + 3 * S(p), ch.wh[1] + 2 * C(p), ch.wh[2]), hl=(ch.hl[0] + 2 * C(p), ch.hl[1] + 2 * S(p), ch.hl[2]),
              wa=(ch.ax0[0], ch.ax0[1], ch.roll), wx=(0.0 if ch.dual else 1.0,), lm=(ch.lm_base,), lg=(ch.lg0,), hlf=(14.0, 0.0))
    a.expr = [(7, 7, "blink")] if not back else []
    return a


def dash(ch):
    y = ch.yeon
    n, fps = 12, 26
    a = Anim("dash_fwd", n, fps)
    d = 1.30
    # contacts: rear foot drives off, two long strides, braking plant
    a.plant("l", -3, 1.2, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.7, p_to=34.0, apex=0.18)
    a.plant("r", -3, 0.6, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.7, p_to=34.0, apex=0.20)
    a.plant("r", 3.6, 5.3, -0.16, 0.70, yaw=-8, hs=0.25, to=0.45, p_hs=14, p_to=40.0, apex=0.22)
    a.plant("l", 6.6, 8.0, 0.14, 1.12, yaw=-4, hs=0.25, to=0.45, p_hs=14, p_to=40.0, apex=0.20)
    a.plant("r", 9.4, 30, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=10, apex=0.2)
    a.plant("l", 10.4, 30, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=10, apex=0.2)
    a.plant("l", 10.4, 30, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2]) if False else None
    lean = 22.0 if y else 26.0
    kz = [(0, 0.0, 0.832, -24, 5), (2, 0.06, 0.80, -30, 12), (4, 0.42, 0.80, -10, lean), (5.3, 0.70, 0.79, 6, lean), (7, 1.0, 0.82, -8, lean - 4),
          (8.5, 1.12, 0.80, -20, 16), (10, 1.30, 0.80, -24, 10), (11, 1.35, 0.826, -24, 6)]
    for f, z, yv, yw, ln in kz:
        p = f / 11.0
        K(a, ch, f, **two(ch, pel=(ch.pel[0] - 0.02 * S(p * 6.28), yv, ch.pel[2] + z - 0.05 * (z > 0.2)),
                          pr=(yw, ln, 0.0), cr=(yw * 0.6 + 4 * S(p * 12.5), ln + 3, 0.0), hr=(14.0, 1.0, 0.0),
                          wh=(ch.wh[0] - 10 * S(p * 6.28), ch.wh[1] + 14, ch.wh[2] - 0.02), hl=(ch.hl[0] - 4, ch.hl[1] + 6, ch.hl[2] - 0.03)))
    a.expr = [(0, 11, "attack")]
    a.root_note = "dash"
    return a


def backstep(ch):
    n, fps = 8, 28
    a = Anim("backstep", n, fps, rel_height=True)
    fr0 = (ch.fr[0], ch.fr[1], ch.fr[2])
    a.plant("r", -3, 0.8, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.8, p_to=35.0, apex=0.0,
            keys=[(2.5, (ch.fr[0] - 0.02, 0.34, ch.fr[1] - 0.12), ch.fr[2], 30), (5, (ch.fr[0], 0.34, ch.fr[1] - 0.35), ch.fr[2], 20)])
    a.plant("l", -3, 0.8, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.8, p_to=35.0, apex=0.0,
            keys=[(2.5, (ch.fl[0], 0.40, ch.fl[1] - 0.10), ch.fl[2], 30), (5, (ch.fl[0], 0.30, ch.fl[1] - 0.45), ch.fl[2], 20)])
    a.plant("r", 7.0, 30, ch.fr[0], ch.fr[1] - 0.50, yaw=ch.fr[2], hs=0.3, p_hs=12)
    a.plant("l", 7.0, 30, ch.fl[0], ch.fl[1] - 0.50, yaw=ch.fl[2], hs=0.3, p_hs=12)
    kz = [(0, 0.80, -26, 12, 0.0), (1, 0.92, -22, 4, -0.05), (3, 0.98, -18, -2, -0.2), (5, 0.96, -22, 2, -0.35), (6, 0.93, -26, 8, -0.45), (7, 0.80, -26, 12, -0.50)]
    for f, yv, yw, ln, z in kz:
        K(a, ch, f, **two(ch, pel=(ch.pel[0], yv, ch.pel[2] + z), pr=(yw, ln, 0.0), cr=(yw * 0.55, ln + 2, 0.0), hr=(14.0, -2.0, 0.0),
                          wh=(ch.wh[0], ch.wh[1] + 10 * (f in (2, 3, 4)), ch.wh[2]), hl=(ch.hl[0], ch.hl[1] + 8 * (f in (2, 3, 4)), ch.hl[2])))
    a.expr = [(0, 7, "neutral")]
    return a


def jump(ch):
    n = 16
    fps = 28 if ch.yeon else 27
    a = Anim("jump", n, fps, rel_height=True)
    y = ch.yeon
    fr, fl = ch.fr, ch.fl
    tuck = [(2, 0.30), (5, 0.42), (9, 0.40), (12, 0.20)]
    a.plant("r", -3, 0.6, fr[0], fr[1], yaw=fr[2], to=0.9, p_to=40.0, apex=0.0,
            keys=[(2, (fr[0], 0.30, fr[1] - 0.05), fr[2], 36), (5, (fr[0] - 0.02, 0.50, fr[1] - 0.18), fr[2], 30), (9, (fr[0] - 0.03, 0.46, fr[1] - 0.10), fr[2], 24),
                  (12, (fr[0], 0.24, fr[1] + 0.02), fr[2], 12)])
    a.plant("l", -3, 0.6, fl[0], fl[1], yaw=fl[2], to=0.9, p_to=40.0, apex=0.0,
            keys=[(2, (fl[0], 0.34, fl[1]), fl[2], 30), (5, (fl[0] + 0.02, 0.62 if y else 0.52, fl[1] + 0.16), fl[2], 20),
                  (9, (fl[0] + 0.02, 0.56 if y else 0.46, fl[1] + 0.12), fl[2], 16), (12, (fl[0], 0.26, fl[1] + 0.10), fl[2], 8)])
    a.plant("r", 14.4, 30, fr[0], fr[1], yaw=fr[2], hs=0.3, p_hs=14)
    a.plant("l", 14.4, 30, fl[0], fl[1], yaw=fl[2], hs=0.3, p_hs=14)
    zs = [(0, 0.80), (1, 0.90), (2, 0.92), (4, 0.92), (8, 0.93), (11, 0.93), (13, 0.92), (14.4, 0.86), (15, 0.80)]
    for f in range(n):
        u = f / 15.0
        yv = float(np.interp(f, [z[0] for z in zs], [z[1] for z in zs]))
        lean = 4 + 8 * S(u * math.pi)
        up = max(0.0, S(u * math.pi))
        K(a, ch, f, **two(ch, pel=(ch.pel[0], yv, ch.pel[2] + 0.02 * S(u * 3.14)), pr=(-20 + 8 * up, lean, 0.0), cr=(-8 + 6 * up, lean + 3, 0.0), hr=(10.0, -4.0, 0.0),
                          wh=(ch.wh[0] - 8 * up, ch.wh[1] + 38 * up, ch.wh[2] - 0.04 * up), hl=(ch.hl[0] + 6 * up, ch.hl[1] + 30 * up, ch.hl[2] - 0.06 * up)))
    a.expr = [(0, 15, "neutral")]
    return a


def crouch(ch):
    n = 10
    a = Anim("crouch", n, 20, loop=True, loop_start=5)
    y = ch.yeon
    fr, fl = ch.fr, ch.fl
    a.plant("r", -2, 12, fr[0] - 0.03, fr[1] - 0.02, yaw=fr[2] - 4, p_to=0)
    a.plant("l", -2, 12, fl[0] + 0.03, fl[1] + 0.02, yaw=fl[2], p_to=0)
    ys = [0.832, 0.74, 0.62, 0.54, 0.505]
    for f in range(n):
        if f < 5:
            t = f / 4.0
            e = t * t * (3 - 2 * t)
            yv = ch.pel[1] + (0.50 - ch.pel[1]) * e
        else:
            yv = 0.50 + 0.006 * S(2 * math.pi * (f - 5) / 5.0)
        e = min(1.0, f / 4.0)
        e = e * e * (3 - 2 * e)
        br = S(2 * math.pi * (f - 5) / 5.0) if f >= 5 else 0.0
        K(a, ch, f, **two(ch, pel=(ch.pel[0], yv, ch.pel[2] - 0.03 * e), pr=(ch.pr[0] - 4 * e, ch.pr[1] + 24 * e, 0.0),
                          cr=(ch.cr[0] + 2 * e, ch.cr[1] + 10 * e + 1.2 * br, 0.0), hr=(ch.hr[0] + 4 * e, ch.hr[1] - 24 * e, 0.0),
                          wh=(ch.wh[0] + 6 * e, ch.wh[1] + 8 * e, ch.wh[2]), hl=(ch.hl[0], ch.hl[1] - 8 * e, ch.hl[2] - 0.03 * e)))
    a.expr = [(9, 9, "blink")]
    return a


def guard(ch):
    n = 10
    a = Anim("guard", n, 20, loop=True, loop_start=4)
    y = ch.yeon
    a.plant("r", -2, 12, ch.fr[0] - 0.02, ch.fr[1] - 0.06, yaw=ch.fr[2] - 4)
    a.plant("l", -2, 12, ch.fl[0], ch.fl[1] - 0.02, yaw=ch.fl[2])
    for f in range(n):
        e = min(1.0, f / 3.0)
        e = e * e * (3 - 2 * e)
        tr = 0.6 * S(f * 2.4) if f >= 4 else 0.0
        K(a, ch, f, **two(ch, pel=(ch.pel[0], ch.pel[1] - 0.075 * e + 0.003 * tr, ch.pel[2] - 0.06 * e), pr=(ch.pr[0] - 8 * e, ch.pr[1] + 9 * e, 0.0),
                          cr=(ch.cr[0] - 4 * e, ch.cr[1] + 6 * e + 0.5 * tr, 0.0), hr=(ch.hr[0] + 6 * e, ch.hr[1] - 6 * e, 0.0),
                          wh=(-18 * e + ch.wh[0] * (1 - e), -20 * e + ch.wh[1] * (1 - e), 0.40 * e + ch.wh[2] * (1 - e)),
                          hl=(8 * e + ch.hl[0] * (1 - e), 8 * e + ch.hl[1] * (1 - e), 0.40 * e + ch.hl[2] * (1 - e)),
                          wa=(0.0, 0.0, ch.roll + (35.0 if y else 0.0) * e)))
    a.expr = [(0, 9, "fierce")] if False else []
    return a


# =================================================================== REACTIONS
def hitstun(ch):
    n = 8
    a = Anim("hitstun", n, 20)
    y = ch.yeon
    fr, fl = ch.fr, ch.fl
    a.plant("r", -2, 30, fr[0], fr[1], yaw=fr[2])
    a.plant("l", -2, 30, fl[0], fl[1], yaw=fl[2])
    kz = [  # f, pel dy, dz, lean, chest lean, head lean, chest yaw, arm fling
        (0, 0.0, 0.0, 0, 0, 0, 0, 0.0),
        (1, -0.02, -0.06, -14, -26, -36, 14, 1.0),
        (2, -0.03, -0.09, -18, -32, -42, 20, 1.0),
        (3, -0.035, -0.10, -14, -26, -32, 16, 0.8),
        (4, -0.04, -0.10, -4, -14, -22, 10, 0.5),
        (5, -0.05, -0.10, 6, -2, -10, 6, 0.3),
        (6, -0.05, -0.10, 8, 4, -2, 2, 0.1),
        (7, -0.04, -0.10, 7, 6, 0, 0, 0.0),
    ]
    for f, dy, dz, ln, cl, hl_, cy, fl_ in kz:
        K(a, ch, f, **two(ch, pel=(ch.pel[0], ch.pel[1] + dy, ch.pel[2] + dz), pr=(ch.pr[0] + 4 * fl_, ch.pr[1] + ln, 3.0 * fl_),
                          cr=(ch.cr[0] + cy * (1 if y else -1), ch.cr[1] + cl, 4.0 * fl_), hr=(ch.hr[0] + 8 * fl_, ch.hr[1] + hl_, 6.0 * fl_),
                          wh=(ch.wh[0] - 24 * fl_, ch.wh[1] + 36 * fl_, ch.wh[2] + 0.04 * fl_), hl=(ch.hl[0] + 36 * fl_, ch.hl[1] + 28 * fl_, ch.hl[2] - 0.06 * fl_)))
    a.expr = [(0, 5, "hurt")]
    return a


def knockdown(ch):
    n = 24
    a = Anim("knockdown", n, 24)
    a.events = {"land_frame": 9}
    fr, fl = ch.fr, ch.fl
    # airborne tumble back (0..8), impact 9, slide, lie, kip-up / get-up
    a.plant("r", -2, 0.5, fr[0], fr[1], yaw=fr[2], to=0.9, p_to=30.0, apex=0.0,
            keys=[(3, (fr[0], 0.40, fr[1] + 0.02), fr[2], 28), (6, (fr[0] - 0.02, 0.70, -0.10), fr[2], 36)])
    a.plant("l", -2, 0.5, fl[0], fl[1], yaw=fl[2], to=0.9, p_to=30.0, apex=0.0,
            keys=[(3, (fl[0], 0.46, fl[1] + 0.02), fl[2], 26), (6, (fl[0] + 0.02, 0.76, -0.04), fl[2], 30)])
    a.plant("r", 9.0, 15.0, -0.17, -0.26, yaw=-4, hs=0.0, p_to=0, y=0.0)
    a.plant("l", 9.0, 15.0, 0.17, -0.20, yaw=4)
    a.plant("r", 21, 40, ch.fr[0], ch.fr[1] - 0.50, yaw=ch.fr[2], hs=0.0)
    a.plant("l", 21, 40, ch.fl[0], ch.fl[1] - 0.50, yaw=ch.fl[2])
    # pelvis path (lying back along -z), body pitch = lean (negative = falling backwards)
    pts = [
        (0, 0.832, 0.05, 0), (1, 0.84, -0.02, -14), (3, 0.82, -0.28, -40), (5, 0.70, -0.52, -68), (7, 0.55, -0.74, -86),
        (8, 0.40, -0.84, -90), (9, 0.17, -0.90, -90), (10, 0.22, -0.93, -90), (11, 0.17, -0.95, -90), (14, 0.16, -0.95, -90),
        (15, 0.16, -0.95, -90), (17, 0.30, -0.80, -62), (19, 0.46, -0.62, -24), (21, 0.60, -0.50, 10), (23, 0.832, -0.45, 4),
    ]
    fs = [p[0] for p in pts]
    for f in range(n):
        yv = float(np.interp(f, fs, [p[1] for p in pts]))
        zv = float(np.interp(f, fs, [p[2] for p in pts]))
        ln = float(np.interp(f, fs, [p[3] for p in pts]))
        air = f < 9
        flop = S(min(f, 9) * 0.5) * 0.5
        kg = max(0.0, min(1.0, (f - 15) / 6.0))
        arms = 0.0 if f >= 9 and f < 16 else 1.0
        K(a, ch, f, pel=(ch.pel[0], yv, zv), pr=(ch.pr[0] * (1 - kg) * (0.4 if f > 3 else 1) - 10 * air, ln, 6 * air * flop),
          cr=(ch.cr[0] * 0.5, ln * 0.75 - 8 * (0 if f > 9 else 1), 0.0), hr=(0.0, ln * 0.15 + (-10 if f < 15 else 0), 0.0),
          wh=(-70 if f < 16 else -40, -30 if f < 12 else -60, 0.40), hl=(55, -10 if f < 12 else -50, 0.34), lm=(0.0,),
          wa=(-10 + 10 * S(f * 0.4), 70 - 120 * (1 if 8 < f < 16 else 0) * 0.5, ch.roll), hlf=(20.0, 0.0), wx=(0.0,))
    a.expr = [(0, 9, "hurt"), (10, 17, "hurt"), (18, 20, "neutral"), (21, 23, "attack")]
    return a


def victory(ch):
    n, fps = 28, 14
    a = Anim("victory", n, fps)
    y = ch.yeon
    feet0(a, ch, -2, 40)
    if y:
        # Baek: lazy windmill of the scythe around the shoulder, hip cocked, scythe butt planted, kiss-off hair flip
        for f in range(n):
            u = f / 27.0
            spin = smooth_(min(1, f / 14.0))
            ang = 360.0 * spin
            settle = smooth_(max(0.0, (f - 14) / 8.0))
            az = -40 + 60 * S(math.radians(ang)) * (1 - settle)
            el = 55 + 50 * C(math.radians(ang)) * (1 - settle) - 20 * settle
            K(a, ch, f, pel=(ch.pel[0] + 0.03 * settle, ch.pel[1] - 0.012 * settle - 0.012 * S(u * 6.28), ch.pel[2]), pr=(ch.pr[0] + 12 * settle, 3 - 4 * settle, -4 * settle),
              cr=(ch.cr[0] + 14 * S(math.radians(ang)) * (1 - settle) + 10 * settle, ch.cr[1] - 6 * settle, -5 * settle),
              hr=(10 + 18 * settle, 2 + 4 * settle, -10 * settle),
              wh=(-40 + 20 * settle, -10 + 25 * (1 - settle) * C(math.radians(ang)) - 20 * settle, 0.36), wa=(az, el, ch.roll + 60 * S(math.radians(ang)) * (1 - settle)),
              lm=(1.0 - settle,), lg=(0.34,), hl=(40 - 50 * settle, 20 + 50 * settle, 0.30 - 0.04 * settle), hlf=(20.0, 0.0), wx=(0.0,))
    else:
        # Seol-rin: crisp overhead naginata twirl, bladed flourish, planted-butt formal stance, off-hand clasped behind
        for f in range(n):
            u = f / 27.0
            spin = smooth_(min(1, f / 13.0))
            ang = 720.0 * spin
            settle = smooth_(max(0.0, (f - 13) / 8.0))
            az = 10 * S(math.radians(ang) * 0.5) * (1 - settle) + 6 * settle
            el = (60 + 100 * S(math.radians(ang))) * (1 - settle) + 88 * settle
            K(a, ch, f, pel=(ch.pel[0], ch.pel[1] + 0.02 * settle, ch.pel[2]), pr=(ch.pr[0] + 22 * settle, 1, 0.0), cr=(ch.cr[0] + 26 * settle + 8 * S(math.radians(ang) * 0.5) * (1 - settle), 0.0, 0.0),
              hr=(14 - 20 * settle, 0.0, 0.0), wh=(-20 + 8 * S(math.radians(ang)) * (1 - settle), 10 - 35 * settle, 0.36), wa=(az, el, ch.roll + 30 * S(math.radians(ang)) * (1 - settle)),
              lm=(1.0 - settle,), lg=(0.45,), hl=(-10 + 30 * settle, -8 - 40 * settle, 0.45 - 0.14 * settle), hlf=(10.0, 0.0), wx=(0.0,))
    a.expr = [(0, 5, "smirk"), (6, 6, "blink"), (7, 12, "smirk"), (13, 27, "victory")]
    return a


def smooth_(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


# =================================================================== ATTACKS: BAEK YEON-HWA
def yeon_light(ch):
    """Scarlet Snap: stepping backhand flick - hip whip, one-handed, off-hand trails (Taekkyeon hip-turn)."""
    n = 14
    a = Anim("attack_light", n, 30)
    a.active = (4, 6)
    d = 0.20
    a.plant("r", -2, 9.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.6, p_to=24.0, apex=0.08)
    a.plant("r", 12.0, 30, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=10)
    a.plant("l", -2, 1.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=1.0, p_to=26.0, apex=0.10)
    a.plant("l", 4.0, 30, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.35, p_hs=12)
    P = ch.pel
    ky = {
        0: dict(),
        2: dict(pel=(P[0] - 0.04, 0.815, P[2] - 0.02), pr=(-44, 8, 3), cr=(-62, 10, 4), hr=(18, 2, 0), wh=(-72, -8, 0.33), wa=(-62, 12, 0), hl=(34, -26, 0.30), lm=(0.0,)),
        4: dict(pel=(P[0] - 0.01, 0.785, P[2] + 0.20), pr=(-8, 12, 0), cr=(-6, 13, 0), hr=(14, 4, 0), wh=(-40, -6, 0.42), wa=(-18, 8, 0), hl=(34, -28, 0.28), lm=(0.0,)),
        5: dict(pel=(P[0], 0.775, P[2] + 0.25), pr=(18, 14, 0), cr=(34, 14, 0), hr=(6, 6, 0), wh=(0, -2, 0.46), wa=(28, 4, 0), hl=(40, -30, 0.28), lm=(0.0,)),
        6: dict(pel=(P[0], 0.775, P[2] + 0.27), pr=(24, 14, -2), cr=(46, 13, -3), hr=(0, 4, 0), wh=(22, 0, 0.45), wa=(58, 2, 0), hl=(44, -28, 0.30), lm=(0.0,)),
        9: dict(pel=(P[0], 0.805, P[2] + 0.25), pr=(4, 10, 0), cr=(16, 10, 0), hr=(8, 3, 0), wh=(10, -20, 0.42), wa=(40, 14, 0), hl=(20, -26, 0.36), lm=(0.4,)),
        13: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o) if o else K(a, ch, f, **{**{}, "wx": (0.0,)})
    a.expr = [(0, 2, "attack"), (3, 8, "fierce"), (9, 13, "attack")]
    return a


def yeon_heavy(ch):
    """Guillotine Lotus: overhead scythe wind-up, deep lunge, full-body downward cleave (Muay Thai elbow-chain power)."""
    n = 24
    a = Anim("attack_heavy", n, 30)
    a.active = (10, 13)
    d = 0.46
    a.plant("r", -2, 8.5, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.7, p_to=30.0, apex=0.12)
    a.plant("r", 17.5, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=12)
    a.plant("l", -2, 4.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=1.0, p_to=26.0, apex=0.18)
    a.plant("l", 9.0, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0] - 0.03, 0.80, P[2] - 0.05), pr=(-34, 6, 2), cr=(-24, -6, 3), hr=(14, -2, 0), wh=(-30, 8, 0.36), hl=(-2, 10, 0.42), wa=(20, 70, 0)),
        6: dict(pel=(P[0] - 0.04, 0.83, P[2] - 0.08), pr=(-40, -4, 4), cr=(-34, -16, 6), hr=(16, -10, 0), wh=(-28, 60, 0.38), hl=(-2, 52, 0.44), wa=(-10, 112, 20), lm=(1.0,)),
        8: dict(pel=(P[0] - 0.02, 0.80, P[2] + 0.12), pr=(-28, 6, 2), cr=(-20, 6, 2), hr=(10, 8, 0), wh=(-22, 62, 0.40), hl=(-4, 56, 0.44), wa=(-6, 96, 16)),
        10: dict(pel=(P[0], 0.745, P[2] + 0.44), pr=(-6, 22, 0), cr=(-2, 28, 0), hr=(8, 16, 0), wh=(-14, 10, 0.44), hl=(-2, -2, 0.44), wa=(2, 20, 6)),
        12: dict(pel=(P[0], 0.735, P[2] + 0.50), pr=(0, 26, 0), cr=(4, 34, 0), hr=(10, 20, 0), wh=(-10, -34, 0.46), hl=(-4, -38, 0.42), wa=(4, -34, 10)),
        14: dict(pel=(P[0], 0.74, P[2] + 0.50), pr=(0, 24, 0), cr=(4, 30, 0), hr=(10, 14, 0), wh=(-10, -38, 0.46), hl=(-4, -42, 0.42), wa=(4, -38, 10)),
        19: dict(pel=(P[0], 0.79, P[2] + 0.48), pr=(-14, 12, 0), cr=(-8, 14, 0), hr=(10, 6, 0), wh=(-24, -30, 0.40), hl=(-4, -22, 0.43), wa=(20, 6, 4)),
        23: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 5, "attack"), (6, 9, "fierce"), (10, 16, "fierce"), (17, 23, "attack")]
    return a


def yeon_launcher(ch):
    """Crimson Ascension: deep sweep-low, rising crescent uppercut with a leap (DMC 'High Time' / Capoeira meia-lua)."""
    n = 20
    a = Anim("attack_launcher", n, 30)
    a.active = (8, 11)
    d = 0.28
    a.plant("r", -2, 5.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.3, apex=0.1)
    a.plant("l", -2, 7.0, ch.fl[0], ch.fl[1] + 0.06, yaw=ch.fl[2], to=0.8, p_to=34.0, apex=0.1)
    # airborne 8..13 (both feet off), landing on both feet
    a.plant("l", 14.0, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.35, p_hs=16)
    a.plant("r", 14.8, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.35, p_hs=16)
    a.plant("r", 5.0, 5.0, ch.fr[0] + 0.0, ch.fr[1] + 0.0, yaw=ch.fr[2]) if False else None
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0] - 0.02, 0.60, P[2] - 0.04), pr=(-38, 26, 3), cr=(-30, 22, 3), hr=(16, -12, 0), wh=(-50, -64, 0.34), hl=(-30, -60, 0.30), wa=(-30, -50, 0), wx=(0.0,), lm=(1.0,), lg=(0.30,)),
        6: dict(pel=(P[0] - 0.03, 0.58, P[2] + 0.04), pr=(-44, 28, 4), cr=(-44, 24, 5), hr=(18, -14, 0), wh=(-60, -74, 0.34), hl=(-40, -66, 0.30), wa=(-22, -62, 10), lg=(0.30,)),
        8: dict(pel=(P[0], 0.80, P[2] + 0.16), pr=(-8, 6, 0), cr=(10, -2, 0), hr=(6, 4, 0), wh=(-10, -10, 0.44), hl=(-6, -18, 0.34), wa=(8, 12, 12)),
        10: dict(pel=(P[0], 1.02, P[2] + 0.26), pr=(8, -6, 0), cr=(16, -14, -2), hr=(4, 10, 0), wh=(0, 56, 0.44), hl=(-4, 48, 0.40), wa=(8, 78, 16)),
        12: dict(pel=(P[0], 1.07, P[2] + 0.28), pr=(10, -8, 0), cr=(18, -18, -3), hr=(2, 14, 0), wh=(4, 76, 0.42), hl=(0, 70, 0.38), wa=(6, 108, 14)),
        14: dict(pel=(P[0], 0.90, P[2] + 0.28), pr=(0, 4, 0), cr=(8, -2, 0), hr=(6, 6, 0), wh=(0, 48, 0.40), hl=(-2, 40, 0.38), wa=(4, 92, 8)),
        16: dict(pel=(P[0], 0.78, P[2] + 0.28), pr=(-14, 12, 0), cr=(-8, 10, 0), hr=(10, 4, 0), wh=(-20, 10, 0.42), hl=(-6, 0, 0.40), wa=(14, 50, 4)),
        19: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "attack"), (7, 14, "fierce"), (15, 19, "attack")]
    return a


def yeon_air(ch):
    n = 14
    a = Anim("attack_air", n, 30, rel_height=True)
    a.active = (4, 7)
    fr, fl = ch.fr, ch.fl
    a.plant("r", -3, -2, fr[0], fr[1], yaw=fr[2], apex=0.0,
            keys=[(3, (fr[0], 0.42, fr[1] - 0.20), fr[2], 40), (8, (fr[0] - 0.04, 0.55, fr[1] - 0.42), fr[2], 40), (11, (fr[0], 0.34, fr[1] - 0.20), fr[2], 24)])
    a.plant("l", -3, -2, fl[0], fl[1], yaw=fl[2], apex=0.0,
            keys=[(3, (fl[0], 0.58, fl[1] + 0.12), fl[2], 30), (8, (fl[0] + 0.02, 0.36, fl[1] + 0.26), fl[2], 22), (11, (fl[0], 0.26, fl[1] + 0.16), fl[2], 14)])
    a.plant("r", 13.5, 30, fr[0], fr[1], yaw=fr[2])
    a.plant("l", 13.5, 30, fl[0], fl[1], yaw=fl[2])
    P = ch.pel
    ky = {
        0: dict(pel=(P[0], 0.90, P[2]), pr=(-20, 6, 0), cr=(-14, 4, 0), wh=(-30, 30, 0.38), hl=(-4, 20, 0.40), wa=(10, 80, 0)),
        2: dict(pel=(P[0], 0.90, P[2] - 0.02), pr=(-40, 12, 3), cr=(-52, 8, 4), hr=(14, -4, 0), wh=(-40, 70, 0.36), hl=(-10, 60, 0.38), wa=(-8, 118, 18)),
        4: dict(pel=(P[0], 0.90, P[2] + 0.08), pr=(-10, 30, 0), cr=(0, 36, 0), hr=(8, 24, 0), wh=(-14, 20, 0.44), hl=(-4, 8, 0.40), wa=(4, 30, 10)),
        6: dict(pel=(P[0], 0.90, P[2] + 0.12), pr=(2, 38, 0), cr=(6, 44, 0), hr=(10, 30, 0), wh=(-8, -30, 0.46), hl=(-4, -34, 0.42), wa=(6, -34, 12)),
        8: dict(pel=(P[0], 0.90, P[2] + 0.12), pr=(2, 34, 0), cr=(6, 40, 0), hr=(10, 26, 0), wh=(-8, -40, 0.46), hl=(-4, -44, 0.42), wa=(6, -42, 12)),
        11: dict(pel=(P[0], 0.90, P[2] + 0.06), pr=(-12, 18, 0), cr=(-6, 16, 0), hr=(10, 10, 0), wh=(-24, -20, 0.42), hl=(-6, -16, 0.42), wa=(18, -8, 8)),
        13: dict(pel=(P[0], 0.88, P[2]), pr=(-22, 8, 0), cr=(-12, 8, 0), hr=(10, 4, 0), wh=(ch.wh[0], ch.wh[1] + 18, ch.wh[2]), hl=ch.hl, wa=(ch.ax0[0], ch.ax0[1], 0)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 3, "attack"), (4, 9, "fierce"), (10, 13, "attack")]
    return a


def yeon_special(ch):
    """Crimson Bell Toll: pivoting scythe hurricane - one full turn on the ball of the lead foot, bell ringing at 540 deg."""
    n = 28
    a = Anim("special_1", n, 30)
    a.active = (7, 17)
    d = 0.34
    # wind-up step (0-5), pivot turn on left ball-of-foot (5..18) while right foot whips round, plant & brake (20..)
    a.plant("l", -2, 18.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], yaw1=ch.fl[2] + 360.0 - 12, p_piv=16.0, piv_u0=0.30)
    a.plant("l", 21.5, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2] - 12, hs=0.3, p_hs=12)
    # right leg: pushes off, whips round in the body frame (centrifugal, trailing), lands as the brace foot
    rk = []
    for f in (5, 8, 11, 14, 17, 19):
        t = (f - 5) / 14.0
        rk.append((f, "rel", (-0.20 - 0.08 * S(t * 3.14), 0.14 + 0.12 * S(t * 3.14), -0.18 - 0.10 * S(t * 3.14)), 4 * S(t * 3.14), 18))
    a.plant("r", -2, 3.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.8, p_to=30.0, apex=0.14)
    a.plant("r", 21.5, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=12)
    a.rel_keys = {"r": rk}
    P = ch.pel
    for f in range(n):
        if f <= 5:
            t = smooth_(f / 5.0)
            yaw = ch.pr[0] - 30 * t
            chy = ch.cr[0] - 50 * t
            pz = -0.04 * t
        elif f <= 18:
            t = smooth_((f - 5) / 13.0)
            yaw = ch.pr[0] - 30 + t * (360.0 + 30 + 12)
            chy = ch.cr[0] - 50 + t * (360.0 + 50 + 20) + 6 * S(t * math.pi)
            pz = 0.16 * t - 0.04 * (1 - t)
        else:
            t = smooth_((f - 18) / 9.0)
            yaw = ch.pr[0] + 360.0 + 12 - 12 * t
            chy = ch.cr[0] + 360.0 + 20 - 20 * t
            pz = 0.16 + (d - 0.16) * t
        spin = 1.0 if 5 < f < 19 else 0.0
        arm = smooth_(min(1.0, max(0.0, (f - 3) / 4.0))) * (1 - smooth_(max(0.0, (f - 18) / 6.0)))
        low = 0.77 - 0.025 * arm
        K(a, ch, f, pel=(P[0], low if 3 <= f <= 22 else (P[1] if f in (0, 27) else 0.80), P[2] + pz), pr=(yaw, 8 + 8 * arm, -4 * arm * spin), cr=(chy, 10 + 6 * arm, -6 * arm),
          hr=(chy * 0.0 + 10 + 40 * 0 + 0, 2, 0), wh=(-60 * arm + ch.wh[0] * (1 - arm), -4 * arm + ch.wh[1] * (1 - arm), 0.46 * arm + ch.wh[2] * (1 - arm)),
          wa=(-58 * arm + ch.ax0[0] * (1 - arm), 2 * arm + ch.ax0[1] * (1 - arm), 0), hl=(52, -24, 0.30), hlf=(20.0, 0.0), lm=(1.0 - arm,), lg=(0.30,), wx=(0.0,))
    # head looks at the opponent through the turn: yaw relative drives head world yaw, so counter-rotate
    for f in range(n):
        yaw_c = a.keys["cr"][f][0]
        a.keys["hr"][f] = (yaw_c - 6 * S(f * 0.7) + (14 if f < 6 else 0) + (8 if f > 22 else 0) - 0 * yaw_c, 4, 0) if False else (yaw_c + (35 if f < 8 else 15), 4, 0)
    a.expr = [(0, 4, "attack"), (5, 22, "fierce"), (23, 27, "smirk")]
    return a


def yeon_super(ch):
    """REQUIEM OF THE SCARLET LOTUS: bell-toll leap, skyward eclipse spin, meteor cleave, lotus-bloom bow."""
    n = 32
    a = Anim("super_art", n, 30)
    a.active = (14, 24)
    d = 0.62
    a.plant("r", -2, 5.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.9, p_to=40.0, apex=0.0)
    a.plant("l", -2, 6.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.9, p_to=40.0, apex=0.0)
    a.rel_keys = {"r": [(f, "relp", (-0.16, -0.60 - 0.22 * smooth_((f - 16) / 4.0), -0.14 + 0.18 * smooth_((f - 16) / 4.0)), 0, 38 - 22 * smooth_((f - 16) / 4.0)) for f in (8, 11, 14, 17, 19)],
                  "l": [(f, "relp", (0.16, -0.46 - 0.34 * smooth_((f - 16) / 4.0), 0.16 + 0.04 * smooth_((f - 16) / 4.0)), 4, 30 - 18 * smooth_((f - 16) / 4.0)) for f in (8, 11, 14, 17, 19)]}
    a.plant("r", 21.0, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=18)
    a.plant("l", 21.5, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=18)
    P = ch.pel
    pts = [(0, 0.832, 0.0), (4, 0.62, -0.08), (6, 0.58, -0.06), (9, 1.00, 0.10), (12, 1.46, 0.18), (15, 1.62, 0.26), (18, 1.38, 0.38), (20, 0.95, 0.52),
           (21.5, 0.74, d - 0.02), (23, 0.72, d), (27, 0.80, d), (31, 0.832, d)]
    fs = [p[0] for p in pts]
    for f in range(n):
        yv = float(np.interp(f, fs, [p[1] for p in pts]))
        zv = float(np.interp(f, fs, [p[2] for p in pts]))
        if f < 6:
            yaw, ch_y, ln, cl = ch.pr[0] - 20 * f / 6, ch.cr[0] - 40 * f / 6, 24, 20
            wh_, wa_, hl_ = (-50, -70, 0.34), (-30, -60, 8), (-30, -60, 0.30)
        elif f < 21:
            t = (f - 6) / 15.0
            e = smooth_(t)
            yaw = ch.pr[0] - 20 + 740.0 * e
            ch_y = ch.cr[0] - 40 + 770.0 * e
            ln = 10 - 36 * S(t * math.pi) + 30 * smooth_((t - 0.7) / 0.3)
            cl = 6 - 40 * S(t * math.pi) + 40 * smooth_((t - 0.7) / 0.3)
            up = S(min(1.0, t / 0.55) * math.pi * 0.5)
            wh_ = (-30 - 20 * (1 - up), 80 * up - 70 * (1 - up) - 90 * smooth_((t - 0.7) / 0.3), 0.40 + 0.04 * up)
            wa_ = (0, 100 * up - 30 * (1 - up) - 130 * smooth_((t - 0.7) / 0.3), 10)
            hl_ = (-6, 70 * up - 60 * (1 - up) - 100 * smooth_((t - 0.7) / 0.3), 0.40)
        else:
            t = smooth_((f - 21) / 10.0)
            yaw = ch.pr[0] - 20 + 740.0 - (740 - 360 + 20) * 0 + (ch.pr[0] - (ch.pr[0] - 20 + 740.0 - 720.0)) * t * 0
            yaw = ch.pr[0] + 720.0 + 0 * t + 8 * (1 - t)
            ch_y = ch.cr[0] + 720.0 + 12 * (1 - t)
            ln = 30 * (1 - t) + 8 * t
            cl = 38 * (1 - t) + 8 * t
            wh_ = (-10 * (1 - t) + ch.wh[0] * t, -48 * (1 - t) + ch.wh[1] * t, 0.46 * (1 - t) + ch.wh[2] * t)
            wa_ = (4 * (1 - t) + ch.ax0[0] * t, -50 * (1 - t) + ch.ax0[1] * t, 10 * (1 - t))
            hl_ = (-4 * (1 - t) + ch.hl[0] * t, -52 * (1 - t) + ch.hl[1] * t, 0.42 * (1 - t) + ch.hl[2] * t)
        K(a, ch, f, pel=(P[0], yv, P[2] + zv), pr=(yaw, ln, 0.0), cr=(ch_y, cl, 0.0), hr=(ch_y + 12, max(-20, cl - 10), 0.0), wh=wh_, wa=wa_, hl=hl_, lm=(1.0,), lg=(0.34,), wx=(0.0,), hlf=(14.0, 0.0))
    a.expr = [(0, 5, "fierce"), (6, 24, "fierce"), (25, 31, "victory")]
    return a


# =================================================================== ATTACKS: YOON SEOL-RIN
def seol_light(ch):
    """Silver Needle Jab: fencing-style advance-lunge thrust, straight-line economy (Wing Chun / epee)."""
    n = 13
    a = Anim("attack_light", n, 30)
    a.active = (3, 5)
    d = 0.26
    a.plant("r", -2, 9.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.9, p_to=20.0, apex=0.07)
    a.plant("r", 11.5, 30, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=10)
    a.plant("l", -2, 0.5, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=1.0, p_to=22.0, apex=0.09)
    a.plant("l", 3.2, 30, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.4, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        1: dict(pel=(P[0], P[1] - 0.012, P[2] - 0.02), pr=(-34, 5, 0), cr=(-26, 6, 0), wh=(-40, -66, 0.30), hl=(-8, -6, 0.42), wa=(ch.ax0[0], ch.ax0[1] - 2, 0)),
        3: dict(pel=(P[0], 0.775, P[2] + 0.22), pr=(-14, 12, 0), cr=(-8, 12, 0), hr=(10, 6, 0), wh=(-22, -14, 0.46), hl=(-6, -4, 0.40), wa=(-2, 4, 0), lg=(0.18,)),
        4: dict(pel=(P[0], 0.765, P[2] + 0.27), pr=(-6, 14, 0), cr=(0, 14, 0), hr=(10, 6, 0), wh=(-16, -10, 0.47), hl=(-6, -4, 0.38), wa=(0, 2, 0), lg=(0.12,)),
        6: dict(pel=(P[0], 0.77, P[2] + 0.27), pr=(-6, 13, 0), cr=(0, 13, 0), wh=(-18, -12, 0.46), hl=(-6, -4, 0.40), wa=(0, 3, 0), lg=(0.16,)),
        9: dict(pel=(P[0], 0.80, P[2] + 0.26), pr=(-20, 8, 0), cr=(-12, 8, 0), wh=(-30, -40, 0.40), hl=(-8, -6, 0.43), wa=(ch.ax0[0], ch.ax0[1], 0), lg=(0.35,)),
        12: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 2, "neutral"), (3, 8, "attack"), (9, 12, "neutral")]
    return a


def seol_heavy(ch):
    """Obsidian Crescent: cross-step rising diagonal naginata sweep with a full-body spiral (Naginatajutsu 'kesa-giri')."""
    n = 22
    a = Anim("attack_heavy", n, 28)
    a.active = (8, 11)
    d = 0.36
    a.plant("r", -2, 4.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.8, p_to=26.0, apex=0.14)
    a.plant("r", 10.0, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=12)
    a.plant("l", -2, 6.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.5, p_to=14.0, apex=0.12)
    a.plant("l", 14.5, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=12)
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0] - 0.02, 0.80, P[2] - 0.03), pr=(-44, 8, 2), cr=(-50, 8, 3), hr=(18, 0, 0), wh=(-66, -22, 0.34), hl=(-8, -30, 0.40), wa=(-38, -28, 0)),
        6: dict(pel=(P[0] - 0.03, 0.77, P[2] + 0.10), pr=(-58, 14, 3), cr=(-70, 14, 4), hr=(24, 2, 0), wh=(-74, -40, 0.38), hl=(-30, -34, 0.40), wa=(-62, -34, -10)),
        8: dict(pel=(P[0], 0.76, P[2] + 0.30), pr=(-18, 16, 0), cr=(-6, 16, 0), hr=(12, 8, 0), wh=(-30, 0, 0.44), hl=(-8, 4, 0.40), wa=(-6, 18, 0)),
        10: dict(pel=(P[0], 0.76, P[2] + 0.35), pr=(8, 14, -2), cr=(34, 12, -4), hr=(10, 6, 0), wh=(8, 40, 0.44), hl=(8, 36, 0.40), wa=(26, 58, 16)),
        11: dict(pel=(P[0], 0.76, P[2] + 0.36), pr=(14, 12, -3), cr=(48, 10, -5), hr=(8, 6, 0), wh=(18, 58, 0.43), hl=(12, 54, 0.40), wa=(36, 82, 20)),
        14: dict(pel=(P[0], 0.78, P[2] + 0.36), pr=(2, 10, 0), cr=(20, 8, 0), hr=(10, 4, 0), wh=(0, 46, 0.40), hl=(0, 40, 0.40), wa=(20, 74, 10)),
        18: dict(pel=(P[0], 0.82, P[2] + 0.36), pr=(-22, 6, 0), cr=(-14, 6, 0), wh=(-26, -16, 0.40), hl=(-8, -6, 0.43), wa=(ch.ax0[0], ch.ax0[1] + 10, 0)),
        21: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 5, "neutral"), (6, 13, "attack"), (14, 21, "neutral")]
    return a


def seol_launcher(ch):
    """Moonlit Vault: coiled squat, spring-rising crescent kick with a rising naginata arc (Taekwondo 'bandal chagi')."""
    n = 20
    a = Anim("attack_launcher", n, 30)
    a.active = (7, 10)
    d = 0.22
    a.plant("r", -2, 7.5, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.9, p_to=40.0, apex=0.0,
            keys=[(9, (-0.15, 0.50, 0.12), -20, 35), (11, (-0.15, 0.42, 0.28), -10, 24)])
    a.plant("l", -2, 7.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.9, p_to=30.0, apex=0.0,
            keys=[(8, (0.12, 0.62, 0.44), -10, -10), (10, (0.12, 0.98, 0.64), -4, -34), (12, (0.12, 0.50, 0.50), -8, 10)])
    a.plant("r", 14.0, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.35, p_hs=14)
    a.plant("l", 14.6, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.35, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0] - 0.02, 0.62, P[2] - 0.05), pr=(-36, 20, 0), cr=(-30, 18, 0), hr=(16, -8, 0), wh=(-52, -66, 0.34), hl=(-20, -50, 0.32), wa=(-24, -40, 0), lg=(0.30,)),
        6: dict(pel=(P[0] - 0.02, 0.60, P[2] - 0.02), pr=(-42, 22, 0), cr=(-40, 20, 0), hr=(18, -8, 0), wh=(-56, -76, 0.34), hl=(-24, -64, 0.30), wa=(-18, -58, 10)),
        8: dict(pel=(P[0], 0.86, P[2] + 0.10), pr=(-4, 6, 0), cr=(8, 4, 0), hr=(8, 4, 0), wh=(-16, -12, 0.42), hl=(-8, -14, 0.36), wa=(6, 16, 10)),
        10: dict(pel=(P[0], 1.06, P[2] + 0.20), pr=(10, -4, 0), cr=(20, -10, -2), hr=(2, 8, 0), wh=(6, 52, 0.44), hl=(2, 44, 0.40), wa=(14, 78, 16)),
        12: dict(pel=(P[0], 1.08, P[2] + 0.22), pr=(12, -6, 0), cr=(22, -14, -3), hr=(0, 10, 0), wh=(8, 74, 0.42), hl=(4, 66, 0.38), wa=(12, 104, 14)),
        14: dict(pel=(P[0], 0.90, P[2] + 0.22), pr=(0, 4, 0), cr=(10, 0, 0), wh=(0, 50, 0.40), hl=(0, 40, 0.38), wa=(10, 90, 8)),
        16: dict(pel=(P[0], 0.79, P[2] + 0.22), pr=(-16, 10, 0), cr=(-8, 10, 0), wh=(-22, 8, 0.42), hl=(-8, -2, 0.42), wa=(14, 40, 4)),
        19: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "neutral"), (7, 14, "attack"), (15, 19, "neutral")]
    return a


def seol_air(ch):
    n = 14
    a = Anim("attack_air", n, 30, rel_height=True)
    a.active = (4, 7)
    fr, fl = ch.fr, ch.fl
    a.plant("r", -3, -2, fr[0], fr[1], yaw=fr[2], apex=0.0,
            keys=[(3, (fr[0], 0.40, fr[1] - 0.25), fr[2], 40), (8, (fr[0], 0.30, fr[1] - 0.55), fr[2], 50), (11, (fr[0], 0.30, fr[1] - 0.25), fr[2], 30)])
    a.plant("l", -3, -2, fl[0], fl[1], yaw=fl[2], apex=0.0,
            keys=[(3, (fl[0], 0.48, fl[1] + 0.05), fl[2], 30), (8, (fl[0], 0.30, fl[1] + 0.30), fl[2], 20), (11, (fl[0], 0.26, fl[1] + 0.12), fl[2], 14)])
    a.plant("r", 13.5, 30, fr[0], fr[1], yaw=fr[2])
    a.plant("l", 13.5, 30, fl[0], fl[1], yaw=fl[2])
    P = ch.pel
    ky = {
        0: dict(pel=(P[0], 0.90, P[2]), pr=(-24, 6, 0), cr=(-16, 4, 0), wh=(-34, -20, 0.38), hl=(-8, -4, 0.44), wa=(ch.ax0[0], ch.ax0[1] + 30, 0)),
        2: dict(pel=(P[0], 0.90, P[2] - 0.02), pr=(-34, 14, 0), cr=(-30, 12, 0), hr=(18, 0, 0), wh=(-40, 44, 0.36), hl=(-8, 38, 0.40), wa=(-10, 70, 10)),
        4: dict(pel=(P[0], 0.90, P[2] + 0.10), pr=(-12, 30, 0), cr=(-4, 34, 0), hr=(12, 22, 0), wh=(-20, -4, 0.45), hl=(-8, -8, 0.40), wa=(0, -8, 4)),
        6: dict(pel=(P[0], 0.90, P[2] + 0.14), pr=(-6, 36, 0), cr=(0, 42, 0), hr=(12, 30, 0), wh=(-14, -34, 0.47), hl=(-8, -30, 0.40), wa=(0, -46, 4)),
        8: dict(pel=(P[0], 0.90, P[2] + 0.14), pr=(-6, 34, 0), cr=(0, 40, 0), hr=(12, 28, 0), wh=(-14, -36, 0.47), hl=(-8, -32, 0.40), wa=(0, -48, 4)),
        11: dict(pel=(P[0], 0.90, P[2] + 0.06), pr=(-20, 18, 0), cr=(-12, 16, 0), hr=(12, 10, 0), wh=(-28, -20, 0.42), hl=(-8, -12, 0.43), wa=(ch.ax0[0], -10, 0)),
        13: dict(pel=(P[0], 0.88, P[2]), pr=(-30, 8, 0), cr=(-20, 6, 0), hr=(14, 4, 0), wh=(ch.wh[0], ch.wh[1] + 18, ch.wh[2]), hl=ch.hl, wa=(ch.ax0[0], ch.ax0[1], 0)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 3, "neutral"), (4, 9, "attack"), (10, 13, "neutral")]
    return a


def seol_special(ch):
    """Frost-Moon Piercer: advance-lunge triple thrust (3 strikes, each re-chambered), final strike a full lunge."""
    n = 28
    a = Anim("special_1", n, 30)
    a.active = (6, 18)
    # three lunges: z advance 0.22 / 0.22 / 0.30 - each as a fencing step (rear foot drives, lead foot lands, rear foot closes)
    z1, z2, z3 = 0.22, 0.44, 0.74
    a.plant("r", -2, 3.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.9, p_to=22.0, apex=0.06)
    a.plant("r", 5.0, 8.0, ch.fr[0], ch.fr[1] + z1, yaw=ch.fr[2], hs=0.3, p_hs=8, to=0.5, p_to=20.0, apex=0.06)
    a.plant("r", 10.0, 13.0, ch.fr[0], ch.fr[1] + z2, yaw=ch.fr[2], hs=0.3, p_hs=8, to=0.5, p_to=20.0, apex=0.06)
    a.plant("r", 17.0, 40, ch.fr[0], ch.fr[1] + z3, yaw=ch.fr[2], hs=0.3, p_hs=8)
    a.plant("l", -2, 0.5, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=1.0, p_to=22.0, apex=0.08)
    a.plant("l", 2.6, 6.0, ch.fl[0], ch.fl[1] + z1, yaw=ch.fl[2], hs=0.4, p_hs=12, to=0.6, p_to=16.0, apex=0.08)
    a.plant("l", 8.0, 11.0, ch.fl[0], ch.fl[1] + z2, yaw=ch.fl[2], hs=0.4, p_hs=12, to=0.6, p_to=16.0, apex=0.08)
    a.plant("l", 14.0, 40, ch.fl[0], ch.fl[1] + z3 + 0.12, yaw=ch.fl[2], hs=0.4, p_hs=14)
    a.plant("r", 17.0, 40, ch.fr[0], ch.fr[1] + z3 - 0.28, yaw=ch.fr[2], hs=0.3, p_hs=8) if False else None
    P = ch.pel
    ky = {
        0: dict(),
        2: dict(pel=(P[0], 0.80, P[2] - 0.02), pr=(-34, 6, 0), cr=(-28, 6, 0), wh=(-40, -60, 0.30), hl=(-8, -6, 0.42), wa=(ch.ax0[0], ch.ax0[1], 0), lg=(0.30,)),
        4: dict(pel=(P[0], 0.775, P[2] + 0.20), pr=(-12, 12, 0), cr=(-6, 12, 0), wh=(-20, -14, 0.46), hl=(-6, -4, 0.38), wa=(-2, 4, 0), lg=(0.14,)),
        6: dict(pel=(P[0], 0.76, P[2] + 0.26), pr=(-6, 14, 0), cr=(0, 14, 0), wh=(-16, -10, 0.47), hl=(-6, -4, 0.38), wa=(0, 3, 0), lg=(0.12,)),
        8: dict(pel=(P[0], 0.80, P[2] + 0.26), pr=(-26, 8, 0), cr=(-20, 8, 0), wh=(-34, -34, 0.38), hl=(-8, -6, 0.42), wa=(-4, 8, 0), lg=(0.30,)),
        9: dict(pel=(P[0], 0.775, P[2] + 0.42), pr=(-12, 12, 0), cr=(-6, 12, 0), wh=(-20, -14, 0.46), hl=(-6, -4, 0.38), wa=(0, 4, 0), lg=(0.14,)),
        11: dict(pel=(P[0], 0.76, P[2] + 0.48), pr=(-6, 14, 0), cr=(0, 14, 0), wh=(-16, -10, 0.47), hl=(-6, -4, 0.38), wa=(0, 3, 0), lg=(0.12,)),
        12: dict(pel=(P[0], 0.80, P[2] + 0.48), pr=(-34, 8, 0), cr=(-30, 8, 0), hr=(18, 0, 0), wh=(-46, -50, 0.32), hl=(-10, -2, 0.40), wa=(-8, 14, 0), lg=(0.30,)),
        15: dict(pel=(P[0], 0.73, P[2] + 0.80), pr=(-4, 20, 0), cr=(4, 20, 0), hr=(10, 12, 0), wh=(-12, -8, 0.47), hl=(-4, -2, 0.36), wa=(2, 6, 0), lg=(0.10,)),
        17: dict(pel=(P[0], 0.72, P[2] + 0.86), pr=(0, 22, 0), cr=(8, 22, 0), hr=(10, 14, 0), wh=(-8, -6, 0.47), hl=(-4, 0, 0.36), wa=(4, 6, 0), lg=(0.10,)),
        21: dict(pel=(P[0], 0.76, P[2] + 0.82), pr=(-14, 14, 0), cr=(-8, 12, 0), wh=(-24, -22, 0.42), hl=(-8, -8, 0.43), wa=(ch.ax0[0], ch.ax0[1], 0), lg=(0.40,)),
        27: dict(pel=(P[0], P[1], P[2] + z3 + 0.06)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 5, "neutral"), (6, 20, "fierce"), (21, 27, "attack")]
    return a


def seol_super(ch):
    """Moonlit Execution: backflip-less spiral leap, naginata windmill in the zenith, descending piercing lunge, flourish."""
    n = 32
    a = Anim("super_art", n, 30)
    a.active = (15, 24)
    d = 0.70
    a.plant("r", -2, 5.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.9, p_to=40.0, apex=0.0)
    a.plant("l", -2, 6.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.9, p_to=40.0, apex=0.0)
    a.rel_keys = {"r": [(f, "relp", (-0.16, -0.60 - 0.22 * smooth_((f - 16) / 4.0), -0.14 + 0.18 * smooth_((f - 16) / 4.0)), 0, 38 - 22 * smooth_((f - 16) / 4.0)) for f in (8, 11, 14, 17, 19)],
                  "l": [(f, "relp", (0.16, -0.46 - 0.34 * smooth_((f - 16) / 4.0), 0.16 + 0.04 * smooth_((f - 16) / 4.0)), 4, 30 - 18 * smooth_((f - 16) / 4.0)) for f in (8, 11, 14, 17, 19)]}
    a.plant("l", 20.5, 40, ch.fl[0], ch.fl[1] + d + 0.08, yaw=ch.fl[2], hs=0.35, p_hs=18)
    a.plant("r", 21.0, 40, ch.fr[0], ch.fr[1] + d - 0.18, yaw=ch.fr[2], hs=0.3, p_hs=14, to=0.0)
    P = ch.pel
    pts = [(0, 0.84, 0.0), (4, 0.66, -0.06), (6, 0.62, -0.04), (9, 0.98, 0.12), (12, 1.40, 0.24), (15, 1.55, 0.34), (18, 1.28, 0.50), (20, 0.90, 0.62),
           (21.5, 0.72, d + 0.02), (23, 0.70, d + 0.06), (27, 0.78, d + 0.08), (31, 0.84, d)]
    fs = [p[0] for p in pts]
    for f in range(n):
        yv = float(np.interp(f, fs, [p[1] for p in pts]))
        zv = float(np.interp(f, fs, [p[2] for p in pts]))
        if f < 6:
            t = f / 6.0
            yaw, chy, ln, cl = ch.pr[0] - 14 * t, ch.cr[0] - 30 * t, 20, 16
            wh_, wa_, hl_ = (-52, -70, 0.34), (-28, -50, 0), (-26, -56, 0.30)
        elif f < 21:
            t = (f - 6) / 15.0
            e = smooth_(t)
            yaw = ch.pr[0] - 14 + 372.0 * e
            chy = ch.cr[0] - 30 + 384.0 * e
            ln = 10 - 26 * S(t * math.pi) + 34 * smooth_((t - 0.72) / 0.28)
            cl = 6 - 28 * S(t * math.pi) + 40 * smooth_((t - 0.72) / 0.28)
            up = S(min(1.0, t / 0.5) * math.pi * 0.5)
            wind = 360.0 * smooth_(min(1.0, max(0.0, (t - 0.1) / 0.55)))
            fin = smooth_((t - 0.72) / 0.28)
            wa_ = ((-8 + 24 * S(math.radians(wind))) * (1 - fin) + 4 * fin, (74 * C(math.radians(wind)) + 10) * (1 - fin) - 10 * fin, 20 * S(math.radians(wind)))
            wh_ = (-24 + 16 * S(math.radians(wind)) * (1 - fin), (40 * C(math.radians(wind))) * (1 - fin) - 6 * fin, 0.42 + 0.04 * fin)
            hl_ = (-6, (36 * C(math.radians(wind))) * (1 - fin) - 4 * fin, 0.40)
        else:
            t = smooth_((f - 21) / 10.0)
            yaw = ch.pr[0] + 358.0 + 8 * (1 - t)
            chy = ch.cr[0] + 364.0 + 6 * (1 - t)
            ln = 30 * (1 - t) + 4 * t
            cl = 38 * (1 - t) + 4 * t
            wh_ = (-8 * (1 - t) + ch.wh[0] * t, -6 * (1 - t) + ch.wh[1] * t, 0.47 * (1 - t) + ch.wh[2] * t)
            wa_ = (4 * (1 - t) + ch.ax0[0] * t, -8 * (1 - t) + ch.ax0[1] * t, 0)
            hl_ = (-4 * (1 - t) + ch.hl[0] * t, 0 * (1 - t) + ch.hl[1] * t, 0.38 * (1 - t) + ch.hl[2] * t)
        K(a, ch, f, pel=(P[0], yv, P[2] + zv), pr=(yaw, ln, 0.0), cr=(chy, cl, 0.0), hr=(chy + 14, max(-16, cl - 8), 0.0), wh=wh_, wa=wa_, hl=hl_, lm=(1.0,), lg=(0.30,), wx=(0.0,), hlf=(10.0, 0.0))
    a.expr = [(0, 5, "neutral"), (6, 24, "fierce"), (25, 31, "smirk")]
    return a


BUILDERS_COMMON = [idle, lambda c: walk(c, False), lambda c: walk(c, True), dash, backstep, jump, crouch, guard, hitstun, knockdown, victory]


# =================================================================== ATTACKS: HAN CHAE-RYEON (Jade Talon Arbiter)
def han_light(ch):
    n = 12
    a = Anim("attack_light", n, 30)
    a.active = (3, 5)
    d = 0.22
    a.plant("r", -2, 7.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.5, p_to=22.0, apex=0.07)
    a.plant("r", 10.0, 30, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=10)
    a.plant("l", -2, 1.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.8, p_to=24.0, apex=0.09)
    a.plant("l", 3.5, 30, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=12)
    P = ch.pel
    ky = {
        0: dict(),
        2: dict(pel=(P[0], 0.79, P[2] + 0.04), pr=(-34, 10, 0), cr=(-28, 12, 0), wh=(-44, -10, 0.30), hl=(24, 12, 0.36)),
        4: dict(pel=(P[0], 0.77, P[2] + 0.22), pr=(14, 14, 0), cr=(28, 16, 0), hr=(-8, 4, 0), wh=(8, 8, 0.48), hl=(34, -14, 0.30)),
        6: dict(pel=(P[0], 0.78, P[2] + 0.24), pr=(18, 13, 0), cr=(34, 15, 0), hr=(-10, 4, 0), wh=(14, 4, 0.46), hl=(16, 12, 0.40)),
        11: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 2, "attack"), (3, 7, "fierce"), (8, 11, "attack")]
    return a


def han_heavy(ch):
    n = 20
    a = Anim("attack_heavy", n, 30)
    a.active = (7, 11)
    d = 0.42
    a.plant("r", -2, 7.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.6, p_to=28.0, apex=0.11)
    a.plant("r", 14.5, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=12)
    a.plant("l", -2, 3.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.8, p_to=26.0, apex=0.14)
    a.plant("l", 7.0, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0] - 0.02, 0.75, P[2] - 0.05), pr=(-24, 14, 0), cr=(-14, 18, 0), wh=(24, 18, 0.34), hl=(-22, 16, 0.34)),
        7: dict(pel=(P[0], 0.73, P[2] + 0.36), pr=(2, 22, 0), cr=(4, 28, 0), hr=(4, 10, 0), wh=(-12, 12, 0.48), hl=(12, 12, 0.48)),
        10: dict(pel=(P[0], 0.72, P[2] + 0.44), pr=(4, 24, 0), cr=(6, 30, 0), hr=(4, 14, 0), wh=(-62, -16, 0.46), hl=(62, -16, 0.46)),
        14: dict(pel=(P[0], 0.77, P[2] + 0.43), pr=(-10, 14, 0), cr=(-4, 16, 0), wh=(-42, -14, 0.40), hl=(36, -6, 0.38)),
        19: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 5, "attack"), (6, 13, "fierce"), (14, 19, "attack")]
    return a


def han_launcher(ch):
    n = 18
    a = Anim("attack_launcher", n, 30)
    a.active = (6, 10)
    d = 0.28
    a.plant("r", -2, 4.5, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.3, apex=0.1)
    a.plant("l", -2, 6.0, ch.fl[0], ch.fl[1] + 0.06, yaw=ch.fl[2], to=0.7, p_to=32.0, apex=0.1)
    a.plant("l", 12.5, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=14)
    a.plant("r", 13.5, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0], 0.58, P[2] + 0.02), pr=(-34, 24, 0), cr=(-26, 28, 0), wh=(-28, -56, 0.36), hl=(22, -52, 0.36)),
        7: dict(pel=(P[0], 0.88, P[2] + 0.18), pr=(8, 4, 0), cr=(16, -6, 0), wh=(4, 48, 0.48), hl=(10, 38, 0.44)),
        10: dict(pel=(P[0], 1.05, P[2] + 0.27), pr=(14, -8, 0), cr=(22, -16, 0), wh=(8, 78, 0.46), hl=(14, 70, 0.44)),
        13: dict(pel=(P[0], 0.84, P[2] + 0.28), pr=(-8, 8, 0), cr=(-4, 8, 0), wh=(-12, 24, 0.42), hl=(14, 18, 0.40)),
        17: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 4, "attack"), (5, 12, "fierce"), (13, 17, "attack")]
    return a


def han_air(ch):
    n = 14
    a = Anim("attack_air", n, 30, rel_height=True)
    a.active = (4, 7)
    fr, fl = ch.fr, ch.fl
    a.plant("r", -3, -2, fr[0], fr[1], yaw=fr[2], apex=0.0,
            keys=[(3, (fr[0], 0.46, fr[1] - 0.16), fr[2], 36), (8, (fr[0], 0.40, fr[1] - 0.34), fr[2], 34), (11, (fr[0], 0.28, fr[1] - 0.16), fr[2], 20)])
    a.plant("l", -3, -2, fl[0], fl[1], yaw=fl[2], apex=0.0,
            keys=[(3, (fl[0], 0.54, fl[1] + 0.12), fl[2], 26), (8, (fl[0], 0.36, fl[1] + 0.24), fl[2], 18), (11, (fl[0], 0.24, fl[1] + 0.14), fl[2], 12)])
    a.plant("r", 13.5, 30, fr[0], fr[1], yaw=fr[2])
    a.plant("l", 13.5, 30, fl[0], fl[1], yaw=fl[2])
    P = ch.pel
    ky = {
        0: dict(pel=(P[0], 0.90, P[2]), wh=(-20, 42, 0.40), hl=(20, 42, 0.40)),
        4: dict(pel=(P[0], 0.90, P[2] + 0.10), pr=(0, 32, 0), cr=(6, 38, 0), wh=(-14, -22, 0.48), hl=(14, -22, 0.48)),
        7: dict(pel=(P[0], 0.90, P[2] + 0.12), pr=(6, 36, 0), cr=(10, 42, 0), wh=(-46, -42, 0.46), hl=(46, -42, 0.46)),
        13: dict(pel=(P[0], 0.86, P[2])),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 3, "attack"), (4, 9, "fierce"), (10, 13, "attack")]
    return a


def han_special(ch):
    n = 26
    a = Anim("special_1", n, 30)
    a.active = (5, 19)
    d = 0.56
    a.plant("l", -2, 2.5, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.7, p_to=26.0, apex=0.10)
    a.plant("l", 6.0, 12.0, ch.fl[0], ch.fl[1] + 0.28, yaw=ch.fl[2], hs=0.3, to=0.7, apex=0.10)
    a.plant("l", 16.0, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=12)
    a.plant("r", -2, 6.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.7, p_to=26.0, apex=0.10)
    a.plant("r", 10.0, 16.0, ch.fr[0], ch.fr[1] + 0.28, yaw=ch.fr[2], hs=0.3, to=0.7, apex=0.10)
    a.plant("r", 20.0, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=12)
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0], 0.76, P[2] + 0.04), pr=(-36, 16, 0), cr=(-30, 18, 0), wh=(-40, -10, 0.32), hl=(34, 6, 0.34)),
        6: dict(pel=(P[0], 0.74, P[2] + 0.20), pr=(24, 18, 0), cr=(42, 20, 0), wh=(14, 12, 0.48), hl=(40, -16, 0.30)),
        9: dict(pel=(P[0], 0.74, P[2] + 0.32), pr=(-28, 18, 0), cr=(-44, 20, 0), wh=(-46, -16, 0.30), hl=(-14, 14, 0.48)),
        12: dict(pel=(P[0], 0.73, P[2] + 0.42), pr=(26, 20, 0), cr=(44, 22, 0), wh=(18, 6, 0.48), hl=(42, -14, 0.30)),
        16: dict(pel=(P[0], 0.72, P[2] + 0.52), pr=(0, 24, 0), cr=(0, 28, 0), wh=(-8, 10, 0.49), hl=(8, 10, 0.49)),
        19: dict(pel=(P[0], 0.73, P[2] + 0.58), pr=(0, 24, 0), cr=(0, 28, 0), wh=(-66, -12, 0.46), hl=(66, -12, 0.46)),
        25: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 4, "attack"), (5, 20, "fierce"), (21, 25, "smirk")]
    return a


def han_super(ch):
    n = 32
    a = Anim("super_art", n, 30)
    a.active = (12, 24)
    d = 0.70
    a.plant("l", -2, 6.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.7, apex=0.14)
    a.plant("r", -2, 8.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.7, apex=0.14)
    a.plant("l", 12.0, 22.0, ch.fl[0], ch.fl[1] + 0.42, yaw=ch.fl[2], hs=0.3, to=0.8, apex=0.12)
    a.plant("r", 14.0, 23.0, ch.fr[0], ch.fr[1] + 0.42, yaw=ch.fr[2], hs=0.3, to=0.8, apex=0.12)
    a.plant("l", 27.0, 44, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=14)
    a.plant("r", 27.5, 44, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.62, P[2] - 0.08), pr=(-24, 24, 0), cr=(-18, 28, 0), wh=(24, 6, 0.34), hl=(-24, 6, 0.34)),
        10: dict(pel=(P[0], 0.70, P[2] + 0.24), pr=(18, 28, 0), cr=(36, 32, 0), wh=(-30, 14, 0.48), hl=(30, -10, 0.44)),
        14: dict(pel=(P[0], 0.72, P[2] + 0.44), pr=(-34, 24, 0), cr=(-54, 26, 0), wh=(-52, 8, 0.48), hl=(16, 18, 0.48)),
        18: dict(pel=(P[0], 0.72, P[2] + 0.48), pr=(36, 22, 0), cr=(56, 24, 0), wh=(18, 18, 0.48), hl=(52, -8, 0.48)),
        22: dict(pel=(P[0], 1.02, P[2] + 0.62), pr=(0, 14, 0), cr=(0, 20, 0), wh=(-12, 42, 0.48), hl=(12, 42, 0.48)),
        25: dict(pel=(P[0], 0.78, P[2] + 0.70), pr=(0, 32, 0), cr=(0, 38, 0), wh=(-68, -28, 0.48), hl=(68, -28, 0.48)),
        31: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "smirk"), (7, 26, "fierce"), (27, 31, "smirk")]
    return a


# =================================================================== ATTACKS: RYU SEOL-AH (Porcelain Requiem Bell-Maiden)
def ryu_light(ch):
    n = 16
    a = Anim("attack_light", n, 30)
    a.active = (5, 8)
    d = 0.20
    a.plant("r", -2, 10.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.6, p_to=22.0, apex=0.07)
    a.plant("r", 13.0, 32, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=10)
    a.plant("l", -2, 2.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.9, p_to=24.0, apex=0.09)
    a.plant("l", 5.0, 32, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=12)
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0] - 0.03, 0.81, P[2] - 0.03), pr=(-40, 6, 2), cr=(-52, 8, 2), wh=(-58, -14, 0.36), hl=(-22, -16, 0.38), wa=(-48, 24, 0)),
        6: dict(pel=(P[0], 0.78, P[2] + 0.20), pr=(14, 12, 0), cr=(28, 14, 0), wh=(8, -6, 0.45), hl=(24, -12, 0.40), wa=(26, 12, 0)),
        8: dict(pel=(P[0], 0.78, P[2] + 0.23), pr=(22, 12, -2), cr=(38, 13, -2), wh=(24, -4, 0.44), hl=(36, -12, 0.38), wa=(52, 6, 0)),
        15: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 4, "attack"), (5, 10, "fierce"), (11, 15, "neutral")]
    return a


def ryu_heavy(ch):
    n = 26
    a = Anim("attack_heavy", n, 30)
    a.active = (11, 15)
    d = 0.40
    a.plant("r", -2, 9.5, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.7, p_to=28.0, apex=0.11)
    a.plant("r", 19.0, 42, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=12)
    a.plant("l", -2, 5.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.9, p_to=26.0, apex=0.15)
    a.plant("l", 10.0, 42, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        6: dict(pel=(P[0] - 0.03, 0.85, P[2] - 0.09), pr=(-36, -8, 3), cr=(-30, -18, 4), wh=(-22, 66, 0.38), hl=(-2, 60, 0.42), wa=(-6, 118, 12)),
        10: dict(pel=(P[0], 0.77, P[2] + 0.24), pr=(-12, 12, 0), cr=(-6, 18, 0), wh=(-12, 34, 0.44), hl=(-2, 26, 0.44), wa=(0, 52, 6)),
        13: dict(pel=(P[0], 0.71, P[2] + 0.42), pr=(2, 30, 0), cr=(6, 38, 0), wh=(-8, -44, 0.46), hl=(-2, -48, 0.42), wa=(4, -46, 0)),
        17: dict(pel=(P[0], 0.72, P[2] + 0.42), pr=(2, 28, 0), cr=(6, 34, 0), wh=(-8, -46, 0.46), hl=(-2, -50, 0.42), wa=(4, -48, 0)),
        25: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 9, "attack"), (10, 18, "fierce"), (19, 25, "neutral")]
    return a


def ryu_launcher(ch):
    n = 22
    a = Anim("attack_launcher", n, 30)
    a.active = (9, 13)
    d = 0.26
    a.plant("r", -2, 6.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.4, apex=0.09)
    a.plant("l", -2, 8.0, ch.fl[0], ch.fl[1] + 0.04, yaw=ch.fl[2], to=0.7, p_to=30.0, apex=0.09)
    a.plant("l", 15.0, 42, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.35, p_hs=14)
    a.plant("r", 16.0, 42, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.35, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.62, P[2] - 0.04), pr=(-38, 26, 3), cr=(-34, 24, 4), wh=(-46, -68, 0.36), hl=(-26, -64, 0.32), wa=(-24, -60, 0)),
        9: dict(pel=(P[0], 0.84, P[2] + 0.14), pr=(-4, 6, 0), cr=(10, -2, 0), wh=(-8, 8, 0.44), hl=(-2, 2, 0.40), wa=(6, 22, 8)),
        12: dict(pel=(P[0], 1.00, P[2] + 0.26), pr=(10, -10, 0), cr=(18, -18, 0), wh=(4, 72, 0.44), hl=(2, 66, 0.40), wa=(6, 102, 12)),
        16: dict(pel=(P[0], 0.80, P[2] + 0.26), pr=(-10, 10, 0), cr=(-6, 10, 0), wh=(-18, 16, 0.42), hl=(-4, 8, 0.40), wa=(14, 42, 4)),
        21: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 7, "attack"), (8, 15, "fierce"), (16, 21, "neutral")]
    return a


def ryu_air(ch):
    return yeon_air(ch)


def ryu_special(ch):
    return yeon_special(ch)


def ryu_super(ch):
    return yeon_super(ch)


# =================================================================== ATTACKS: KANG YE-SEUL (Crescent Talisman Exorcist)
def kang_light(ch):
    n = 13
    a = Anim("attack_light", n, 30)
    a.active = (4, 6)
    d = 0.20
    a.plant("r", -2, 8.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.5, p_to=22.0, apex=0.07)
    a.plant("r", 11.0, 30, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=10)
    a.plant("l", -2, 1.5, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.8, p_to=24.0, apex=0.09)
    a.plant("l", 4.0, 30, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=12)
    P = ch.pel
    ky = {
        0: dict(),
        2: dict(pel=(P[0], 0.82, P[2] - 0.03), pr=(-34, 6, 0), cr=(-36, 6, 0), wh=(-42, -16, 0.34), wa=(-18, 22, 0), hl=(26, 14, 0.36)),
        5: dict(pel=(P[0], 0.80, P[2] + 0.20), pr=(10, 10, 0), cr=(20, 12, 0), wh=(4, 4, 0.48), wa=(8, 6, 0), hl=(34, 22, 0.34)),
        8: dict(pel=(P[0], 0.82, P[2] + 0.21), pr=(6, 8, 0), cr=(14, 8, 0), wh=(-6, -6, 0.44), wa=(4, 28, 0), hl=(26, 16, 0.36)),
        12: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 3, "smirk"), (4, 8, "attack"), (9, 12, "smirk")]
    return a


def kang_heavy(ch):
    n = 22
    a = Anim("attack_heavy", n, 30)
    a.active = (8, 12)
    d = 0.34
    a.plant("r", -2, 8.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.7, p_to=26.0, apex=0.10)
    a.plant("r", 16.0, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=12)
    a.plant("l", -2, 3.5, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.9, p_to=24.0, apex=0.14)
    a.plant("l", 8.0, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=14)
    P = ch.pel
    ky = {
        0: dict(),
        4: dict(pel=(P[0], 0.82, P[2] - 0.06), pr=(-44, 4, 2), cr=(-56, 4, 3), wh=(-56, 20, 0.36), hl=(-18, 14, 0.40), wa=(-46, 56, 0), lm=(1.0,), wx=(1.0,)),
        9: dict(pel=(P[0], 0.78, P[2] + 0.28), pr=(8, 12, 0), cr=(20, 14, 0), wh=(4, 6, 0.46), hl=(22, -4, 0.42), wa=(20, 10, 0), lm=(1.0,), wx=(1.0,)),
        12: dict(pel=(P[0], 0.78, P[2] + 0.35), pr=(24, 14, -2), cr=(44, 14, -2), wh=(28, -14, 0.45), hl=(40, -24, 0.38), wa=(58, -14, 0), lm=(1.0,), wx=(1.0,)),
        17: dict(pel=(P[0], 0.82, P[2] + 0.34), pr=(-6, 6, 0), cr=(2, 6, 0), wh=(-10, -14, 0.42), hl=(20, 4, 0.38), wa=(16, 44, 0), lm=(0.0,), wx=(0.0,)),
        21: dict(pel=(P[0], P[1], P[2] + d)),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "attack"), (7, 15, "fierce"), (16, 21, "smirk")]
    return a


def kang_launcher(ch):
    return yeon_launcher(ch)


def kang_air(ch):
    return seol_air(ch)


def kang_special(ch):
    """Lunar Ofuda Volley: priestess twirls staff & projects lunar talismans forward!"""
    n = 24
    a = Anim("special_1", n, 30)
    a.active = (8, 14)
    feet0(a, ch, -2, 36)
    P = ch.pel
    ky = {
        0: dict(),
        4: dict(pel=(P[0] - 0.02, 0.82, P[2] - 0.06), pr=(-36, 2, 2), cr=(-42, 0, 3), wh=(-46, 16, 0.38), wa=(-24, 78, 0), hl=(-12, 22, 0.32)),
        8: dict(pel=(P[0], 0.84, P[2] + 0.08), pr=(14, 6, -2), cr=(26, 8, -2), hr=(-6, 2, 0), wh=(-30, 26, 0.40), wa=(-8, 86, 0), hl=(8, 12, 0.49)),
        12: dict(pel=(P[0], 0.85, P[2] + 0.10), pr=(18, 6, -2), cr=(32, 6, -2), hr=(-8, 2, 0), wh=(-28, 32, 0.40), wa=(-4, 90, 0), hl=(12, 16, 0.49)),
        18: dict(pel=(P[0], 0.84, P[2] + 0.04), pr=(-6, 4, 0), cr=(-2, 4, 0), wh=(-26, 6, 0.40), wa=(-6, 78, 0), hl=(18, 10, 0.40)),
        23: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "smirk"), (7, 16, "fierce"), (17, 23, "smirk")]
    return a


def kang_super(ch):
    """ECLIPSE TALISMAN BARRAGE: levitating moon-priestess invocation unleashing talisman storm!"""
    n = 30
    a = Anim("super_art", n, 30)
    a.active = (12, 23)
    a.plant("r", -2, 5.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.5, apex=0.1)
    a.plant("l", -2, 5.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], to=0.5, apex=0.1)
    a.plant("l", 24.0, 42, ch.fl[0], ch.fl[1], yaw=ch.fl[2], hs=0.3, p_hs=10)
    a.plant("r", 24.5, 42, ch.fr[0], ch.fr[1], yaw=ch.fr[2], hs=0.3, p_hs=10)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.78, P[2] - 0.04), pr=(-24, 4, 0), cr=(-18, -4, 0), wh=(-26, 26, 0.40), wa=(-10, 84, 0), hl=(24, 24, 0.38)),
        10: dict(pel=(P[0], 1.10, P[2] - 0.02), pr=(-12, -8, 0), cr=(-6, -12, 0), hr=(4, -6, 0), wh=(-38, 56, 0.42), wa=(-14, 94, 0), hl=(36, 52, 0.42)),
        15: dict(pel=(P[0], 1.14, P[2] + 0.08), pr=(16, 8, -2), cr=(28, 12, -2), wh=(-12, 26, 0.46), wa=(10, 20, 0), hl=(12, 18, 0.49)),
        21: dict(pel=(P[0], 1.08, P[2] + 0.12), pr=(22, 10, -2), cr=(36, 14, -2), wh=(10, 14, 0.48), wa=(22, 4, 0), hl=(16, 14, 0.49)),
        25: dict(pel=(P[0], 0.82, P[2] + 0.02), pr=(-10, 6, 0), cr=(-6, 6, 0), wh=(-24, 0, 0.40), wa=(-6, 74, 0), hl=(20, 10, 0.38)),
        29: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 8, "smirk"), (9, 24, "fierce"), (25, 29, "victory")]
    return a


# =================================================================== ATTACKS: SHIN AH-RIN (Violet Bell-Moon Assassin)
def shin_light(ch):
    return han_light(ch)


def shin_heavy(ch):
    return han_heavy(ch)


def shin_launcher(ch):
    return han_launcher(ch)


def shin_air(ch):
    return han_air(ch)


def shin_special(ch):
    n = 26
    a = Anim("special_1", n, 30)
    a.active = (6, 18)
    d = 0.62
    a.plant("l", -2, 16.0, ch.fl[0], ch.fl[1], yaw=ch.fl[2], yaw1=ch.fl[2] + 360.0, p_piv=14.0, piv_u0=0.25)
    a.plant("l", 20.0, 40, ch.fl[0], ch.fl[1] + d, yaw=ch.fl[2], hs=0.3, p_hs=12)
    a.plant("r", -2, 3.0, ch.fr[0], ch.fr[1], yaw=ch.fr[2], to=0.8, p_to=28.0, apex=0.14)
    a.plant("r", 20.5, 40, ch.fr[0], ch.fr[1] + d, yaw=ch.fr[2], hs=0.3, p_hs=12)
    P = ch.pel
    for f in range(n):
        if f <= 4:
            t = smooth_(f / 4.0)
            yaw, chy, pz = ch.pr[0] - 28 * t, ch.cr[0] - 40 * t, 0.0
        elif f <= 18:
            t = smooth_((f - 4) / 14.0)
            yaw = ch.pr[0] - 28 + t * (360.0 + 28)
            chy = ch.cr[0] - 40 + t * (360.0 + 40)
            pz = d * 0.85 * t
        else:
            t = smooth_((f - 18) / 7.0)
            yaw, chy = ch.pr[0] + 360.0, ch.cr[0] + 360.0
            pz = d * 0.85 + d * 0.15 * t
        arm = smooth_(min(1.0, max(0.0, (f - 2) / 4.0))) * (1.0 - smooth_(max(0.0, (f - 18) / 5.0)))
        K(a, ch, f, pel=(P[0], 0.74 if 3 <= f <= 20 else P[1], P[2] + pz),
          pr=(yaw, 14 * arm + ch.pr[1] * (1 - arm), 0), cr=(chy, 18 * arm + ch.cr[1] * (1 - arm), 0),
          wh=(-68 * arm + ch.wh[0] * (1 - arm), 6 * arm + ch.wh[1] * (1 - arm), 0.47 * arm + ch.wh[2] * (1 - arm)),
          hl=(68 * arm + ch.hl[0] * (1 - arm), 6 * arm + ch.hl[1] * (1 - arm), 0.47 * arm + ch.hl[2] * (1 - arm)),
          wa=(40 * arm, 10, 35 * arm))
    a.expr = [(0, 4, "smirk"), (5, 19, "fierce"), (20, 25, "smirk")]
    return a


def shin_super(ch):
    return han_super(ch)




# =================================================================== ATTACKS: SEO JI-YEON (Crescent Moon Halberdier)
def seo_light(ch):
    """Crescent Sweep Jab: crisp horizontal polearm snap."""
    return seol_light(ch)


def seo_heavy(ch):
    """Lunar Guillotine Cleave: towering overhead axe windup into armor-piercing vertical smash!"""
    n = 20
    a = Anim("attack_heavy", n, 30)
    a.active = (8, 12)
    feet0(a, ch, -2, 30)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.86, P[2] - 0.06), pr=(-34, -4, 0), cr=(-36, -12, 0), **two(ch, wh=(-28, 56, 0.42), hl=(-14, 48, 0.42))),
        9: dict(pel=(P[0], 0.76, P[2] + 0.14), pr=(24, 14, -2), cr=(34, 18, -2), hr=(-10, 4, 0), **two(ch, wh=(14, -24, 0.49), hl=(-4, -42, 0.47))),
        13: dict(pel=(P[0], 0.77, P[2] + 0.12), pr=(22, 12, -2), cr=(30, 14, -2), **two(ch, wh=(12, -32, 0.47), hl=(-6, -46, 0.45))),
        19: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "fierce"), (7, 14, "attack"), (15, 19, "fierce")]
    return a


def seo_launcher(ch):
    """Moon-Arc Uppercut: sweeping rising crescent axe lift."""
    return yeon_launcher(ch)


def seo_air(ch):
    """Falling Moon Cleave: descending midair halberd chop."""
    return yeon_air(ch)


def seo_special(ch):
    """Lunar Halberd Tempest: advancing 360-deg full-body crescent halberd whirlwind!"""
    return yeon_special(ch)


def seo_super(ch):
    """ECLIPSE GUILLOTINE EXECUTION: soaring crimson-silver crescent judgement smash!"""
    return yeon_super(ch)


# =================================================================== ATTACKS: SONG HA-EUN (Frost-Swan Fan & Jian Duelist)
def song_light(ch):
    """Frost Needle Thrust: rapid straight Jian sword flick with crane war-fan held high."""
    n = 14
    a = Anim("attack_light", n, 30)
    a.active = (4, 6)
    feet0(a, ch, -2, 24)
    P = ch.pel
    ky = {
        0: dict(),
        3: dict(pel=(P[0], 0.83, P[2] - 0.04), pr=(-34, 3, 0), cr=(-30, 4, 0), wh=(-38, -6, 0.38), wa=(-14, 18, 0), hl=(34, 24, 0.36)),
        5: dict(pel=(P[0], 0.82, P[2] + 0.12), pr=(14, 7, -1), cr=(22, 8, -1), hr=(-8, 2, 0), wh=(8, 6, 0.50), wa=(2, 8, 0), hl=(44, 30, 0.40)),
        8: dict(pel=(P[0], 0.83, P[2] + 0.07), pr=(8, 5, 0), cr=(14, 6, 0), wh=(4, 2, 0.46), wa=(0, 12, 0), hl=(38, 24, 0.38)),
        13: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 3, "smirk"), (4, 8, "fierce"), (9, 13, "smirk")]
    return a


def song_heavy(ch):
    """Crane-Wing Cross-Slash: wide Jian arc counterbalanced by sweeping war-fan flare!"""
    n = 20
    a = Anim("attack_heavy", n, 30)
    a.active = (7, 11)
    feet0(a, ch, -2, 30)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.81, P[2] - 0.05), pr=(-42, 4, 2), cr=(-46, 5, 3), wh=(-56, 20, 0.42), wa=(-46, 40, -18), hl=(44, 28, 0.40)),
        9: dict(pel=(P[0], 0.80, P[2] + 0.13), pr=(28, 8, -2), cr=(40, 10, -2), hr=(-12, 2, 0), wh=(34, -8, 0.49), wa=(38, 8, 22), hl=(-18, 22, 0.44)),
        13: dict(pel=(P[0], 0.82, P[2] + 0.09), pr=(22, 6, -1), cr=(32, 8, -1), wh=(38, -16, 0.46), wa=(44, -4, 18), hl=(16, 20, 0.40)),
        19: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 5, "smirk"), (6, 13, "attack"), (14, 19, "smirk")]
    return a


def song_launcher(ch):
    """Rising Swan Arc: graceful ascending Jian uppercut lifting target skyward."""
    return kang_launcher(ch)


def song_air(ch):
    """Falling Swan Slice: midair Jian slash with war-fan flared."""
    return kang_air(ch)


def song_special(ch):
    """Frost-Fan Crescent Gale: sweeps open painted war-fan forward unleashing an icy wind-blade projectile!"""
    n = 24
    a = Anim("special_1", n, 30)
    a.active = (8, 14)
    feet0(a, ch, -2, 36)
    P = ch.pel
    ky = {
        0: dict(),
        4: dict(pel=(P[0] - 0.02, 0.82, P[2] - 0.06), pr=(22, 4, -2), cr=(34, 4, -3), wh=(-44, -18, 0.40), wa=(-24, 34, 0), hl=(58, 34, 0.42)),
        9: dict(pel=(P[0], 0.83, P[2] + 0.10), pr=(-24, 6, 2), cr=(-36, 8, 2), hr=(10, 2, 0), wh=(-42, -14, 0.38), wa=(-18, 42, 0), hl=(-12, 16, 0.50)),
        13: dict(pel=(P[0], 0.84, P[2] + 0.11), pr=(-28, 6, 2), cr=(-40, 6, 2), hr=(12, 2, 0), wh=(-40, -10, 0.38), wa=(-16, 44, 0), hl=(-22, 8, 0.48)),
        18: dict(pel=(P[0], 0.84, P[2] + 0.04), pr=(-10, 4, 0), cr=(-12, 4, 0), wh=(-30, -18, 0.40), wa=(-8, 32, 0), hl=(16, 16, 0.40)),
        23: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "smirk"), (7, 16, "fierce"), (17, 23, "smirk")]
    return a


def song_super(ch):
    """SWAN-LOTUS TEMPEST DANCE: 30-frame wuxia 360-deg Jian & War-Fan whirlwind into lunging frost thrust!"""
    a = shin_special(ch)
    a.name = "super_art"
    a.active = (8, 22)
    return a


# =================================================================== ATTACKS: KWON YOO-JIN (Venom Mantis Cyber-Assassin)
def kwon_light(ch):
    return han_light(ch)


def kwon_heavy(ch):
    return han_heavy(ch)


def kwon_launcher(ch):
    return han_launcher(ch)


def kwon_air(ch):
    return han_air(ch)


def kwon_special(ch):
    """Venom Blink Cross-Slash: low-profile explosive ninja dash scissor-slashing through foes!"""
    return han_special(ch)


def kwon_super(ch):
    """EMERALD MANTIS GUILLOTINE: blistering 5-hit cyber-mantis twin-blade cyclone!"""
    return han_super(ch)


# =================================================================== ATTACKS: LIM DO-HEE (Crimson Lotus Spear Valkyrie)
def lim_light(ch):
    """Crimson Needle Thrust: blistering forward war-spear jab."""
    return seol_light(ch)


def lim_heavy(ch):
    """Blood-Lotus Cleave: sweeping long-reach war-spear slash."""
    return seol_heavy(ch)


def lim_launcher(ch):
    """Valkyrie Pole-Vault Lift: rising diagonal spear uppercut."""
    return seol_launcher(ch)


def lim_air(ch):
    """Diving Spear Skewer: downward angled aerial war-spear strike."""
    return seol_air(ch)


def lim_special(ch):
    """Crimson Javelin Throw: draws feathered iron javelin overhead & whips forward at blazing velocity!"""
    n = 24
    a = Anim("special_1", n, 30)
    a.active = (8, 14)
    feet0(a, ch, -2, 36)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.82, P[2] - 0.08), pr=(-46, -4, 3), cr=(-52, -8, 4), hr=(18, 2, 0),
                wh=(-48, 44, 0.40), wa=(-18, 42, 0), hl=(16, 16, 0.44), lm=(0.0,), wx=(0.0,)),
        9: dict(pel=(P[0], 0.80, P[2] + 0.14), pr=(28, 12, -2), cr=(38, 14, -2), hr=(-12, 2, 0),
                wh=(16, 14, 0.51), wa=(8, 4, 0), hl=(-22, -16, 0.40), lm=(0.0,), wx=(0.0,)),
        13: dict(pel=(P[0], 0.81, P[2] + 0.14), pr=(32, 12, -2), cr=(42, 12, -2), hr=(-14, 2, 0),
                 wh=(22, 4, 0.49), wa=(10, -4, 0), hl=(-26, -20, 0.38), lm=(0.0,), wx=(0.0,)),
        18: dict(pel=(P[0], 0.83, P[2] + 0.05), pr=(4, 5, 0), cr=(6, 5, 0),
                 wh=(-16, -24, 0.40), wa=(ch.ax0[0], ch.ax0[1], 0), hl=(0, -10, 0.42), lm=(0.6,), wx=(0.6,)),
        23: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "fierce"), (7, 16, "attack"), (17, 23, "fierce")]
    return a


def lim_super(ch):
    """VALKYRIE BLOOD-RAIN BARRAGE: surging imperial spear fury + javelin fan storm!"""
    return seol_super(ch)



# =================================================================== ATTACKS: JO A-YOUNG (Prism Moth Star-Mage)
def jo_light(ch):
    """Starlight Wand Flick: buoyant playful arc of prism dust."""
    return song_light(ch)


def jo_heavy(ch):
    """Moth-Wing Star Sweep: graceful spinning wand flourish scattering starlight."""
    return song_heavy(ch)


def jo_launcher(ch):
    """Rising Star-Bloom: whimsical upward star-scepter lift."""
    return kang_launcher(ch)


def jo_air(ch):
    """Flutter Star-Drop: airy midair diagonal wand slash."""
    return kang_air(ch)


def jo_special(ch):
    """Prism Starlight Cast: twirls Golden Star Scepter overhead and thrusts forward firing homing Star Orbs!"""
    n = 24
    a = Anim("special_1", n, 30)
    a.active = (8, 15)
    feet0(a, ch, -2, 36)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.87, P[2] - 0.06), pr=(-34, 2, 2), cr=(-36, 3, 3), hr=(10, 2, -2),
                wh=(-40, 38, 0.42), wa=(-14, 62, 0), hl=(36, 26, 0.38)),
        10: dict(pel=(P[0], 0.86, P[2] + 0.12), pr=(24, 6, -2), cr=(32, 8, -2), hr=(-10, 2, 2),
                 wh=(12, 18, 0.50), wa=(4, 14, 0), hl=(-18, 22, 0.40)),
        15: dict(pel=(P[0], 0.87, P[2] + 0.10), pr=(18, 4, -1), cr=(24, 6, -1),
                 wh=(16, 24, 0.48), wa=(8, 20, 0), hl=(-12, 18, 0.38)),
        23: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "smirk"), (7, 16, "attack"), (17, 23, "smirk")]
    return a


def jo_super(ch):
    """ASTRAL PRISM SUPERNOVA: radiant high-sky scepter invocation unleashing a barrage of prism stars!"""
    return kang_super(ch)


# =================================================================== ATTACKS: MOON GA-RAM (Obsidian Flame Greatsword Knight)
def moon_light(ch):
    """Ember Cross-Cut: forceful forward diagonal greatsword slash."""
    return yeon_light(ch)


def moon_heavy(ch):
    """Infernal Overhead Flamberge Cleave: towering two-handed molten greatsword slam!"""
    return seo_heavy(ch)


def moon_launcher(ch):
    """Volcanic Rising Fang: earth-ripping ascending flame greatsword uppercut!"""
    return yeon_launcher(ch)


def moon_air(ch):
    """Meteor Flame Drop: heavy downward aerial greatsword chop."""
    return yeon_air(ch)


def moon_special(ch):
    """Magma Ground-Wave: drives molten Flamberge into the earth sending a roaring Flame Wave across the floor!"""
    n = 26
    a = Anim("special_1", n, 30)
    a.active = (10, 17)
    feet0(a, ch, -2, 38)
    P = ch.pel
    ky = {
        0: dict(),
        6: dict(pel=(P[0], 0.84, P[2] - 0.08), pr=(-40, -6, 2), cr=(-44, -10, 3), hr=(14, 2, 0),
                **two(ch, wh=(-28, 48, 0.42), wa=(-6, 56, 0))),
        11: dict(pel=(P[0], 0.72, P[2] + 0.14), pr=(30, 18, -2), cr=(38, 22, -2), hr=(-12, 4, 0),
                 **two(ch, wh=(18, -28, 0.49), wa=(6, -34, 0))),
        16: dict(pel=(P[0], 0.73, P[2] + 0.13), pr=(28, 16, -2), cr=(34, 20, -2),
                 **two(ch, wh=(20, -32, 0.48), wa=(8, -38, 0))),
        21: dict(pel=(P[0], 0.80, P[2] + 0.05), pr=(6, 8, 0), cr=(8, 8, 0),
                 **two(ch, wh=(-12, -24, 0.42), wa=(-10, -20, 0))),
        25: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "smirk"), (7, 17, "attack"), (18, 25, "smirk")]
    return a


def moon_super(ch):
    """CATACLYSM FLAMBERGE ECLIPSE: armored twin-cleave inferno rampage!"""
    return yeon_super(ch)


# =================================================================== ATTACKS: JANG SO-YEON (Solar Talwar Temple Dancer)
def jang_light(ch):
    """Sun-Flick Cut: blazing low-stance scimitar riposte."""
    return song_light(ch)


def jang_heavy(ch):
    """Solar Scimitar Arc: wide acrobatic crouched talwar sweep!"""
    return song_heavy(ch)


def jang_launcher(ch):
    """Rising Sunburst Upper: vaulting upward curved talwar cut."""
    return shin_launcher(ch)


def jang_air(ch):
    """Golden Crescent Dive: spinning aerial talwar slash."""
    return shin_air(ch)


def jang_special(ch):
    """Mirage Sun-Dancer Cyclone: blinding low-profile spinning scimitar rush through foes!"""
    return shin_special(ch)


def jang_super(ch):
    """SURYA CHAKRA TEMPEST: dazzling multi-slash solar sword-dance inferno!"""
    return shin_super(ch)


# =================================================================== ATTACKS: YOO EUN-CHAE (Ivory Winged-Heel Recurve Archer)
def yoo_light(ch):
    """Wing-Step Bow Snap: swift close-quarters bow-limb whip & arrow jab."""
    return song_light(ch)


def yoo_heavy(ch):
    """Seraphim Point-Blank Shot: steps back, draws recurve bow to full tension & fires a piercing golden shaft!"""
    n = 20
    a = Anim("attack_heavy", n, 30)
    a.active = (8, 13)
    feet0(a, ch, -2, 30)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.83, P[2] - 0.08), pr=(-44, 2, 1), cr=(-40, 2, 1), hr=(22, 2, 0),
                wh=(-52, 22, 0.30), wa=(4, 4, 0), hl=(8, 18, 0.50)),
        9: dict(pel=(P[0], 0.84, P[2] - 0.02), pr=(-34, 4, 0), cr=(-28, 4, 0), hr=(18, 2, 0),
                wh=(-18, 20, 0.44), wa=(2, 2, 0), hl=(12, 22, 0.50)),
        14: dict(pel=(P[0], 0.84, P[2] - 0.04), pr=(-30, 3, 0), cr=(-24, 3, 0),
                 wh=(-28, 14, 0.38), wa=(4, 4, 0), hl=(10, 16, 0.48)),
        19: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 5, "neutral"), (6, 13, "fierce"), (14, 19, "neutral")]
    return a


def yoo_launcher(ch):
    """Hermes Rising Kick-Shot: graceful ascending bow-arc anti-air strike."""
    return kang_launcher(ch)


def yoo_air(ch):
    """Skyward Feather Volley: poised aerial angled bow shot."""
    return kang_air(ch)


def yoo_special(ch):
    """Ivory Piercing Arrow: full Olympic recurve bow draw loosing an armor-piercing golden shaft!"""
    n = 24
    a = Anim("special_1", n, 30)
    a.active = (8, 15)
    feet0(a, ch, -2, 36)
    P = ch.pel
    ky = {
        0: dict(),
        6: dict(pel=(P[0], 0.82, P[2] - 0.10), pr=(-50, 2, 2), cr=(-48, 2, 2), hr=(26, 2, 0),
                wh=(-58, 24, 0.28), wa=(2, 4, 0), hl=(6, 18, 0.52)),
        10: dict(pel=(P[0], 0.84, P[2] - 0.01), pr=(-36, 4, 0), cr=(-32, 4, 0), hr=(18, 2, 0),
                 wh=(-12, 22, 0.45), wa=(2, 2, 0), hl=(10, 24, 0.51)),
        15: dict(pel=(P[0], 0.84, P[2] - 0.03), pr=(-32, 3, 0), cr=(-26, 3, 0),
                 wh=(-24, 16, 0.40), wa=(4, 4, 0), hl=(10, 18, 0.49)),
        23: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 6, "neutral"), (7, 16, "fierce"), (17, 23, "neutral")]
    return a


def yoo_super(ch):
    """SERAPHIM ARROW RAIN: rapid multi-draw celestial archery barrage firing armor-piercing fan volleys!"""
    n = 30
    a = Anim("super_art", n, 30)
    a.active = (7, 24)
    feet0(a, ch, -2, 44)
    P = ch.pel
    ky = {
        0: dict(),
        5: dict(pel=(P[0], 0.81, P[2] - 0.08), pr=(-48, 2, 2), cr=(-46, 2, 2), hr=(24, 2, 0),
                wh=(-56, 26, 0.28), wa=(2, 16, 0), hl=(6, 26, 0.51)),
        9: dict(pel=(P[0], 0.84, P[2] + 0.02), pr=(-34, 4, 0), cr=(-30, 4, 0), hr=(16, 2, 0),
                wh=(-14, 26, 0.44), wa=(2, 14, 0), hl=(10, 30, 0.51)),
        13: dict(pel=(P[0], 0.81, P[2] - 0.08), pr=(-48, 2, 2), cr=(-46, 2, 2), hr=(24, 2, 0),
                 wh=(-56, 20, 0.28), wa=(2, 2, 0), hl=(6, 18, 0.51)),
        17: dict(pel=(P[0], 0.84, P[2] + 0.04), pr=(-34, 4, 0), cr=(-30, 4, 0), hr=(16, 2, 0),
                 wh=(-12, 18, 0.45), wa=(2, 0, 0), hl=(10, 20, 0.51)),
        21: dict(pel=(P[0], 0.82, P[2] - 0.06), pr=(-48, 2, 2), cr=(-46, 2, 2), hr=(24, 2, 0),
                 wh=(-56, 24, 0.28), wa=(2, 10, 0), hl=(6, 22, 0.51)),
        24: dict(pel=(P[0], 0.84, P[2] + 0.05), pr=(-32, 4, 0), cr=(-28, 4, 0), hr=(16, 2, 0),
                 wh=(-10, 22, 0.46), wa=(2, 8, 0), hl=(10, 24, 0.51)),
        29: dict(),
    }
    for f, o in ky.items():
        K(a, ch, f, **o)
    a.expr = [(0, 5, "fierce"), (6, 25, "attack"), (26, 29, "neutral")]
    return a


BUILDERS = {
    "baek_yeonhwa": BUILDERS_COMMON + [yeon_light, yeon_heavy, yeon_launcher, yeon_air, yeon_special, yeon_super],
    "yoon_seolrin": BUILDERS_COMMON + [seol_light, seol_heavy, seol_launcher, seol_air, seol_special, seol_super],
    "han_chaeryeon": BUILDERS_COMMON + [han_light, han_heavy, han_launcher, han_air, han_special, han_super],
    "ryu_seolah": BUILDERS_COMMON + [ryu_light, ryu_heavy, ryu_launcher, ryu_air, ryu_special, ryu_super],
    "kang_yeseul": BUILDERS_COMMON + [kang_light, kang_heavy, kang_launcher, kang_air, kang_special, kang_super],
    "shin_ahrin": BUILDERS_COMMON + [shin_light, shin_heavy, shin_launcher, shin_air, shin_special, shin_super],
    "seo_jiyeon": BUILDERS_COMMON + [seo_light, seo_heavy, seo_launcher, seo_air, seo_special, seo_super],
    "song_haeun": BUILDERS_COMMON + [song_light, song_heavy, song_launcher, song_air, song_special, song_super],
    "kwon_yoojin": BUILDERS_COMMON + [kwon_light, kwon_heavy, kwon_launcher, kwon_air, kwon_special, kwon_super],
    "lim_dohee": BUILDERS_COMMON + [lim_light, lim_heavy, lim_launcher, lim_air, lim_special, lim_super],
    "jo_ayoung": BUILDERS_COMMON + [jo_light, jo_heavy, jo_launcher, jo_air, jo_special, jo_super],
    "moon_garam": BUILDERS_COMMON + [moon_light, moon_heavy, moon_launcher, moon_air, moon_special, moon_super],
    "jang_soyeon": BUILDERS_COMMON + [jang_light, jang_heavy, jang_launcher, jang_air, jang_special, jang_super],
    "yoo_eunchae": BUILDERS_COMMON + [yoo_light, yoo_heavy, yoo_launcher, yoo_air, yoo_special, yoo_super],
}
