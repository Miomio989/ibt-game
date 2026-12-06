"""
Motion kit: authoring tracks, foot-contact scheduler, gait generator, build / QC / export for motion_core.

An `Anim` is authored from sparse, strong key poses on a few high-level channels (PCHIP, no overshoot):
  pel (x,y,z)          pelvis joint position (y is auto-lowered by the planted legs' reach)
  pr / cr / hr         pelvis / chest / head orientation (yaw, lean, side)
  wa (az, el, roll)    weapon axis in the chest frame (+roll about the shaft = blade orientation)
  wh (az, el, r)       right-fist grip point, polar around the right shoulder in the chest frame (r <= 0.48 m)
  lg (s)               distance of the left fist from the right fist along the shaft
  lm (0..1)            left-hand grip mix (1 = on the shaft, 0 = free hand)
  hl (az, el, r)       free left hand, polar around the left shoulder
  hlf (flex, roll)     free left hand curl / palm roll
Feet are authored as contact schedules (Plant), swings are auto-generated (or keyed for kicks).
"""
import json
import math
import os

import numpy as np
from scipy.interpolate import PchipInterpolator

from motion_core import (D2R, R2D, HEEL, TOE, ANKLE_H, BONE_ORDER_DYN, Rig, Solver, Rx, Ry, R_euler, R_angle, euler_R,
                         simulate_secondary, slerp_R, export_bvh, unit)

DEFAULTS = dict(
    pel=(0.0, 0.86, 0.0), pr=(0.0, 0.0, 0.0), cr=(0.0, 0.0, 0.0), hr=(0.0, 0.0, 0.0),
    wa=(0.0, 80.0, 0.0), wh=(-20.0, -35.0, 0.30), lg=(0.45,), lm=(0.0,), hl=(20.0, -30.0, 0.30), hlf=(14.0, 0.0), wx=(0.0,),
)


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


class Track:
    def __init__(self, keys, n, loop, travel=None, name=""):
        if loop:
            keys = {(f if f < n - 1e-9 else f - n): v for f, v in sorted(keys.items(), reverse=True)}
        ks = sorted(keys.items())
        self.n, self.loop = n, loop
        fr = np.array([k for k, _ in ks], float)
        val = np.array([np.atleast_1d(np.asarray(v, float)) for _, v in ks])
        if loop and len(fr) >= 1:
            fr = np.concatenate([fr - n, fr, fr + n])
            val = np.concatenate([val, val, val])
        self.single = len(fr) == 1
        self.fr, self.val = fr, val
        self.f = None if self.single else [PchipInterpolator(fr, val[:, j]) for j in range(val.shape[1])]

    def __call__(self, t):
        if self.single:
            return self.val[0].copy()
        t = min(max(t, self.fr[0]), self.fr[-1])
        return np.array([float(f(t)) for f in self.f])


class Plant:
    def __init__(self, t0, t1, x, z, yaw=0.0, hs=0.0, to=0.0, p_hs=10.0, p_to=30.0, y=0.0, hs_toe=False,
                 apex=0.10, keys=None, ease=1.0, yaw1=None, p_piv=14.0, piv_u0=0.0):
        self.t0, self.t1, self.x, self.z, self.yaw = t0, t1, x, z, yaw
        self.hs, self.to, self.p_hs, self.p_to, self.y, self.hs_toe = hs, to, p_hs, p_to, y, hs_toe
        self.apex, self.keys, self.ease = apex, keys, ease    # swing that FOLLOWS this plant
        self.yaw1, self.p_piv, self.piv_u0 = yaw1, p_piv, piv_u0

    def shifted(self, dt, dx, dz):
        q = Plant(self.t0 + dt, self.t1 + dt, self.x + dx, self.z + dz, self.yaw, self.hs, self.to, self.p_hs, self.p_to,
                  self.y, self.hs_toe, self.apex, self.keys, self.ease, self.yaw1, self.p_piv, self.piv_u0)
        if self.keys:
            q.keys = [(k[0] + dt, (k[1][0] + dx, k[1][1], k[1][2] + dz), k[2], k[3]) for k in self.keys]
        return q

    def pose(self, u):
        if self.yaw1 is not None:        # pivot turn on the ball of the foot (contact point fixed, heel lifted)
            u2 = min(1.0, max(0.0, (u - self.piv_u0) / max(1e-6, 1 - self.piv_u0)))
            yw = (self.yaw + (self.yaw1 - self.yaw) * smooth(u2)) * D2R
            R = Ry(yw) @ Rx(self.p_piv * smooth(u / max(self.piv_u0, 1e-3)) * D2R)
            T0 = np.array([self.x, ANKLE_H + self.y, self.z]) + Ry(self.yaw * D2R) @ TOE
            return T0 - R @ TOE, R
        yaw = self.yaw * D2R
        Ry_ = Ry(yaw)
        A0 = np.array([self.x, ANKLE_H + self.y, self.z])
        if self.hs > 0 and u < self.hs:
            k = smooth(u / self.hs)
            if self.hs_toe:
                p = self.p_hs * (1 - k) * D2R
                R = Ry_ @ Rx(p)
                piv = A0 + Ry_ @ TOE
                return piv - R @ TOE, R
            p = -self.p_hs * (1 - k) * D2R
            R = Ry_ @ Rx(p)
            return (A0 + Ry_ @ HEEL) - R @ HEEL, R
        if self.to > 0 and u > 1 - self.to:
            k = smooth((u - (1 - self.to)) / self.to)
            R = Ry_ @ Rx(self.p_to * k * D2R)
            return (A0 + Ry_ @ TOE) - R @ TOE, R
        return A0, Ry_


class FootTrack:
    def __init__(self, plants, n, loop, travel=(0.0, 0.0)):
        ext = []
        for k in ((-1, 0, 1) if loop else (0,)):
            for p in plants:
                ext.append(p.shifted(k * n, k * travel[0], k * travel[1]) if k else p)
        self.pl = sorted(ext, key=lambda p: p.t0)

    def at(self, t):
        pl = self.pl
        if t < pl[0].t0:
            A, R = pl[0].pose(0.0)
            return dict(A=A, R=R, planted=True)
        for j, p in enumerate(pl):
            if p.t0 <= t <= p.t1:
                u = (t - p.t0) / max(1e-6, p.t1 - p.t0)
                A, R = p.pose(u)
                return dict(A=A, R=R, planted=True)
            if j + 1 < len(pl) and p.t1 < t < pl[j + 1].t0:
                q = pl[j + 1]
                Aa, Ra = p.pose(1.0)
                Ab, Rb = q.pose(0.0)
                u = (t - p.t1) / (q.t0 - p.t1)
                if p.keys:
                    ts = [p.t1] + [k[0] for k in p.keys] + [q.t0]
                    pos = [Aa] + [np.array(k[1], float) for k in p.keys] + [Ab]
                    yw = [math.atan2(Ra[0, 2], Ra[2, 2])] + [k[2] * D2R for k in p.keys] + [math.atan2(Rb[0, 2], Rb[2, 2])]
                    pt = [math.asin(max(-1, min(1, -Ra[1, 2]))) ] + [k[3] * D2R for k in p.keys] + [math.asin(max(-1, min(1, -Rb[1, 2])))]
                    # Rx(p) puts R[1,2] = -sin(p)
                    pos = np.array(pos)
                    A = np.array([float(PchipInterpolator(ts, pos[:, c])(t)) for c in range(3)])
                    yy = float(PchipInterpolator(ts, np.unwrap(yw))(t))
                    pp = float(PchipInterpolator(ts, pt)(t))
                    R_ = Ry(yy) @ Rx(pp)
                    A[1] = max(A[1], -min((R_ @ TOE)[1], (R_ @ HEEL)[1]))
                    return dict(A=A, R=R_, planted=False)
                s = smooth(u ** p.ease) if p.ease != 1.0 else smooth(u)
                A = Aa + (Ab - Aa) * s
                A[1] = Aa[1] + (Ab[1] - Aa[1]) * smooth(u) + p.apex * math.sin(math.pi * u ** 0.85)
                R_ = slerp_R(Ra, Rb, smooth(u))
                A[1] = max(A[1], -min((R_ @ TOE)[1], (R_ @ HEEL)[1]))
                return dict(A=A, R=R_, planted=False)
        A, R = pl[-1].pose(1.0)
        return dict(A=A, R=R, planted=True)


class Anim:
    def __init__(self, name, n, fps, loop=False, travel=(0.0, 0.0), loop_start=0, grounded=True, rel_height=False):
        self.name, self.n, self.fps, self.loop = name, n, fps, loop
        self.travel = travel                # per-cycle pelvis travel (x, z) for looped locomotion
        self.loop_start = loop_start
        self.keys = {k: {} for k in DEFAULTS}
        self.feet = {"r": [], "l": []}
        self.expr = []                      # (f0, f1, name)
        self.active = None                  # (first, last) damaging frames
        self.events = {}
        self.rel_height = rel_height        # airborne states: sprite keeps the pelvis at standing height (game physics = height)
        self.air = {}                       # frame -> True when pelvis y is unconstrained

    def key(self, f, **kw):
        for k, v in kw.items():
            self.keys[k][f] = v
        return self

    def plant(self, side, *a, **kw):
        self.feet[side].append(Plant(*a, **kw))
        return self


def walk_cycle(a, D, w=0.15, duty=0.62, yaw_out=7.0, apex=0.09, p_hs=12.0, p_to=30.0, y_mid=0.855, y_flight=0.835,
               sway=0.02, pel_yaw=7.0, ch_yaw=-9.0, lean=3.0, phase=0.0, z0=0.0, back=False, hs=0.16, to=0.22, bp=0.0, bc=0.0, bh=0.0, py=0.0):
    """Symmetric 2-step cycle.  D = pelvis travel per cycle (m, +forward).  Fills feet + pelvis + trunk tracks."""
    n = a.n
    S = duty * n
    zr = z0 + D * (phase + S / 2) / n
    zl = z0 + D * (phase + n / 2 + S / 2) / n
    a.plant("r", phase, phase + S, -w, zr, yaw=-yaw_out, hs=hs, to=to, p_hs=p_hs, p_to=p_to, hs_toe=back, apex=apex)
    a.plant("l", phase + n / 2, phase + n / 2 + S, w, zl, yaw=yaw_out, hs=hs, to=to, p_hs=p_hs, p_to=p_to, hs_toe=back, apex=apex)
    for k in range(0, 2 * 8 + 1):
        t = k * n / 16.0
        ph = 2 * math.pi * (t - phase) / n
        mid = 4 * math.pi * (t - phase - S / 2) / n
        yv = y_mid + (y_flight - y_mid) * (1 - math.cos(mid)) / 2
        a.key(t if k < 16 else n, pel=(-sway * math.cos(2 * math.pi * (t - phase - S / 2) / n), yv, 0.0 * z0),
              pr=(bp + pel_yaw * math.cos(ph) * (-1 if back else 1), lean, 0.0), hr=(bh - (bp + pel_yaw * math.cos(ph)) * 0.0, 0.0, 0.0),
              cr=(bc + ch_yaw * math.cos(ph) * (-1 if back else 1), lean + 1.0, 0.0))


# ----------------------------------------------------------------------------- build
def evaluate_channels(a, i):
    n = a.n
    out = {}
    for k, kk in a.keys.items():
        if kk:
            out[k] = Track(kk, n, a.loop)(i) if not hasattr(a, "_tr") else a._tr[k](i)
        else:
            out[k] = np.array(DEFAULTS[k], float)
    return out


def build_anim(rig, solver, a, secondary=True):
    n = a.n
    a._tr = {k: (Track(kk, n, a.loop) if kk else None) for k, kk in a.keys.items()}
    for side, rk in getattr(a, "rel_keys", {}).items():       # body-frame leg keys (spins, leaps) -> world keys
        pl = sorted(a.feet[side], key=lambda p: p.t0)
        t_first = min(k_[0] for k_ in rk)
        prev = [p for p in pl if p.t1 < t_first][-1]
        conv = []
        for (f, mode, off, yr, pitch) in rk:
            pp = a._tr["pel"](f)
            yw = float(a._tr["pr"](f)[0]) * D2R
            xz = Ry(yw) @ np.array([off[0], 0.0, off[2]])
            y_ = off[1] + (pp[1] if mode == "relp" else 0.0)
            conv.append((f, (pp[0] + xz[0], max(0.12, y_), pp[2] + xz[2]), float(a._tr["pr"](f)[0]) + yr, pitch))
        prev.keys = conv
    feet = {s: FootTrack(a.feet[s], n, a.loop, a.travel) for s in ("r", "l")}
    frames = []
    for i in range(n):
        ch = {k: (a._tr[k](i) if a._tr[k] is not None else np.array(DEFAULTS[k], float)) for k in a.keys}
        pel = ch["pel"].copy()
        if a.loop:
            pel[0] += a.travel[0] * i / n
            pel[2] += a.travel[1] * i / n
        fr, fl = feet["r"].at(float(i)), feet["l"].at(float(i))
        if a.air.get(i):
            fr["planted"] = fl["planted"] = False
        wpn = dict(axis=tuple(ch["wa"]), hand=tuple(ch["wh"]), lgrip=float(ch["lg"][0]), lm=float(ch["lm"][0]), wx=float(ch["wx"][0]),
                   hand_l=tuple(ch["hl"]), hand_l_flex=float(ch["hlf"][0]), hand_l_roll=float(ch["hlf"][1]))
        tg = dict(pel=pel, pel_rot=tuple(ch["pr"]), ch_rot=tuple(ch["cr"]), hd_rot=tuple(ch["hr"]), foot_r=fr, foot_l=fl, wpn=wpn)
        res = solver.solve(tg)
        res["targets"] = tg
        frames.append(res)
    if secondary:
        sec = simulate_secondary(rig, frames, a.fps, a.loop)
        for f, s in zip(frames, sec):
            f["rot"].update(s)
    return frames


# ----------------------------------------------------------------------------- QC
def qc_anim(rig, a, frames):
    """Returns dict of metrics + list of warnings."""
    idx = rig.idx
    n = len(frames)
    W = []
    m = {}
    toe_h = {s: [] for s in "rl"}
    heel_h = {s: [] for s in "rl"}
    for f in frames:
        Rw, Pw = rig.fk(f["rot"], f["root_pos"], f["heading"])
        f["Rw"], f["Pw"] = Rw, Pw
        for s in "rl":
            fi = idx["foot_" + s]
            toe_h[s].append(Pw[fi] + Rw[fi] @ TOE)
            heel_h[s].append(Pw[fi] + Rw[fi] @ HEEL)
    # sole penetration (grounded frames only)
    minsole = min(min(p[1] for p in toe_h[s] + heel_h[s]) for s in "rl")
    m["min_sole_y_mm"] = round(minsole * 1000, 1)
    if minsole < -0.006 and not a.rel_height:
        W.append(f"sole penetrates floor by {-minsole * 1000:.1f} mm")
    # foot slide: contact points (y<4mm) must not move in world between consecutive frames
    slide = 0.0
    for s in "rl":
        for pts in (toe_h[s], heel_h[s]):
            for i in range(n - 1):
                if a.air.get(i) or a.air.get(i + 1):
                    continue
                if pts[i][1] < 0.004 and pts[i + 1][1] < 0.004 and frames[i]["targets"]["foot_" + s]["planted"] \
                        and frames[i + 1]["targets"]["foot_" + s]["planted"]:
                    d = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][2] - pts[i][2])
                    if a.loop and False:
                        pass
                    slide = max(slide, d)
    m["max_contact_slide_mm"] = round(slide * 1000, 2)
    if slide > 0.006:
        W.append(f"foot slide {slide * 1000:.1f} mm/frame")
    # IK reach
    rl = max(max(f["diag"].get("reach_err_r", 0), f["diag"].get("reach_err_l", 0)) for f in frames)
    ra = max(f["diag"].get("arm_reach_err_l", 0) for f in frames)
    m["max_leg_reach_err_mm"], m["max_arm_reach_err_mm"] = round(rl * 1000, 1), round(ra * 1000, 1)
    if rl > 0.012:
        W.append(f"leg IK out of reach {rl * 1000:.0f} mm")
    if ra > 0.03:
        W.append(f"left fist detached from shaft {ra * 1000:.0f} mm")
    # pelvis lowered by solver
    low = max(f["diag"]["py_req"] - f["diag"]["py_used"] for f in frames)
    m["max_pelvis_lowered_mm"] = round(low * 1000, 1)
    # ROM
    knee = max(max(f["diag"]["knee_r"], f["diag"]["knee_l"]) for f in frames)
    elb = max(max(f["diag"]["elbow_r"], f["diag"]["elbow_l"]) for f in frames)
    wr = max(f["diag"]["wrist_r"] for f in frames)
    wl = max(f["diag"].get("wrist_l", 0) for f in frames)
    sl = max(f["diag"]["grip_slack"] for f in frames)
    tw = max(abs(f["diag"]["spine_twist"]) for f in frames)
    m.update(max_knee_flex=round(knee, 1), max_elbow=round(elb, 1), max_wrist_r=round(wr, 1), max_wrist_l=round(wl, 1),
             max_grip_slack=round(sl, 1), max_spine_twist=round(tw, 1))
    if knee > 150:
        W.append(f"knee flex {knee:.0f} deg")
    if sl > 40:
        W.append(f"grip slack {sl:.0f} deg")
    if tw > 75:
        W.append(f"spine twist {tw:.0f} deg")
    # hyper-extension: elbow / knee local rotation sign
    hk = max(max(f["rot"]["shin_r"][0], f["rot"]["shin_l"][0]) * -1 for f in frames)
    he = max(max(f["rot"]["forearm_r"][0], f["rot"]["forearm_l"][0]) for f in frames)
    if hk > 6:
        W.append(f"knee hyperextension {hk:.0f} deg")
    # angular speed of main joints (world orientation delta between frames, deg/s)
    mx = 0.0
    for b in ("chest", "head", "thigh_r", "thigh_l", "pelvis"):
        for i in range(n - 1 + (1 if a.loop else 0)):
            j = (i + 1) % n
            d = R_angle(frames[i]["Rw"][idx[b]].T @ frames[j]["Rw"][idx[b]]) * a.fps
            mx = max(mx, d)
    m["max_body_ang_speed_dps"] = round(mx, 0)
    # loop seam
    if a.loop:
        seam = max(abs(np.array(frames[0]["rot"][b]) - np.array(frames[-1]["rot"][b])).max() for b in ("pelvis", "chest", "thigh_r", "thigh_l", "upper_arm_r"))
        m["loop_seam_deg"] = round(float(seam), 1)
    # weapon tip reach
    return m, W


def weapon_tip(frames_i, char_id, rig):
    Rw, Pw = frames_i["Rw"], frames_i["Pw"]
    wi = rig.idx["weapon_root"]
    tips = {
        "baek_yeonhwa": np.array([0.60, 0.06, 0.0]),
        "yoon_seolrin": np.array([0.04, 1.49, 0.0]),
        "han_chaeryeon": np.array([0.0, -0.18, 0.08]),
        "ryu_seolah": np.array([0.0, 1.02, 0.0]),
        "kang_yeseul": np.array([-0.04, 0.96, 0.0]),
        "shin_ahrin": np.array([-0.24, 0.16, 0.0]),
        "seo_jiyeon": np.array([0.0, 1.15, 0.0]),
        "song_haeun": np.array([0.0, 0.94, 0.0]),
        "kwon_yoojin": np.array([0.0, -0.26, 0.12]),
        "lim_dohee": np.array([0.0, 1.44, 0.0]),
        "jo_ayoung": np.array([0.0, 0.78, 0.0]),
        "moon_garam": np.array([0.0, 1.42, 0.0]),
        "jang_soyeon": np.array([0.0, 1.08, 0.0]),
        "yoo_eunchae": np.array([0.0, 0.72, 0.0]),
        "heo_jihye": np.array([0.0, 0.96, 0.0]),
        "cha_hyejin": np.array([0.0, 1.04, 0.0]),
        "oh_seryeong": np.array([0.0, 1.38, 0.0]),
    }
    loc = tips.get(char_id, np.array([0.0, 0.60, 0.0]))
    return Pw[wi] + Rw[wi] @ loc


# ----------------------------------------------------------------------------- export
def save_motion(rig, a, frames, out_dir, char_id):
    os.makedirs(out_dir, exist_ok=True)
    idx = rig.idx
    fr_out = []
    hs = np.degrees(np.unwrap(np.radians([f["heading"] for f in frames])))
    for i, f in enumerate(frames):
        fr_out.append({
            "root": [round(float(v), 5) for v in (f["root_pos"] + np.array([0, rig.pelvis_h, 0]))],
            "heading": round(float(hs[i]), 3),
            "rot": {b: [round(float(x), 3) for x in f["rot"].get(b, (0.0, 0.0, 0.0))] for b in rig.names},
            "contact": {s: bool(f["targets"]["foot_" + s]["planted"]) for s in "rl"},
        })
    doc = {"format": "ibt-motion-1", "character": char_id, "name": a.name, "fps": a.fps, "loop": a.loop, "loop_start": a.loop_start,
           "frames": len(frames), "travel_xz_per_cycle": list(a.travel), "active_frames": list(a.active) if a.active else None,
           "events": a.events, "rel_height": a.rel_height, "euler": "R=Rz*Ry*Rx degrees; root = pelvis joint world position (m); "
           "heading = world yaw of the pelvis (deg, applied as root Y rotation)", "expr": [list(e) for e in a.expr], "data": fr_out}
    with open(os.path.join(out_dir, a.name + ".json"), "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    export_bvh(rig, frames, a.fps, os.path.join(out_dir, a.name + ".bvh"))
