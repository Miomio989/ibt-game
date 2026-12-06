"""
Immortal Blades Tournament - Motion core (v1): "mocap-grade" procedural motion synthesis.

The old moveset was per-bone Euler sine/keyframe work.  This module replaces it with a physically-constrained
character solver that works the way a motion-capture clean-up / retarget rig does:

  * Everything is authored as WORLD-SPACE TARGETS (pelvis path, trunk/head orientation, foot contact schedule,
    weapon grip + axis + blade roll, rear-hand slide along the shaft) - never as raw joint angles.
  * Legs: analytic 2-bone IK with a true knee hinge; planted feet are pinned in the world (heel-strike / flat /
    toe-off roll about the real heel & toe points); pelvis height is solved from the reach of the planted legs, so
    feet can neither glide, float nor sink.
  * Spine: twist/lean is distributed over spine_lower/chest (45/55) and neck/head (40/60) like a mocap spine.
  * Arms: shoulder girdle (shrug/protraction) + 2-bone IK with a hinge elbow; the weapon grip attaches the right
    fist, the left fist slides along the real shaft axis; wrist swing is limited, surplus goes to the grip slack.
  * Secondary motion (hair, coat tails, skirt, tassel) is integrated with damped spring-pendulums driven by the real
    base accelerations of the animation (looped animations are pre-rolled so cycles are seamless).
  * Output: per-animation JSON motion data + BVH (30 bones, cm units); QC lives in motion_qc.py.

Conventions (character space = animation world): +Y up, +Z forward (towards the opponent), +X = character's LEFT.
Euler triples are degrees, R = Rz @ Ry @ Rx (identical to engine3d.mat4_euler_xyz).
Trunk/head orientation triples are (yaw, lean, side): yaw>0 turns toward the character's left, lean>0 bends
forward, side>0 leans to the character's right (weapon side).
"""
import json
import math

import numpy as np

D2R = math.pi / 180.0
R2D = 180.0 / math.pi
G = np.array([0.0, -9.81, 0.0])


# ----------------------------------------------------------------------------- math
def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def euler_R(rx, ry, rz):
    """degrees -> Rz@Ry@Rx"""
    return Rz(rz * D2R) @ Ry(ry * D2R) @ Rx(rx * D2R)


def R_euler(R):
    """Rz@Ry@Rx -> degrees (rx, ry, rz)."""
    sy = max(-1.0, min(1.0, -R[2, 0]))
    ry = math.asin(sy)
    if abs(sy) < 0.99999:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rz = 0.0
        rx = math.atan2(-R[1, 2], R[1, 1]) if sy > 0 else math.atan2(R[1, 2], -R[1, 1])
    return np.array([rx, ry, rz]) * R2D


def unit(v, fb=(0.0, 1.0, 0.0)):
    n = np.linalg.norm(v)
    return np.array(fb, float) if n < 1e-9 else v / n


def axis_angle(axis, ang):
    a = unit(np.asarray(axis, float))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def rot_between(a, b):
    a, b = unit(a), unit(b)
    d = float(np.clip(a @ b, -1, 1))
    if d > 1 - 1e-10:
        return np.eye(3)
    if d < -1 + 1e-10:
        p = unit(np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0]))
        return axis_angle(p, math.pi)
    return axis_angle(np.cross(a, b), math.acos(d))


def R_to_rotvec(R):
    c = float(np.clip((np.trace(R) - 1) * 0.5, -1, 1))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if math.pi - ang < 1e-5:
        w, v = np.linalg.eigh((R + R.T) * 0.5)
        return v[:, np.argmax(w)] * ang
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return ax * ang


def rotvec_to_R(v):
    a = np.linalg.norm(v)
    return np.eye(3) if a < 1e-12 else axis_angle(v / a, a)


def R_scale(R, f):
    return rotvec_to_R(R_to_rotvec(R) * f)


def R_angle(R):
    return math.acos(float(np.clip((np.trace(R) - 1) * 0.5, -1, 1))) * R2D


def R_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp_R(Ra, Rb, t):
    qa, qb = R_to_quat(Ra), R_to_quat(Rb)
    d = float(qa @ qb)
    if d < 0:
        qb, d = -qb, -d
    if d > 0.9995:
        q = qa + (qb - qa) * t
    else:
        th = math.acos(d)
        q = (math.sin((1 - t) * th) * qa + math.sin(t * th) * qb) / math.sin(th)
    return quat_to_R(q)


def frame_from(dir_, hint):
    """Orthonormal frame (columns X,Y,Z) with Y = dir and X as close to hint as possible."""
    y = unit(dir_)
    x = hint - (hint @ y) * y
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0]) - y[0] * y
        if np.linalg.norm(x) < 1e-6:
            x = np.array([0, 0, 1.0]) - y[2] * y
    x = unit(x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def trunk_R(yaw, lean, side):
    return Ry(yaw * D2R) @ Rx(lean * D2R) @ Rz(side * D2R)


def swing_twist_y(R):
    """R = Swing * Twist(Y).  Returns (swing_R, twist_angle_rad)."""
    w, x, y, z = R_to_quat(R)
    tw = math.atan2(y, w) * 2.0
    tw = (tw + math.pi) % (2 * math.pi) - math.pi
    return R @ Ry(tw).T, tw


# ----------------------------------------------------------------------------- rig
BONE_ORDER_DYN = ["hair_b1", "hair_b2", "hair_b3", "skirt_f", "skirt_b", "cloth_l1", "cloth_l2", "cloth_r1", "cloth_r2",
                  "weapon_tassel"]
CHAIN_PREV = {"hair_b2": "hair_b1", "hair_b3": "hair_b2", "cloth_l2": "cloth_l1", "cloth_r2": "cloth_r1"}
CHAIN_ROOT = {"hair_b1": "hair_b1", "hair_b2": "hair_b1", "hair_b3": "hair_b1", "skirt_f": "skirt_f", "skirt_b": "skirt_b",
              "cloth_l1": "cloth_l1", "cloth_l2": "cloth_l1", "cloth_r1": "cloth_r1", "cloth_r2": "cloth_r1",
              "weapon_tassel": "weapon_tassel"}
# (natural freq Hz, damping ratio, w_gravity, w_parent_chain, w_rest, max swing deg)
DYN_PARAMS = {
    "hair_b1": (3.2, 0.50, 0.55, 0.00, 0.45, 55.0),
    "hair_b2": (3.6, 0.42, 0.45, 0.30, 0.25, 48.0),
    "hair_b3": (4.0, 0.38, 0.40, 0.40, 0.20, 48.0),
    "skirt_f": (3.0, 0.60, 0.15, 0.00, 0.85, 30.0),
    "skirt_b": (3.0, 0.60, 0.15, 0.00, 0.85, 30.0),
    "cloth_l1": (2.6, 0.48, 0.45, 0.00, 0.55, 55.0),
    "cloth_l2": (3.0, 0.40, 0.40, 0.35, 0.25, 50.0),
    "cloth_r1": (2.6, 0.48, 0.45, 0.00, 0.55, 55.0),
    "cloth_r2": (3.0, 0.40, 0.40, 0.35, 0.25, 50.0),
    "weapon_tassel": (4.2, 0.36, 0.60, 0.00, 0.40, 70.0),
}
GRIP_OFF = np.array([0.0, -0.03, 0.01])          # grip centre relative to the wrist (hand local)
TOE = np.array([0.0, -0.11, 0.14])               # sole toe-ball point relative to the ankle (foot local)
HEEL = np.array([0.0, -0.11, -0.08])             # sole heel point relative to the ankle
ANKLE_H = 0.11


class Rig:
    def __init__(self, rig_json):
        d = json.load(open(rig_json))
        self.names = [b["name"] for b in d["rig"]["bones"]]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.parent = [self.idx[b["parent"]] if b["parent"] else -1 for b in d["rig"]["bones"]]
        self.head = np.array([b["head"] for b in d["rig"]["bones"]], float)
        self.tail = np.array([b["tail"] for b in d["rig"]["bones"]], float)
        self.rel = np.zeros_like(self.head)
        for i, p in enumerate(self.parent):
            self.rel[i] = self.head[i] - (self.head[p] if p >= 0 else 0.0)
        self.bind_dir = {n: unit(self.tail[i] - self.head[i]) for n, i in self.idx.items()}
        L = lambda a, b: float(np.linalg.norm(self.head[self.idx[b]] - self.head[self.idx[a]]))
        self.len_thigh, self.len_shin = L("thigh_r", "shin_r"), L("shin_r", "foot_r")
        self.len_ua, self.len_fa = L("upper_arm_r", "forearm_r"), L("forearm_r", "hand_r")
        self.pelvis_h = float(self.head[0][1])

    def fk(self, rot, root_pos, heading_deg):
        """rot: bone -> (rx,ry,rz) deg; root_pos = engine root offset.  Returns (R list, P list) per bone."""
        n = len(self.names)
        Rw, Pw = [None] * n, [None] * n
        root = Ry(heading_deg * D2R)
        for i, nm in enumerate(self.names):
            E = euler_R(*rot.get(nm, (0.0, 0.0, 0.0)))
            p = self.parent[i]
            if p < 0:
                Rw[i] = root @ E
                Pw[i] = np.asarray(root_pos, float) + root @ self.head[i]
            else:
                Rw[i] = Rw[p] @ E
                Pw[i] = Pw[p] + Rw[p] @ self.rel[i]
        return Rw, Pw


# ----------------------------------------------------------------------------- solver
class Solver:
    """Per-frame full-body solve from authoring targets."""

    def __init__(self, rig):
        self.rig = rig
        r = rig
        self.hip_rel = {"r": r.head[r.idx["thigh_r"]] - r.head[0], "l": r.head[r.idx["thigh_l"]] - r.head[0]}
        self.sh_chest = {"r": r.head[r.idx["upper_arm_r"]] - r.head[r.idx["chest"]],
                         "l": r.head[r.idx["upper_arm_l"]] - r.head[r.idx["chest"]]}

    @staticmethod
    def _two_bone(S, T, L1, L2, pole):
        d = T - S
        D = float(np.linalg.norm(d))
        Dm = max(min(D, (L1 + L2) * 0.9985), 0.05)
        dh = unit(d)
        a = (L1 * L1 - L2 * L2 + Dm * Dm) / (2 * Dm)
        h = math.sqrt(max(L1 * L1 - a * a, 0.0))
        perp = pole - (pole @ dh) * dh
        if np.linalg.norm(perp) < 1e-5:
            perp = np.array([0, 0, 1.0]) - dh[2] * dh
        perp = unit(perp)
        E = S + a * dh + h * perp
        W = S + dh * Dm if D > Dm else T
        return E, perp, D, W

    @staticmethod
    def _limb_frames(S, E, W, perp, prev_x, d0u, d0f):
        du, df = unit(E - S), unit(W - E)
        c = np.cross(du, perp)
        n = unit(c) if np.linalg.norm(c) > 1e-6 else prev_x
        if n @ prev_x < 0:
            n = -n
        B0u = frame_from(d0u, np.array([1.0, 0, 0]))
        B0f = frame_from(d0f, np.array([1.0, 0, 0]))
        return frame_from(du, n) @ B0u.T, frame_from(df, n) @ B0f.T

    def solve(self, t):
        """t: targets for ONE frame.  Returns dict(rot, root_pos, heading, diag)."""
        rig = self.rig
        idx = rig.idx
        rot, diag = {}, {}
        pel_pos = np.array(t["pel"], float)
        yaw, lean, side = t["pel_rot"]
        Rp = trunk_R(yaw, lean, side)
        heading = yaw
        rot["pelvis"] = tuple(R_euler(Ry(-heading * D2R) @ Rp))

        # ---- pelvis height from planted-leg reach (inverted pendulum: no floating / no sinking)
        py = float(t["pel"][1])
        for s in ("r", "l"):
            ft = t["foot_" + s]
            if not ft["planted"]:
                continue
            hip_off = Rp @ self.hip_rel[s]
            dxz = math.hypot(pel_pos[0] + hip_off[0] - ft["A"][0], pel_pos[2] + hip_off[2] - ft["A"][2])
            Lm = (rig.len_thigh + rig.len_shin) * 0.990
            py = min(py, ft["A"][1] + math.sqrt(max(Lm * Lm - dxz * dxz, 0.0)) - hip_off[1])
        diag["py_req"], diag["py_used"] = float(t["pel"][1]), py
        pel_pos[1] = py
        root_pos = np.array([pel_pos[0], py - rig.pelvis_h, pel_pos[2]])

        # ---- spine / neck / head
        Rc = trunk_R(*t["ch_rot"])
        rel = Rp.T @ Rc
        Rsl_local = R_scale(rel, 0.45)
        Rsl_w = Rp @ Rsl_local
        rot["spine_lower"] = tuple(R_euler(Rsl_local))
        rot["chest"] = tuple(R_euler(Rsl_w.T @ Rc))
        Rh = trunk_R(*t["hd_rot"])
        relh = Rc.T @ Rh
        Rn_local = R_scale(relh, 0.40)
        rot["neck"] = tuple(R_euler(Rn_local))
        rot["head"] = tuple(R_euler((Rc @ Rn_local).T @ Rh))
        diag["spine_twist"] = float(t["ch_rot"][0] - yaw)
        diag["spine_lean"] = float(t["ch_rot"][1] - lean)
        diag["neck_rel"] = float(R_angle(relh))

        # ---- legs
        Rw, Pw = rig.fk(dict(rot), root_pos, heading)
        for s in ("r", "l"):
            ft = t["foot_" + s]
            th, sh, fo = "thigh_" + s, "shin_" + s, "foot_" + s
            S = Pw[idx[th]]
            A = np.array(ft["A"], float)
            Rf_world = ft["R"]
            fy = math.atan2(Rf_world[0, 2], Rf_world[2, 2])
            lateral = -1.0 if s == "r" else 1.0
            yc = math.atan2(math.sin(yaw * D2R) + math.sin(fy), math.cos(yaw * D2R) + math.cos(fy))
            pole = Ry(yc) @ np.array([0.14 * lateral, 0.0, 1.0])
            dl = unit(A - S)
            if abs(dl @ unit(pole)) > 0.72:           # leg lying along the pole direction (lying body): knee points up
                pole = np.array([0.14 * lateral, 1.0, 0.0])
            if not ft["planted"]:
                Lr = (rig.len_thigh + rig.len_shin) * 0.975
                dd = A - S
                if np.linalg.norm(dd) > Lr:
                    A = S + unit(dd) * Lr
            K, perp, D, A_eff = self._two_bone(S, A, rig.len_thigh, rig.len_shin, pole)
            diag["reach_err_" + s] = float(max(0.0, D - (rig.len_thigh + rig.len_shin) * 0.9985)) if ft["planted"] else 0.0
            d0t, d0s = rig.bind_dir[th], rig.bind_dir[sh]
            Rpw = Rw[idx["pelvis"]]
            prev_x = (rot_between(Rpw @ d0t, unit(K - S)) @ Rpw) @ np.array([1.0, 0, 0])
            Ru, Rf = self._limb_frames(S, K, A_eff, perp, prev_x, d0t, d0s)
            rot[th] = tuple(R_euler(Rpw.T @ Ru))
            rot[sh] = tuple(R_euler(Ru.T @ Rf))
            rot[fo] = tuple(R_euler(Rf.T @ Rf_world))
            diag["knee_" + s] = float(R_angle(Ru.T @ Rf))
            diag["ankle_" + s] = float(R_angle(Rf.T @ Rf_world))

        # ---- arms & weapon
        Rw, Pw = rig.fk(dict(rot), root_pos, heading)
        Pc, Rc_w = Pw[idx["chest"]], Rw[idx["chest"]]
        w = t["wpn"]
        ax_az, ax_el, roll = w["axis"]

        def polar_c(side_, polar):
            az, el, r = polar
            v = np.array([math.sin(az * D2R) * math.cos(el * D2R), math.sin(el * D2R), math.cos(az * D2R) * math.cos(el * D2R)])
            return self.sh_chest[side_] + v * r

        two_hand = float(w.get("wx", 0.0)) > 0.5
        if two_hand:       # shaft axis is defined by the two fists (right = rear hand, left = front hand)
            dG = polar_c("l", w.get("hand_l") or (20.0, -20.0, 0.30)) - polar_c("r", w["hand"])
            lg_two = float(np.linalg.norm(dG))
            axc = unit(dG)
        else:
            axc = np.array([math.sin(ax_az * D2R) * math.cos(ax_el * D2R), math.sin(ax_el * D2R),
                            math.cos(ax_az * D2R) * math.cos(ax_el * D2R)])
        R_wpn = Rc_w @ (axis_angle(axc, roll * D2R) @ rot_between(np.array([0, 1.0, 0]), axc))
        a_w = R_wpn @ np.array([0, 1.0, 0])
        diag["axis_c"] = axc

        def shoulder_rot(side_, polar):
            az, el, r = polar
            elev = max(0.0, min(18.0, 0.28 * (el + 15.0)))
            prot = max(0.0, min(12.0, 60.0 * (r - 0.26)))
            return (0.0, prot, -elev) if side_ == "r" else (0.0, -prot, elev)

        polar_r = w["hand"]
        polar_l = w.get("hand_l") or (20.0, -20.0, 0.30)
        rot["shoulder_r"] = shoulder_rot("r", polar_r)
        rot["shoulder_l"] = shoulder_rot("l", polar_l)
        Rw, Pw = rig.fk(dict(rot), root_pos, heading)
        epole = t.get("elbow", {})
        pole_def = {"r": np.array([-0.55, -1.0, -0.45]), "l": np.array([0.55, -1.0, -0.45])}

        def arm_ik(s, Wt):
            ua, fa, sh_ = "upper_arm_" + s, "forearm_" + s, "shoulder_" + s
            S = Pw[idx[ua]]
            E, perp, D, W_eff = self._two_bone(S, Wt, rig.len_ua, rig.len_fa, Rc_w @ epole.get(s, pole_def[s]))
            d0u, d0f = rig.bind_dir[ua], rig.bind_dir[fa]
            Rs = Rw[idx[sh_]]
            prev_x = (rot_between(Rs @ d0u, unit(E - S)) @ Rs) @ np.array([1.0, 0, 0])
            Ru, Rf = self._limb_frames(S, E, W_eff, perp, prev_x, d0u, d0f)
            return Ru, Rf, Rs, D, W_eff

        def commit_arm(s, Ru, Rf, Rs, D):
            rot["upper_arm_" + s] = tuple(R_euler(Rs.T @ Ru))
            rot["forearm_" + s] = tuple(R_euler(Ru.T @ Rf))
            diag["elbow_" + s] = float(R_angle(Ru.T @ Rf))
            diag["arm_reach_err_" + s] = float(max(0.0, D - (rig.len_ua + rig.len_fa) * 0.9985))

        Flip = (np.eye(3), Rx(math.pi))

        def best_hand(Rf, Rwp):
            """The rod passes through the fist: it may roll about its own axis and be flipped end-for-end without
            changing the grip -> pick the hand orientation with the most natural wrist."""
            best = None
            for fi_ in (0, 1):
                for k in range(0, 360, 15):
                    Rt = Rwp @ Ry(k * D2R) @ Flip[fi_]
                    sw_, tw_ = swing_twist_y(Rf.T @ Rt)
                    sa = R_angle(sw_)
                    cost = sa + 0.30 * abs(tw_) * R2D + 4.0 * max(0.0, sa - 70.0)
                    if best is None or cost < best[0]:
                        best = (cost, Rt)
            return best[1]

        def wrist(Rf, R_target):
            sw, tw = swing_twist_y(Rf.T @ R_target)
            tw = max(-100 * D2R, min(100 * D2R, tw))
            sang = R_angle(sw)
            if sang > 72.0:
                sw = R_scale(sw, 72.0 / sang)
            Rloc = sw @ Ry(tw)
            return Rf @ Rloc, Rloc, sang

        def grip_arm(s, G, Rwp, free=None, mix=1.0):
            """IK an arm so that its fist grips the shaft point G (two passes: wrist offset depends on hand roll)."""
            Rh = Rwp
            for it in range(2):
                Wg = G - Rh @ GRIP_OFF
                Wt = Wg if free is None else (1 - mix) * free + mix * Wg
                Ru_, Rf_, Rs_, D_, We_ = arm_ik(s, Wt)
                if it == 0:
                    Rh = best_hand(Rf_, Rwp)
            return Ru_, Rf_, Rs_, D_, Rh, We_ + Rh @ GRIP_OFF

        G_r = Pc + Rc_w @ polar_c("r", polar_r)
        Ru, Rf, Rs, D, Rt_r, G_r_act = grip_arm("r", G_r, R_wpn)
        commit_arm("r", Ru, Rf, Rs, D)
        diag["arm_reach_err_r"] = 0.0          # the weapon follows the fist, an over-long target just pulls the grip in
        G_r = G_r_act
        Rh_r, Rloc_r, sang_r = wrist(Rf, Rt_r)
        rot["hand_r"] = tuple(R_euler(Rloc_r))
        slack = Rh_r.T @ R_wpn
        rot["weapon_root"] = tuple(R_euler(slack))
        tilt = math.degrees(math.acos(float(np.clip(abs((Rh_r @ np.array([0, 1.0, 0])) @ a_w), 0, 1))))
        diag.update(wrist_r=float(sang_r), grip_slack=float(tilt), wpn_axis=a_w, wpn_R=R_wpn, grip_w=G_r)

        lg = w.get("lgrip")
        m = float(w.get("lm", 0.0)) if lg is not None else 0.0
        if two_hand:
            lg, m = lg_two, 1.0
        G_free = Pc + Rc_w @ polar_c("l", polar_l)
        hflex, hroll = w.get("hand_l_flex", 14.0), w.get("hand_l_roll", 0.0)
        if m > 1e-3 or two_hand:
            S_l0 = Pw[idx["upper_arm_l"]]
            lg_eff = lg
            for s_try in ([lg] if two_hand else np.linspace(lg, min(lg, 0.0), 14)):
                lg_eff = float(s_try)
                if np.linalg.norm(G_r + a_w * lg_eff - R_wpn @ GRIP_OFF - S_l0) <= 0.455:
                    break
            diag["lgrip_eff"] = lg_eff
            exc = float(np.linalg.norm(G_r + a_w * lg_eff - R_wpn @ GRIP_OFF - S_l0)) - 0.455
            if exc > 0:                          # shaft too far for the off-hand: let it release smoothly
                m *= max(0.0, 1.0 - exc / 0.05)
            G_l = G_r + a_w * lg_eff
            Ru, Rf, Rs, D, Rt_l, _ = grip_arm("l", G_l, R_wpn, free=G_free, mix=m)
            commit_arm("l", Ru, Rf, Rs, D)
            R_free = Rf @ Rx(-hflex * D2R) @ Ry(hroll * D2R)
            _, Rloc_l, sang_l = wrist(Rf, slerp_R(R_free, Rt_l, m))
            rot["hand_l"] = tuple(R_euler(Rloc_l))
            diag.update(wrist_l=float(sang_l), grip_l_w=G_l, lgrip_mix=m)
        else:
            Ru, Rf, Rs, D, _ = arm_ik("l", G_free)
            commit_arm("l", Ru, Rf, Rs, D)
            rot["hand_l"] = tuple(R_euler(Rx(-hflex * D2R) @ Ry(hroll * D2R)))
            diag["wrist_l"] = float(hflex)
        return dict(rot=rot, root_pos=root_pos, heading=heading, diag=diag)


# ----------------------------------------------------------------------------- secondary dynamics
def simulate_secondary(rig, frames, fps, loop, sub=10, cycles=3):
    """frames: list of dict(rot, root_pos, heading) (primary motion).  Returns per-frame hair/cloth/tassel rotations."""
    n = len(frames)
    idx = rig.idx
    FK = [rig.fk(f["rot"], f["root_pos"], f["heading"]) for f in frames]
    Rw_all = [x[0] for x in FK]
    Pw_all = [x[1] for x in FK]

    def kk(k):
        return (k % n) if loop else min(max(k, 0), n - 1)

    def interp_pos(bi, u):
        i = int(math.floor(u))
        f = u - i
        p0, p1, p2, p3 = (Pw_all[kk(i + o)][bi] for o in (-1, 0, 1, 2))
        return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)

    def interp_R(bi, u):
        i = int(math.floor(u))
        return slerp_R(Rw_all[kk(i)][bi], Rw_all[kk(i + 1)][bi], u - i)

    def attach_pos(b, u):
        bi = idx[b]
        p = rig.parent[bi]
        return interp_pos(p, u) + interp_R(p, u) @ rig.rel[bi]

    dt = 1.0 / (fps * sub)
    state = {}
    for b in BONE_ORDER_DYN:
        p = rig.parent[idx[b]]
        state[b] = [Rw_all[0][p] @ rig.bind_dir[b], np.zeros(3)]
    traj = {b: [] for b in BONE_ORDER_DYN}
    total = n * sub * (cycles if loop else 1)
    warm = 0 if loop else int(1.2 / dt)
    hs = 2.0 * dt
    du = hs * fps

    def step_all(u, rec):
        for b in BONE_ORDER_DYN:
            bi = idx[b]
            p = rig.parent[bi]
            Rp = interp_R(p, u)
            ab = CHAIN_ROOT[b]
            a_att = (attach_pos(ab, u + du) - 2 * attach_pos(ab, u) + attach_pos(ab, u - du)) / (hs * hs)
            na = np.linalg.norm(a_att)
            if na > 70:
                a_att *= 70 / na
            gdir = unit(G - a_att)
            f, z, wg, wp, wr, mx = DYN_PARAMS[b]
            d_rest = Rp @ rig.bind_dir[b]
            prev = CHAIN_PREV.get(b)
            tgt = wg * gdir + wr * d_rest + wp * (state[prev][0] if prev else d_rest)
            tgt = unit(tgt)
            d, v = state[b]
            om = 2 * math.pi * f
            v = v + (-om * om * (d - tgt) - 2 * z * om * v) * dt
            d = unit(d + v * dt)
            v = v - (v @ d) * d
            ang = math.acos(float(np.clip(d @ d_rest, -1, 1))) * R2D
            if ang > mx:
                d = R_scale(rot_between(d_rest, d), mx / ang) @ d_rest
                v = v * 0.5
            state[b] = [d, v]
            if rec:
                traj[b].append(d.copy())

    for _ in range(warm):
        step_all(0.0, False)
    for k in range(total):
        step_all((k % (n * sub)) / sub, (not loop) or k >= n * sub * (cycles - 1))
    out = []
    for i in range(n):
        Rw = list(Rw_all[i])
        rot = {}
        for b in BONE_ORDER_DYN:
            bi = idx[b]
            Rp = Rw[rig.parent[bi]]
            S = rot_between(Rp @ rig.bind_dir[b], traj[b][i * sub])
            Rl = Rp.T @ S @ Rp
            rot[b] = tuple(R_euler(Rl))
            Rw[bi] = Rp @ Rl
        out.append(rot)
    return out


# ----------------------------------------------------------------------------- export
def export_bvh(rig, frames, fps, path):
    names = rig.names
    kids = {n: [] for n in names}
    for i, n in enumerate(names):
        if rig.parent[i] >= 0:
            kids[names[rig.parent[i]]].append(n)
    lines = ["HIERARCHY"]

    def emit(n, depth):
        i = rig.idx[n]
        pad = "  " * depth
        off = (rig.rel[i] if rig.parent[i] >= 0 else np.zeros(3)) * 100.0
        lines.append(f"{pad}{'ROOT' if depth == 0 else 'JOINT'} {n}")
        lines.append(pad + "{")
        lines.append(f"{pad}  OFFSET {off[0]:.4f} {off[1]:.4f} {off[2]:.4f}")
        lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Yrotation Xrotation Zrotation" if depth == 0
                     else f"{pad}  CHANNELS 3 Zrotation Yrotation Xrotation")
        if kids[n]:
            for k in kids[n]:
                emit(k, depth + 1)
        else:
            t = (rig.tail[i] - rig.head[i]) * 100.0
            lines.extend([f"{pad}  End Site", pad + "  {", f"{pad}    OFFSET {t[0]:.4f} {t[1]:.4f} {t[2]:.4f}", pad + "  }"])
        lines.append(pad + "}")

    emit("pelvis", 0)
    order = []

    def walk(n):
        order.append(n)
        for k in kids[n]:
            walk(k)
    walk("pelvis")
    lines.extend(["MOTION", f"Frames: {len(frames)}", f"Frame Time: {1.0 / fps:.6f}"])
    hs = np.degrees(np.unwrap(np.radians([f["heading"] for f in frames])))
    for fi, f in enumerate(frames):
        vals = []
        rp = f["root_pos"] + np.array([0.0, rig.pelvis_h, 0.0])
        for n in order:
            r = f["rot"].get(n, (0.0, 0.0, 0.0))
            if n == "pelvis":
                Rl = euler_R(*r)
                lean = math.atan2(Rl[2, 1], Rl[1, 1]) * R2D
                sd = math.asin(max(-1, min(1, -Rl[0, 1]))) * R2D
                vals += [rp[0] * 100, rp[1] * 100, rp[2] * 100, float(hs[fi]), lean, sd]
            else:
                vals += [r[2], r[1], r[0]]
        lines.append(" ".join(f"{v:.4f}" for v in vals))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
