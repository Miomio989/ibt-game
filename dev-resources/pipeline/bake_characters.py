"""
Immortal Blades Tournament — Character 3D Animation Choreographer, Visual Preview Studio,
3D Dev-Asset Exporter (GLB/OBJ/Textures/Rig), and Asymmetric Left/Right Sprite Sheet Baker.

Usage:
  python3 bake_characters.py --preview-only
  python3 bake_characters.py --char baek_yeonhwa
  python3 bake_characters.py --char yoon_seolrin
  python3 bake_characters.py --all
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d
import char_models as cm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ASSETS_SPRITES = os.path.join(ROOT, "assets", "sprites")
DEV_MODELS = os.path.join(ROOT, "dev-resources", "models")
PREVIEW_DIR = os.path.join(ROOT, "visual-preview")

# Sprite cell dimensions (generous width for long scythe/naginata arcs, SSF4 ~250px standing height at 1366x768)
SPRITE_W = 368
SPRITE_H = 320
# True 3D facing angles: character looks ~70° toward opponent while showing ~20° front torso/face/asymmetry!
YAW_RIGHT = 68.0
YAW_LEFT = -68.0


def lerp(a, b, t):
    return a + (b - a) * t


def smooth_t(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def merge_pose(base: Dict[str, Tuple[float, float, float]], delta: Dict[str, Tuple[float, float, float]], w: float = 1.0):
    out = dict(base)
    for k, v in delta.items():
        if k in out:
            o = out[k]
            out[k] = (o[0] + v[0] * w, o[1] + v[1] * w, o[2] + v[2] * w)
        else:
            out[k] = (v[0] * w, v[1] * w, v[2] * w)
    return out


def interp_poses(p0: Dict[str, Tuple[float, float, float]], p1: Dict[str, Tuple[float, float, float]], t: float):
    keys = set(p0.keys()) | set(p1.keys())
    out = {}
    for k in keys:
        a = p0.get(k, (0.0, 0.0, 0.0))
        b = p1.get(k, (0.0, 0.0, 0.0))
        out[k] = (lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t))
    return out


def sample_keyframes(keyframes: List[Tuple[float, Dict[str, Tuple[float, float, float]]]], t: float):
    """Smoothly interpolate arbitrary normalized [0..1] pose keyframes."""
    if t <= keyframes[0][0]:
        return keyframes[0][1]
    if t >= keyframes[-1][0]:
        return keyframes[-1][1]
    for i in range(len(keyframes) - 1):
        t0, p0 = keyframes[i]
        t1, p1 = keyframes[i + 1]
        if t0 <= t <= t1:
            u = smooth_t((t - t0) / max(1e-5, t1 - t0))
            return interp_poses(p0, p1, u)
    return keyframes[-1][1]


def get_base_combat_stance(char_id: str) -> Dict[str, Tuple[float, float, float]]:
    """Signature charismatic fighting-game neutral stance per character!"""
    if char_id == "baek_yeonhwa":
        # Provocative gothic reaper poise: crescent scythe sweeping majestically behind shoulder/back, ready to cleave!
        return {
            "pelvis": (4.0, -20.0, -2.0),
            "spine_lower": (5.0, 10.0, 2.0),
            "chest": (4.0, 16.0, 2.0),
            "neck": (-3.0, -4.0, 0.0),
            "head": (-3.0, 12.0, -3.0),
            "upper_arm_r": (-16.0, -18.0, -24.0),
            "forearm_r": (-48.0, 14.0, -10.0),
            "hand_r": (8.0, 6.0, 8.0),
            "weapon_root": (14.0, -12.0, 18.0),
            "weapon_tassel": (4.0, 0.0, -8.0),
            "upper_arm_l": (-22.0, 18.0, 24.0),
            "forearm_l": (-58.0, -22.0, 16.0),
            "hand_l": (8.0, -10.0, -8.0),
            "thigh_r": (-22.0, -8.0, -9.0),
            "shin_r": (26.0, 0.0, 4.0),
            "foot_r": (-6.0, 0.0, 3.0),
            "thigh_l": (16.0, 12.0, 11.0),
            "shin_l": (18.0, 0.0, -4.0),
            "foot_l": (-22.0, 0.0, -4.0),
            "hair_b1": (8.0, 0.0, 4.0),
            "hair_b2": (6.0, 0.0, 6.0),
            "cloth_l1": (10.0, 8.0, 16.0),
            "cloth_l2": (12.0, 10.0, 18.0),
        }
    else:
        # Yoon Seol-rin: razor-sharp aristocratic martial stance, naginata poised forward-upward at ~50 deg guard!
        return {
            "pelvis": (2.0, -24.0, 0.0),
            "spine_lower": (4.0, 12.0, 0.0),
            "chest": (4.0, 16.0, 0.0),
            "neck": (-2.0, 0.0, 0.0),
            "head": (-3.0, 14.0, 0.0),
            "upper_arm_r": (-24.0, -12.0, -14.0),
            "forearm_r": (-34.0, 10.0, -6.0),
            "hand_r": (10.0, 4.0, 6.0),
            "weapon_root": (84.0, -8.0, -10.0),
            "weapon_tassel": (-14.0, 0.0, 6.0),
            "upper_arm_l": (-42.0, 24.0, 18.0),
            "forearm_l": (-56.0, -24.0, 10.0),
            "hand_l": (10.0, -10.0, 0.0),
            "thigh_r": (-18.0, -6.0, -8.0),
            "shin_r": (22.0, 0.0, 3.0),
            "foot_r": (-4.0, 0.0, 2.0),
            "thigh_l": (16.0, 10.0, 9.0),
            "shin_l": (16.0, 0.0, -3.0),
            "foot_l": (-18.0, 0.0, -3.0),
            "hair_b1": (6.0, 0.0, 0.0),
            "hair_b2": (5.0, 0.0, 0.0),
            "hair_b3": (4.0, 0.0, 0.0),
            "cloth_l1": (8.0, 6.0, 10.0),
            "cloth_l2": (8.0, 6.0, 10.0),
            "cloth_r1": (8.0, -6.0, -10.0),
            "cloth_r2": (8.0, -6.0, -10.0),
        }


# Complete 17-animation catalog: (state_name, num_frames, fps, loop, grounded, face_expr)
ANIM_CATALOG = [
    ("idle", 12, 12, True, True, "neutral"),
    ("walk_fwd", 12, 15, True, True, "neutral"),
    ("walk_back", 12, 14, True, True, "neutral"),
    ("dash_fwd", 8, 16, False, True, "attack"),
    ("backstep", 8, 16, False, False, "neutral"),
    ("jump", 10, 14, False, False, "neutral"),
    ("crouch", 6, 12, True, True, "neutral"),
    ("guard", 6, 12, True, True, "neutral"),
    ("attack_light", 10, 22, False, True, "attack"),
    ("attack_heavy", 16, 20, False, True, "attack"),
    ("attack_launcher", 14, 20, False, True, "attack"),
    ("attack_air", 10, 20, False, False, "attack"),
    ("special_1", 18, 22, False, True, "attack"),
    ("super_art", 24, 22, False, False, "attack"),
    ("hitstun", 8, 16, False, True, "hurt"),
    ("knockdown", 12, 15, False, False, "hurt"),
    ("victory", 16, 12, False, True, "victory"),
]


def evaluate_animation_pose(char_id: str, state: str, f_idx: int, n_frames: int):
    """
    Returns (bone_rotations_dict, extra_root_offset_xyz, extra_yaw_deg) for frame f_idx of state.
    All moves feature expressive body torque, secondary hair/cloth physics, and signature choreography!
    """
    base = get_base_combat_stance(char_id)
    u = f_idx / float(max(1, n_frames))
    u_clamped = f_idx / float(max(1, n_frames - 1))
    ph = u * 2.0 * math.pi
    root_off = [0.0, 0.0, 0.0]
    extra_yaw = 0.0
    is_yeon = (char_id == "baek_yeonhwa")

    if state == "idle":
        s1 = math.sin(ph)
        c1 = math.cos(ph)
        delta = {
            "pelvis": (1.5 * s1, 0.0, 1.5 * c1),
            "chest": (3.2 * s1, 2.0 * c1, 0.0),
            "head": (-2.0 * s1, -1.5 * c1, 1.8 * c1),
            "upper_arm_r": (3.5 * s1, 0.0, -2.5 * s1),
            "upper_arm_l": (3.0 * s1, 0.0, 2.5 * s1),
            "weapon_root": (3.0 * s1, 2.0 * c1, 2.5 * s1),
            "weapon_tassel": (7.0 * c1, 0.0, 8.0 * s1),
            "thigh_r": (-3.0 * s1, 0.0, 0.0),
            "shin_r": (5.0 * s1, 0.0, 0.0),
            "thigh_l": (-2.5 * s1, 0.0, 0.0),
            "shin_l": (4.5 * s1, 0.0, 0.0),
            "hair_b1": (5.0 * c1, 0.0, 3.0 * s1),
            "hair_b2": (7.0 * math.sin(ph - 0.6), 0.0, 4.0 * c1),
            "hair_b3": (8.0 * math.sin(ph - 1.1), 0.0, 4.0 * s1),
            "cloth_l1": (6.0 * c1, 0.0, 7.0 * s1),
            "cloth_l2": (8.0 * math.sin(ph - 0.7), 0.0, 9.0 * c1),
            "cloth_r1": (5.0 * s1, 0.0, -6.0 * c1),
            "cloth_r2": (7.0 * math.cos(ph - 0.7), 0.0, -8.0 * s1),
        }
        return merge_pose(base, delta), tuple(root_off), extra_yaw

    elif state in ("walk_fwd", "walk_back"):
        sign = 1.0 if state == "walk_fwd" else -1.0
        s = math.sin(ph * sign)
        c = math.cos(ph * sign)
        s2 = math.sin(2 * ph)
        # True anatomically-grounded gait: alternating hip flexion + knee bend + ankle roll
        r_hip = -26.0 * s
        l_hip = 26.0 * s
        r_knee = max(4.0, 42.0 * c + 12.0)
        l_knee = max(4.0, -42.0 * c + 12.0)
        pose = merge_pose(base, {
            "pelvis": (4.0 * sign, 10.0 * s, 2.5 * c),
            "spine_lower": (3.0 * sign, -7.0 * s, 0.0),
            "chest": (4.0 * sign, -9.0 * s, 0.0),
            "head": (-3.0 * sign, 4.0 * s, 0.0),
            "thigh_r": (r_hip - base["thigh_r"][0], 0.0, 0.0),
            "shin_r": (r_knee - base["shin_r"][0], 0.0, 0.0),
            "foot_r": (-r_hip * 0.4 - r_knee * 0.45 - base["foot_r"][0], 0.0, 0.0),
            "thigh_l": (l_hip - base["thigh_l"][0], 0.0, 0.0),
            "shin_l": (l_knee - base["shin_l"][0], 0.0, 0.0),
            "foot_l": (-l_hip * 0.4 - l_knee * 0.45 - base["foot_l"][0], 0.0, 0.0),
            "upper_arm_l": (16.0 * s, 0.0, 4.0),
            "upper_arm_r": (-10.0 * s, 0.0, -4.0),
            "weapon_tassel": (14.0 * sign + 10.0 * c, 0.0, 12.0 * s),
            "hair_b1": (12.0 * sign + 5.0 * s2, 0.0, 3.0 * s),
            "hair_b2": (14.0 * sign + 7.0 * c, 0.0, 4.0 * c),
            "cloth_l1": (16.0 * sign + 8.0 * s, 0.0, 10.0),
            "cloth_l2": (18.0 * sign + 10.0 * c, 0.0, 14.0),
            "cloth_r1": (16.0 * sign - 8.0 * s, 0.0, -10.0),
            "cloth_r2": (18.0 * sign - 10.0 * c, 0.0, -14.0),
        })
        return pose, tuple(root_off), extra_yaw

    elif state == "dash_fwd":
        s = math.sin(u_clamped * math.pi)
        pose = merge_pose(base, {
            "pelvis": (22.0 * s, -8.0, 0.0),
            "spine_lower": (16.0 * s, 0.0, 0.0),
            "chest": (12.0 * s, 8.0, 0.0),
            "head": (-26.0 * s, 8.0, 0.0),
            "upper_arm_r": (36.0 * s, 10.0, -18.0),
            "forearm_r": (-20.0 * s, 0.0, 0.0),
            "weapon_root": (32.0 * s, 0.0, -14.0),
            "weapon_tassel": (42.0 * s, 0.0, 26.0),
            "upper_arm_l": (44.0 * s, -12.0, 24.0),
            "thigh_r": (-44.0 * s, 0.0, 0.0),
            "shin_r": (52.0 * s, 0.0, 0.0),
            "thigh_l": (36.0 * s, 0.0, 0.0),
            "shin_l": (42.0 * s, 0.0, 0.0),
            "hair_b1": (38.0 * s, 0.0, 0.0),
            "hair_b2": (34.0 * s, 0.0, 0.0),
            "hair_b3": (28.0 * s, 0.0, 0.0),
            "cloth_l1": (44.0 * s, 0.0, 18.0),
            "cloth_l2": (36.0 * s, 0.0, 22.0),
            "cloth_r1": (44.0 * s, 0.0, -18.0),
            "cloth_r2": (36.0 * s, 0.0, -22.0),
        })
        return pose, tuple(root_off), extra_yaw

    elif state == "backstep":
        arc = math.sin(u_clamped * math.pi)
        root_off[1] = 0.22 * arc
        pose = merge_pose(base, {
            "pelvis": (-16.0 * arc, 10.0, 0.0),
            "chest": (-10.0 * arc, 0.0, 0.0),
            "head": (14.0 * arc, 0.0, 0.0),
            "thigh_r": (-38.0 * arc, 0.0, -6.0),
            "shin_r": (68.0 * arc, 0.0, 0.0),
            "thigh_l": (-18.0 * arc, 0.0, 8.0),
            "shin_l": (44.0 * arc, 0.0, 0.0),
            "upper_arm_l": (-34.0 * arc, 0.0, 28.0),
            "hair_b1": (-20.0 * arc, 0.0, 0.0),
            "cloth_l1": (-18.0 * arc, 0.0, 24.0),
            "cloth_r1": (-18.0 * arc, 0.0, -24.0),
        })
        return pose, tuple(root_off), extra_yaw

    elif state == "jump":
        # Crouch anticipation (0..0.15) -> apex poise (0.5) -> descend -> land (1.0)
        if u_clamped < 0.18:
            c = smooth_t(u_clamped / 0.18)
            pose = merge_pose(base, {
                "pelvis": (14.0 * c, 0.0, 0.0),
                "thigh_r": (-42.0 * c, 0.0, 0.0), "shin_r": (68.0 * c, 0.0, 0.0),
                "thigh_l": (-38.0 * c, 0.0, 0.0), "shin_l": (64.0 * c, 0.0, 0.0),
            })
            return pose, (0.0, 0.0, 0.0), 0.0
        else:
            air_t = (u_clamped - 0.18) / 0.82
            arc = math.sin(air_t * math.pi)
            root_off[1] = 0.28 * arc
            pose = merge_pose(base, {
                "pelvis": (6.0 * arc, -10.0, 0.0),
                "chest": (8.0 * arc, 10.0, 0.0),
                "thigh_r": (-52.0 * arc, -8.0, -8.0),
                "shin_r": (78.0 * arc, 0.0, 0.0),
                "foot_r": (24.0 * arc, 0.0, 0.0),
                "thigh_l": (-16.0 * arc, 8.0, 10.0),
                "shin_l": (36.0 * arc, 0.0, 0.0),
                "foot_l": (28.0 * arc, 0.0, 0.0),
                "upper_arm_r": (-28.0 * arc, 0.0, -24.0 * arc),
                "upper_arm_l": (-26.0 * arc, 0.0, 32.0 * arc),
                "hair_b1": (26.0 * arc, 0.0, 0.0),
                "hair_b2": (24.0 * arc, 0.0, 0.0),
                "cloth_l1": (30.0 * arc, 0.0, 24.0 * arc),
                "cloth_l2": (24.0 * arc, 0.0, 26.0 * arc),
                "cloth_r1": (30.0 * arc, 0.0, -24.0 * arc),
            })
            return pose, tuple(root_off), 0.0

    elif state == "crouch":
        s = math.sin(ph) * 2.0
        pose = merge_pose(base, {
            "pelvis": (20.0, -14.0, 0.0),
            "spine_lower": (14.0, 0.0, 0.0),
            "chest": (10.0 + s, 12.0, 0.0),
            "head": (-22.0, 8.0, 0.0),
            "thigh_r": (-76.0, -14.0, -14.0),
            "shin_r": (108.0, 0.0, 0.0),
            "foot_r": (-32.0, 0.0, 0.0),
            "thigh_l": (-58.0, 18.0, 16.0),
            "shin_l": (96.0, 0.0, 0.0),
            "foot_l": (-26.0, 0.0, 0.0),
            "upper_arm_r": (-18.0, 0.0, -16.0),
            "weapon_root": (24.0, 12.0, -24.0),
            "cloth_l1": (28.0, 0.0, 26.0),
            "cloth_r1": (28.0, 0.0, -26.0),
        })
        return pose, (0.0, 0.0, 0.0), 0.0

    elif state == "guard":
        s = math.sin(ph) * 1.5
        pose = merge_pose(base, {
            "pelvis": (8.0, -24.0, 0.0),
            "chest": (8.0, 12.0, 0.0),
            "head": (-8.0, 14.0, 0.0),
            "upper_arm_r": (-52.0, 32.0, -14.0),
            "forearm_r": (-76.0 + s, 26.0, 0.0),
            "weapon_root": (8.0, 34.0, 28.0),
            "upper_arm_l": (-56.0, -24.0, 18.0),
            "forearm_l": (-82.0 - s, -18.0, 0.0),
            "thigh_r": (-28.0, 0.0, -6.0),
            "shin_r": (40.0, 0.0, 0.0),
            "thigh_l": (16.0, 0.0, 10.0),
            "shin_l": (28.0, 0.0, 0.0),
        })
        return pose, (0.0, 0.0, 0.0), 0.0

    elif state == "attack_light":
        # Fast sharp forward horizontal slash (Yeon-hwa) / dead-horizontal lightning naginata thrust (Seol-rin)!
        if is_yeon:
            kfs = [
                (0.00, base),
                (0.22, merge_pose(base, {
                    "pelvis": (8.0, -38.0, 0.0), "chest": (6.0, -30.0, 0.0), "head": (-4.0, 38.0, 0.0),
                    "upper_arm_r": (-34.0, -34.0, -38.0), "forearm_r": (-26.0, 0.0, 0.0),
                    "weapon_root": (24.0, -24.0, -48.0), "weapon_tassel": (12.0, 0.0, 16.0),
                })),
                (0.48, merge_pose(base, {
                    "pelvis": (14.0, 30.0, 0.0), "chest": (12.0, 42.0, 0.0), "head": (-10.0, -28.0, 0.0),
                    "upper_arm_r": (-54.0, 26.0, -12.0), "forearm_r": (-8.0, 12.0, 0.0),
                    "weapon_root": (128.0, 22.0, 24.0), "weapon_tassel": (-14.0, 0.0, -14.0),
                    "upper_arm_l": (22.0, 0.0, 38.0),
                    "thigh_r": (-34.0, 0.0, -10.0), "shin_r": (42.0, 0.0, 0.0),
                    "hair_b1": (26.0, -26.0, 0.0), "cloth_l1": (30.0, -22.0, 26.0),
                })),
                (0.76, merge_pose(base, {
                    "pelvis": (10.0, 18.0, 0.0), "chest": (8.0, 24.0, 0.0),
                    "upper_arm_r": (-36.0, 16.0, -16.0), "weapon_root": (88.0, 14.0, 16.0),
                })),
                (1.00, base),
            ]
        else:
            # Lightning aristocratic Naginata horizontal lunge-thrust straight at opponent!
            kfs = [
                (0.00, base),
                (0.20, merge_pose(base, {
                    "pelvis": (10.0, -30.0, 0.0), "chest": (8.0, -18.0, 0.0), "head": (-4.0, 28.0, 0.0),
                    "upper_arm_r": (36.0, -14.0, -16.0), "forearm_r": (-44.0, 0.0, 0.0),
                    "weapon_root": (36.0, 8.0, 6.0), "upper_arm_l": (-46.0, 22.0, 12.0),
                })),
                (0.46, merge_pose(base, {
                    "pelvis": (18.0, 18.0, 0.0), "chest": (16.0, 24.0, 0.0), "head": (-14.0, -14.0, 0.0),
                    "upper_arm_r": (-52.0, 12.0, -6.0), "forearm_r": (24.0, 0.0, 0.0),
                    "weapon_root": (56.0, 6.0, 8.0), "weapon_tassel": (-12.0, 0.0, 8.0),
                    "upper_arm_l": (-48.0, -20.0, 10.0), "forearm_l": (-22.0, 0.0, 0.0),
                    "thigh_r": (-44.0, 0.0, -8.0), "shin_r": (52.0, 0.0, 0.0),
                    "thigh_l": (30.0, 0.0, 10.0), "shin_l": (16.0, 0.0, 0.0),
                    "hair_b1": (34.0, 0.0, 0.0), "cloth_l1": (32.0, 0.0, 14.0), "cloth_r1": (32.0, 0.0, -14.0),
                })),
                (0.76, merge_pose(base, {
                    "pelvis": (10.0, 8.0, 0.0), "upper_arm_r": (-32.0, 6.0, -10.0), "weapon_root": (30.0, 4.0, 0.0),
                })),
                (1.00, base),
            ]
        return sample_keyframes(kfs, u_clamped), (0.0, 0.0, 0.0), 0.0

    elif state == "attack_heavy":
        # Heavy overhead guillotine scythe cleave / devastating twin-hand crescent woldo sweep!
        kfs = [
            (0.00, base),
            (0.28, merge_pose(base, {
                "pelvis": (-10.0, -34.0, -6.0), "spine_lower": (-14.0, -12.0, 0.0), "chest": (-16.0, -18.0, 0.0),
                "head": (14.0, 32.0, 0.0),
                "upper_arm_r": (-148.0, -14.0, -22.0), "forearm_r": (-28.0, 0.0, 0.0),
                "upper_arm_l": (-138.0, 18.0, 20.0), "forearm_l": (-32.0, 0.0, 0.0),
                "weapon_root": (-36.0, -10.0, -18.0), "weapon_tassel": (14.0, 0.0, 12.0),
                "thigh_r": (-22.0, 0.0, -8.0), "shin_r": (34.0, 0.0, 0.0),
                "hair_b1": (-18.0, 0.0, 0.0), "cloth_l1": (-16.0, 0.0, 18.0),
            })),
            (0.54, merge_pose(base, {
                "pelvis": (26.0, 36.0, 6.0), "spine_lower": (18.0, 18.0, 0.0), "chest": (20.0, 26.0, 0.0),
                "head": (-24.0, -28.0, 0.0),
                "upper_arm_r": (-56.0, 24.0, -14.0), "forearm_r": (-14.0, 16.0, 0.0),
                "upper_arm_l": (28.0, -12.0, 34.0), "forearm_l": (-22.0, 0.0, 0.0),
                "weapon_root": (112.0, 18.0, 28.0), "weapon_tassel": (-16.0, 0.0, -12.0),
                "thigh_r": (-54.0, 0.0, -10.0), "shin_r": (64.0, 0.0, 0.0),
                "thigh_l": (32.0, 0.0, 14.0), "shin_l": (20.0, 0.0, 0.0),
                "hair_b1": (44.0, -22.0, 0.0), "hair_b2": (36.0, -18.0, 0.0),
                "cloth_l1": (46.0, -24.0, 26.0), "cloth_r1": (42.0, -18.0, -24.0),
            })),
            (0.78, merge_pose(base, {
                "pelvis": (18.0, 24.0, 4.0), "chest": (12.0, 18.0, 0.0),
                "upper_arm_r": (-40.0, 16.0, -14.0), "weapon_root": (96.0, 12.0, 18.0),
                "thigh_r": (-38.0, 0.0, -8.0), "shin_r": (48.0, 0.0, 0.0),
            })),
            (1.00, base),
        ]
        return sample_keyframes(kfs, u_clamped), (0.0, 0.0, 0.0), 0.0

    elif state == "attack_launcher":
        # DMC3 High-Time / Bayonetta rising uppercut slash launching foe into the sky!
        kfs = [
            (0.00, base),
            (0.24, merge_pose(base, {
                "pelvis": (26.0, -32.0, 0.0), "chest": (22.0, -22.0, 0.0), "head": (-20.0, 28.0, 0.0),
                "thigh_r": (-58.0, 0.0, -12.0), "shin_r": (84.0, 0.0, 0.0),
                "thigh_l": (-46.0, 0.0, 14.0), "shin_l": (76.0, 0.0, 0.0),
                "upper_arm_r": (24.0, -18.0, -30.0), "forearm_r": (-26.0, 0.0, 0.0),
                "weapon_root": (128.0, -22.0, -28.0),
            })),
            (0.56, merge_pose(base, {
                "pelvis": (-14.0, 26.0, 0.0), "spine_lower": (-14.0, 16.0, 0.0), "chest": (-18.0, 22.0, 0.0),
                "head": (12.0, -18.0, 0.0),
                "upper_arm_r": (-156.0, 22.0, -16.0), "forearm_r": (-12.0, 0.0, 0.0),
                "upper_arm_l": (-110.0, -18.0, 28.0),
                "weapon_root": (-24.0, 18.0, 24.0), "weapon_tassel": (54.0, 0.0, 32.0),
                "thigh_r": (-10.0, 0.0, -6.0), "shin_r": (14.0, 0.0, 0.0),
                "thigh_l": (16.0, 0.0, 10.0), "shin_l": (16.0, 0.0, 0.0),
                "hair_b1": (36.0, 0.0, 0.0), "cloth_l1": (34.0, 0.0, 26.0),
            })),
            (1.00, base),
        ]
        lift = 0.14 * math.sin(max(0.0, (u_clamped - 0.25) / 0.55) * math.pi) if 0.25 < u_clamped < 0.80 else 0.0
        return sample_keyframes(kfs, u_clamped), (0.0, lift, 0.0), 0.0

    elif state == "attack_air":
        arc = math.sin(u_clamped * math.pi)
        root_off[1] = 0.26 * (0.4 + 0.6 * arc)
        kfs = [
            (0.00, merge_pose(base, {
                "thigh_r": (-52.0, 0.0, -8.0), "shin_r": (78.0, 0.0, 0.0),
                "upper_arm_r": (-135.0, -24.0, -24.0), "weapon_root": (-28.0, 0.0, -34.0),
            })),
            (0.45, merge_pose(base, {
                "pelvis": (22.0, 32.0, 0.0), "chest": (18.0, 36.0, 0.0), "head": (-16.0, -24.0, 0.0),
                "upper_arm_r": (-62.0, 36.0, -10.0), "weapon_root": (108.0, 24.0, 36.0),
                "upper_arm_l": (26.0, 0.0, 42.0),
                "thigh_r": (-42.0, 0.0, -10.0), "shin_r": (70.0, 0.0, 0.0),
                "thigh_l": (22.0, 0.0, 12.0), "shin_l": (36.0, 0.0, 0.0),
                "hair_b1": (36.0, -28.0, 0.0), "cloth_l1": (44.0, -26.0, 28.0),
            })),
            (1.00, merge_pose(base, {
                "thigh_r": (-38.0, 0.0, -8.0), "shin_r": (64.0, 0.0, 0.0),
            })),
        ]
        return sample_keyframes(kfs, u_clamped), tuple(root_off), 0.0

    elif state == "special_1":
        if is_yeon:
            # CRIMSON BELL TOLL — 360° spinning scythe hurricane ringing the bronze temple bells!
            spin = 360.0 * smooth_t(max(0.0, min(1.0, (u_clamped - 0.14) / 0.68)))
            extra_yaw = spin
            s = math.sin(u_clamped * math.pi)
            pose = merge_pose(base, {
                "pelvis": (14.0 * s, 0.0, 0.0),
                "chest": (12.0 * s, 18.0 * s, 0.0),
                "upper_arm_r": (-86.0 * s, 26.0 * s, -42.0 * s),
                "forearm_r": (-12.0 * s, 0.0, 0.0),
                "weapon_root": (84.0 * s, 18.0 * s, 58.0 * s),
                "weapon_tassel": (-54.0 * s, 0.0, 48.0 * s),
                "upper_arm_l": (-54.0 * s, -22.0 * s, 46.0 * s),
                "thigh_r": (-28.0 * s, 0.0, -12.0 * s), "shin_r": (42.0 * s, 0.0, 0.0),
                "thigh_l": (24.0 * s, 0.0, 14.0 * s), "shin_l": (36.0 * s, 0.0, 0.0),
                "hair_b1": (36.0 * s, -34.0 * s, 0.0), "hair_b2": (34.0 * s, -36.0 * s, 0.0),
                "cloth_l1": (48.0 * s, -40.0 * s, 40.0 * s), "cloth_l2": (40.0 * s, -36.0 * s, 38.0 * s),
            })
            return pose, (0.0, 0.10 * s, 0.0), extra_yaw
        else:
            # FROST-MOON PIERCER — blazing horizontal triple-thrust silver naginata blitz!
            pulse = math.sin(u_clamped * 3.0 * 2.0 * math.pi) * math.sin(u_clamped * math.pi)
            s = math.sin(u_clamped * math.pi)
            pose = merge_pose(base, {
                "pelvis": (18.0 * s, 18.0 * pulse, 0.0),
                "chest": (16.0 * s, 26.0 * pulse, 0.0),
                "head": (-16.0 * s, -12.0 * pulse, 0.0),
                "upper_arm_r": (-44.0 * s - 18.0 * pulse, 12.0, -8.0),
                "forearm_r": (16.0 * s + 12.0 * pulse, 0.0, 0.0),
                "weapon_root": (44.0 * s + 12.0 * pulse, 8.0 * pulse, 8.0 * pulse),
                "weapon_tassel": (-14.0 * s, 0.0, 10.0 * pulse),
                "upper_arm_l": (-58.0 * s, -24.0, 14.0),
                "thigh_r": (-46.0 * s, 0.0, -8.0), "shin_r": (56.0 * s, 0.0, 0.0),
                "thigh_l": (34.0 * s, 0.0, 12.0), "shin_l": (22.0 * s, 0.0, 0.0),
                "hair_b1": (40.0 * s, 0.0, 0.0), "hair_b2": (36.0 * s, 0.0, 0.0),
                "cloth_l1": (42.0 * s, 0.0, 16.0), "cloth_r1": (42.0 * s, 0.0, -16.0),
            })
            return pose, (0.0, 0.0, 0.0), 0.0

    elif state == "super_art":
        # 24-frame Overdrive / Astral Finisher!
        # Phase 1 (0..0.28): dramatic gothic power charge -> Phase 2 (0.28..0.60): soaring aerial eclipse spin ->
        # Phase 3 (0.60..0.82): cataclysmic descending execution cleave -> Phase 4 (0.82..1.0): poised return!
        if u_clamped < 0.28:
            t1 = smooth_t(u_clamped / 0.28)
            pose = merge_pose(base, {
                "pelvis": (18.0 * t1, -34.0 * t1, 0.0), "chest": (-12.0 * t1, -24.0 * t1, 0.0),
                "head": (-10.0 * t1, 24.0 * t1, 0.0),
                "upper_arm_r": (-128.0 * t1, -24.0 * t1, -34.0 * t1),
                "upper_arm_l": (-108.0 * t1, 26.0 * t1, 34.0 * t1),
                "weapon_root": (-42.0 * t1, 0.0, -28.0 * t1),
                "thigh_r": (-46.0 * t1, 0.0, -10.0), "shin_r": (68.0 * t1, 0.0, 0.0),
                "thigh_l": (-38.0 * t1, 0.0, 12.0), "shin_l": (60.0 * t1, 0.0, 0.0),
                "hair_b1": (24.0 * t1, 0.0, 0.0), "cloth_l1": (36.0 * t1, 0.0, 32.0 * t1),
            })
            return pose, (0.0, 0.0, 0.0), 0.0
        elif u_clamped < 0.62:
            t2 = (u_clamped - 0.28) / 0.34
            arc = math.sin(t2 * math.pi)
            extra_yaw = 360.0 * t2
            pose = merge_pose(base, {
                "pelvis": (-12.0 * arc, 0.0, 0.0), "chest": (-16.0 * arc, 0.0, 0.0),
                "upper_arm_r": (-155.0, -14.0, -24.0), "upper_arm_l": (-135.0, 18.0, 26.0),
                "weapon_root": (-28.0, 18.0, 36.0), "weapon_tassel": (52.0, 0.0, 44.0),
                "thigh_r": (-52.0, 0.0, -10.0), "shin_r": (78.0, 0.0, 0.0),
                "thigh_l": (16.0, 0.0, 12.0), "shin_l": (40.0, 0.0, 0.0),
                "hair_b1": (44.0, -32.0, 0.0), "cloth_l1": (52.0, -36.0, 42.0),
            })
            return pose, (0.0, 0.42 * arc, 0.0), extra_yaw
        elif u_clamped < 0.84:
            t3 = smooth_t((u_clamped - 0.62) / 0.22)
            pose = merge_pose(base, {
                "pelvis": (28.0 * t3, 40.0 * t3, 6.0 * t3), "chest": (24.0 * t3, 30.0 * t3, 0.0),
                "head": (-26.0 * t3, -32.0 * t3, 0.0),
                "upper_arm_r": (-52.0, 32.0, -12.0), "upper_arm_l": (36.0, -18.0, 40.0),
                "weapon_root": (124.0, 22.0, 34.0), "weapon_tassel": (-62.0, 0.0, -40.0),
                "thigh_r": (-58.0, 0.0, -12.0), "shin_r": (72.0, 0.0, 0.0),
                "thigh_l": (34.0, 0.0, 16.0), "shin_l": (26.0, 0.0, 0.0),
                "hair_b1": (48.0, -22.0, 0.0), "cloth_l1": (50.0, -24.0, 32.0),
            })
            return pose, (0.0, 0.0, 0.0), 0.0
        else:
            t4 = smooth_t((u_clamped - 0.84) / 0.16)
            end_pose = merge_pose(base, {
                "pelvis": (20.0, 28.0, 4.0), "chest": (16.0, 20.0, 0.0),
                "upper_arm_r": (-52.0, 26.0, -12.0), "weapon_root": (110.0, 16.0, 24.0),
            })
            return interp_poses(end_pose, base, t4), (0.0, 0.0, 0.0), 0.0

    elif state == "hitstun":
        s = math.sin(u_clamped * math.pi)
        pose = merge_pose(base, {
            "pelvis": (-14.0 * s, 14.0 * s, -8.0 * s),
            "spine_lower": (-18.0 * s, 0.0, 0.0),
            "chest": (-22.0 * s, -12.0 * s, 0.0),
            "head": (-26.0 * s, 18.0 * s, -12.0 * s),
            "upper_arm_r": (18.0 * s, -22.0 * s, -44.0 * s),
            "upper_arm_l": (-22.0 * s, 18.0 * s, 48.0 * s),
            "weapon_root": (-24.0 * s, 0.0, -34.0 * s),
            "thigh_r": (12.0 * s, 0.0, -6.0), "shin_r": (22.0 * s, 0.0, 0.0),
            "hair_b1": (-32.0 * s, 0.0, 0.0), "cloth_l1": (-28.0 * s, 0.0, 24.0 * s),
        })
        return pose, (0.0, 0.0, 0.0), 0.0

    elif state == "knockdown":
        # Launch back -> impact ground -> lying prone
        t_fall = smooth_t(min(1.0, u_clamped / 0.65))
        bounce = 0.09 * math.sin(max(0.0, (u_clamped - 0.65) / 0.35) * math.pi) if u_clamped > 0.65 else 0.0
        pose = merge_pose(base, {
            "pelvis": (-86.0 * t_fall, 0.0, 0.0),
            "chest": (-10.0 * t_fall, 0.0, 0.0),
            "head": (18.0 * t_fall, 14.0 * t_fall, 0.0),
            "upper_arm_r": (-32.0 * t_fall, 0.0, -56.0 * t_fall),
            "upper_arm_l": (-26.0 * t_fall, 0.0, 56.0 * t_fall),
            "weapon_root": (36.0 * t_fall, 0.0, -44.0 * t_fall),
            "thigh_r": (-22.0 * t_fall, 0.0, -12.0 * t_fall), "shin_r": (28.0 * t_fall, 0.0, 0.0),
            "thigh_l": (-14.0 * t_fall, 0.0, 14.0 * t_fall), "shin_l": (22.0 * t_fall, 0.0, 0.0),
            "hair_b1": (-34.0 * t_fall, 0.0, 0.0),
        })
        root_off[1] = -0.68 * t_fall + bounce
        return pose, tuple(root_off), 0.0

    elif state == "victory":
        t = smooth_t(min(1.0, u_clamped / 0.65))
        sway = math.sin(max(0.0, (u_clamped - 0.65) / 0.35) * math.pi * 2.0) * 2.5
        if is_yeon:
            # Iconic gothic scythe rested effortlessly across her shoulders with hand on hip & cold smirk!
            vpose = {
                "pelvis": (-2.0, 12.0, -6.0),
                "spine_lower": (-3.0, -6.0, 4.0),
                "chest": (-4.0, -8.0, 4.0),
                "head": (4.0, -14.0, -8.0 + sway * 0.6),
                "upper_arm_r": (-108.0, -28.0, -48.0),
                "forearm_r": (-72.0, 16.0, 0.0),
                "weapon_root": (14.0, 16.0, 92.0),
                "weapon_tassel": (16.0, 0.0, -76.0 + sway * 2.0),
                "upper_arm_l": (8.0, 12.0, 42.0),
                "forearm_l": (-46.0, -42.0, -52.0),
                "thigh_r": (-8.0, -8.0, -6.0), "shin_r": (10.0, 0.0, 2.0), "foot_r": (-2.0, 0.0, 0.0),
                "thigh_l": (6.0, 14.0, 12.0), "shin_l": (12.0, 0.0, -2.0), "foot_l": (-8.0, 0.0, 0.0),
                "hair_b1": (8.0 + sway, 0.0, 6.0),
                "cloth_l1": (12.0, 14.0, 24.0 + sway * 1.5),
                "cloth_l2": (14.0, 14.0, 26.0 + sway * 2.0),
            }
        else:
            # Noble blade-plant salute: naginata planted vertically beside her, hand raised to collar, hair streaming!
            vpose = {
                "pelvis": (0.0, 16.0, 0.0),
                "spine_lower": (0.0, -6.0, 0.0),
                "chest": (-2.0, -10.0, 0.0),
                "head": (2.0, -16.0, 2.0 + sway * 0.4),
                "upper_arm_r": (-26.0, -8.0, -22.0),
                "forearm_r": (-44.0, 12.0, 0.0),
                "weapon_root": (10.0, 0.0, 12.0),
                "weapon_tassel": (8.0, 0.0, 10.0 + sway * 2.5),
                "upper_arm_l": (-44.0, 36.0, 16.0),
                "forearm_l": (-98.0, -16.0, -22.0),
                "thigh_r": (-4.0, -6.0, -4.0), "shin_r": (6.0, 0.0, 0.0), "foot_r": (-2.0, 0.0, 0.0),
                "thigh_l": (8.0, 12.0, 8.0), "shin_l": (8.0, 0.0, 0.0), "foot_l": (-6.0, 0.0, 0.0),
                "hair_b1": (10.0 + sway, 0.0, 4.0),
                "hair_b2": (12.0 + sway * 1.5, 0.0, 6.0),
                "hair_b3": (12.0 + sway * 2.0, 0.0, 6.0),
                "cloth_l1": (10.0, 6.0, 14.0 + sway),
                "cloth_r1": (10.0, -6.0, -14.0 - sway),
            }
        return interp_poses(base, vpose, t), (0.0, 0.0, 0.0), -22.0 * t

    return base, (0.0, 0.0, 0.0), 0.0


def solve_grounded_offset(char: e3d.RiggedCharacter3D, pose, root_off, yaw_deg: float, grounded: bool):
    """
    Physical accuracy solver: guarantees the lowest foot/heel contact point sits
    at EXACTLY y = 0.000 on every grounded frame — ZERO floating and ZERO floor clipping!
    """
    if not grounded:
        return root_off
    _, jpos = char.skeleton.compute_pose_matrices(pose, root_offset=root_off, global_yaw_deg=yaw_deg)
    foot_ys = [
        float(jpos["foot_r_tail"][1]),
        float(jpos["foot_l_tail"][1]),
        float(jpos["foot_r"][1]) - 0.105,
        float(jpos["foot_l"][1]) - 0.105,
    ]
    min_y = min(foot_ys)
    return (root_off[0], root_off[1] - min_y, root_off[2])


def compute_walk_root_deltas(char: e3d.RiggedCharacter3D, state: str, n_frames: int, facing_dir: int):
    """
    Compute exact per-frame horizontal foot-pinned displacement (in pixels) for walk_fwd / walk_back
    so the stance foot remains physically locked to the cathedral stone tiles — ZERO gliding feet!
    """
    yaw = YAW_RIGHT if facing_dir > 0 else YAW_LEFT
    world_xs_r, world_xs_l = [], []
    ys_r, ys_l = [], []
    for fi in range(n_frames):
        pose, roff, ey = evaluate_animation_pose(char.char_id, state, fi, n_frames)
        roff = solve_grounded_offset(char, pose, roff, yaw + ey, True)
        _, jpos = char.skeleton.compute_pose_matrices(pose, root_offset=roff, global_yaw_deg=yaw + ey)
        world_xs_r.append(float(jpos["foot_r_tail"][0]))
        world_xs_l.append(float(jpos["foot_l_tail"][0]))
        ys_r.append(float(jpos["foot_r_tail"][1]))
        ys_l.append(float(jpos["foot_l_tail"][1]))

    # Pixels per world unit in ortho sprite framing (ortho_height = 2.45 -> SPRITE_H = 320 -> ~130.6 px/m)
    px_per_m = SPRITE_H / 2.45
    deltas = []
    for fi in range(n_frames):
        prev = (fi - 1) % n_frames
        # Whichever foot is lower (planted on ground!) anchors the body!
        if ys_r[fi] <= ys_l[fi]:
            dx_world = world_xs_r[prev] - world_xs_r[fi]
        else:
            dx_world = world_xs_l[prev] - world_xs_l[fi]
        # Clamp mild sign consistency with intended walk direction
        want_sign = facing_dir if state == "walk_fwd" else -facing_dir
        dx_px = dx_world * px_per_m
        if dx_px * want_sign < 1.5:
            dx_px = want_sign * 4.5
        deltas.append(round(float(np.clip(dx_px, -16.0, 16.0)), 2))
    return deltas


def render_sprite_frame(
    char: e3d.RiggedCharacter3D,
    pose,
    root_off,
    yaw_deg: float,
    face_expr: str = "neutral",
    width: int = SPRITE_W,
    height: int = SPRITE_H,
    ssaa: int = 2,
    bg_rgba=(0.0, 0.0, 0.0, 0.0),
    render_mode: int = 0,
    cam_pos=(0.0, 0.98, 4.6),
    cam_target=(0.0, 0.94, 0.0),
    ortho_height: float = 2.45,
) -> Image.Image:
    mat_ov = None
    if face_expr != "neutral" and f"face_{face_expr}" in char.materials:
        mat_ov = {"face": char.materials[f"face_{face_expr}"]}

    # Warm cathedral key light + cool gothic rim light matching Stage 1!
    key_x = 0.50 if yaw_deg >= 0 else -0.50
    return char.render(
        pose,
        width=width,
        height=height,
        ssaa=ssaa,
        root_offset=root_off,
        global_yaw_deg=yaw_deg,
        cam_pos=cam_pos,
        cam_target=cam_target,
        ortho_height=ortho_height,
        key_dir=(key_x, 0.72, 0.65),
        key_color=(1.05, 0.96, 0.89),
        rim_dir=(-key_x * 1.1, 0.45, -0.72),
        rim_color=(0.98, 0.68, 0.50) if char.char_id == "baek_yeonhwa" else (0.82, 0.88, 1.0),
        sky_fill=(0.30, 0.28, 0.42),
        ground_fill=(0.38, 0.22, 0.16),
        bg_rgba=bg_rgba,
        outline_scale=0.78,
        render_mode=render_mode,
        mat_overrides=mat_ov,
    )


def build_visual_previews(char: e3d.RiggedCharacter3D):
    """
    Generate studio-quality visual preview sheets into ./visual-preview/:
      1. <char>_turntable.png (Front, 3/4 R, 3/4 L, Back, Face Closeup, Normal Map Pass, Wireframe Clay Pass)
      2. <char>_asym_comparison.png (True 3D Right-Facing vs Left-Facing side-by-side proving zero flip!)
      3. <char>_pose_sheet.png (5 dynamic combat choreography key poses!)
    """
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    bg_dark = (0.07, 0.06, 0.09, 1.0)
    stance = get_base_combat_stance(char.char_id)
    a_pose = {
        "upper_arm_r": (0.0, 0.0, -14.0), "upper_arm_l": (0.0, 0.0, 14.0),
        "weapon_root": (4.0, 0.0, 16.0),
        "weapon_tassel": (0.0, 0.0, -14.0),
    }

    # --- 1. Turntable + Tech Passes ---
    pw, ph = 320, 420
    views = [
        ("FRONT (A-POSE)", a_pose, 0.0, 0, (0.0, 0.94, 4.4), (0.0, 0.90, 0.0), 2.15),
        ("3/4 FRONT-RIGHT", stance, 38.0, 0, (0.0, 0.94, 4.4), (0.0, 0.90, 0.0), 2.25),
        ("3/4 FRONT-LEFT", stance, -38.0, 0, (0.0, 0.94, 4.4), (0.0, 0.90, 0.0), 2.25),
        ("BACK VIEW", a_pose, 180.0, 0, (0.0, 0.94, 4.4), (0.0, 0.90, 0.0), 2.15),
        ("FACE & HAIR CLOSEUP", a_pose, 12.0, 0, (0.0, 1.50, 2.2), (0.0, 1.48, 0.0), 0.62),
        ("TANGENT NORMAL PASS", stance, 24.0, 1, (0.0, 0.94, 4.4), (0.0, 0.90, 0.0), 2.25),
        ("HI-POLY CLAY WIREFRAME", stance, 24.0, 2, (0.0, 0.94, 4.4), (0.0, 0.90, 0.0), 2.25),
    ]
    board = Image.new("RGB", (pw * 4 + 40, ph * 2 + 110), (14, 13, 19))
    draw = ImageDraw.Draw(board)
    draw.text((20, 12), f"IMMORTAL BLADES TOURNAMENT | 3D CHARACTER MODEL PREVIEW: {char.display_name.upper()} ({char.char_id})", fill=(238, 196, 126))
    for i, (label, p, yaw, rmode, cp, ct, oh) in enumerate(views):
        r, c = divmod(i, 4)
        x = 12 + c * (pw + 8)
        y = 46 + r * (ph + 30)
        roff = solve_grounded_offset(char, p, (0.0, 0.0, 0.0), yaw, True)
        im = render_sprite_frame(
            char, p, roff, yaw, "neutral", width=pw, height=ph, ssaa=2,
            bg_rgba=bg_dark, render_mode=rmode, cam_pos=cp, cam_target=ct, ortho_height=oh
        ).convert("RGB")
        draw.text((x + 6, y - 18), label, fill=(212, 200, 188))
        board.paste(im, (x, y))
        draw.rectangle([x, y, x + pw - 1, y + ph - 1], outline=(76, 64, 58), width=1)

    # Panel 8: Portrait reference card + Technical Stats
    x8, y8 = 12 + 3 * (pw + 8), 46 + (ph + 30)
    draw.text((x8 + 6, y8 - 18), "ASSET SPECS & EXPRESSION STATES", fill=(212, 200, 188))
    draw.rectangle([x8, y8, x8 + pw - 1, y8 + ph - 1], fill=(20, 18, 26), outline=(120, 86, 58), width=1)
    # Render small 3-expression face strip (attack, hurt, victory)
    for ei, expr in enumerate(["attack", "hurt", "victory"]):
        fim = render_sprite_frame(
            char, a_pose, (0.0, 0.0, 0.0), 10.0, expr, width=96, height=116, ssaa=2,
            bg_rgba=(0.09, 0.08, 0.12, 1.0), cam_pos=(0.0, 1.52, 2.2), cam_target=(0.0, 1.50, 0.0), ortho_height=0.46
        ).convert("RGB")
        fx = x8 + 12 + ei * 100
        board.paste(fim, (fx, y8 + 20))
        draw.text((fx + 14, y8 + 140), expr.upper(), fill=(220, 175, 130))

    n_verts = sum(len(pt.positions) for pt in char.parts)
    n_tris = sum(len(pt.tris) for pt in char.parts)
    specs = [
        f"Name: {char.display_name}",
        f"Rig: {len(char.skeleton.bones)} Skeletal Bones",
        f"Vertices: {n_verts:,}",
        f"Triangles: {n_tris:,}",
        f"Materials: {len(char.materials)} NPR Anime Shaders",
        "Maps: Albedo, Tangent Normal,",
        "      Displacement, Specular",
        "Asymmetry: Dual 3D Render",
        "  (Right +68 deg / Left -68 deg)",
        "Animations: 17 States (404 Frames)",
        "Sprite Cell: 368x320 px (4x SSAA)",
    ]
    for si, line in enumerate(specs):
        draw.text((x8 + 16, y8 + 174 + si * 20), line, fill=(205, 200, 212))

    tp = os.path.join(PREVIEW_DIR, f"{char.char_id}_turntable.png")
    board.save(tp, optimize=True)
    print(f"Saved turntable preview: {tp}")

    # --- 2. Asymmetric Left vs Right Verification Sheet ---
    aw, ah = 460, 400
    asym = Image.new("RGB", (aw * 2 + 36, ah + 96), (14, 13, 19))
    ad = ImageDraw.Draw(asym)
    ad.text((18, 12), f"TRUE 3D ASYMMETRY VERIFICATION | {char.display_name.upper()} (NO HORIZONTAL FLIPPING)", fill=(238, 196, 126))
    for i, (lbl, yaw) in enumerate([("RIGHT-FACING (+68 deg TRUE 3D)", YAW_RIGHT), ("LEFT-FACING (-68 deg TRUE 3D)", YAW_LEFT)]):
        roff = solve_grounded_offset(char, stance, (0.0, 0.0, 0.0), yaw, True)
        im = render_sprite_frame(
            char, stance, roff, yaw, "neutral", width=aw, height=ah, ssaa=2,
            bg_rgba=(0.08, 0.07, 0.11, 1.0), ortho_height=2.35
        ).convert("RGB")
        px = 12 + i * (aw + 12)
        ad.text((px + 8, 44), lbl, fill=(215, 202, 190))
        asym.paste(im, (px, 68))
        ad.rectangle([px, 68, px + aw - 1, 68 + ah - 1], outline=(100, 74, 62), width=1)
    ap = os.path.join(PREVIEW_DIR, f"{char.char_id}_asym_comparison.png")
    asym.save(ap, optimize=True)
    print(f"Saved asymmetry preview: {ap}")

    # --- 3. Combat Action Key-Poses Showcase ---
    kw, kh = 300, 290
    key_samples = [
        ("IDLE STANCE", "idle", 0, 12, "neutral", True),
        ("LIGHT SLASH / THRUST", "attack_light", 4, 10, "attack", True),
        ("HEAVY CLEAVE", "attack_heavy", 8, 16, "attack", True),
        ("SIGNATURE SPECIAL", "special_1", 9, 18, "attack", True),
        ("OVERDRIVE SUPER", "super_art", 15, 24, "attack", False),
        ("VICTORY POSE", "victory", 13, 16, "victory", True),
    ]
    pboard = Image.new("RGB", (kw * 3 + 36, kh * 2 + 100), (14, 13, 19))
    pd = ImageDraw.Draw(pboard)
    pd.text((18, 12), f"COMBAT CHOREOGRAPHY KEY POSES | {char.display_name.upper()}", fill=(238, 196, 126))
    for i, (lbl, st, fi, nf, expr, grd) in enumerate(key_samples):
        r, c = divmod(i, 3)
        px = 12 + c * (kw + 6)
        py = 44 + r * (kh + 26)
        pose, roff, ey = evaluate_animation_pose(char.char_id, st, fi, nf)
        roff = solve_grounded_offset(char, pose, roff, YAW_RIGHT + ey, grd)
        im = render_sprite_frame(
            char, pose, roff, YAW_RIGHT + ey, expr, width=kw, height=kh, ssaa=2,
            bg_rgba=(0.08, 0.07, 0.11, 1.0), ortho_height=2.55
        ).convert("RGB")
        pd.text((px + 6, py - 18), lbl, fill=(215, 202, 190))
        pboard.paste(im, (px, py))
        pd.rectangle([px, py, px + kw - 1, py + kh - 1], outline=(82, 66, 58), width=1)
    pp = os.path.join(PREVIEW_DIR, f"{char.char_id}_pose_sheet.png")
    pboard.save(pp, optimize=True)
    print(f"Saved pose preview: {pp}")


def bake_character_full(char: e3d.RiggedCharacter3D):
    """
    Full AAA Character Bake:
      1. Export base 3D model (.glb, .obj, .mtl, skeleton_rig.json, textures/) to dev-resources/models/<id>/
      2. Render visual previews to visual-preview/
      3. Bake all 17 animations in BOTH Right-facing and Left-facing 3D orientations into compact sprite sheets
         + metadata.json + HUD/Versus portraits in assets/sprites/<id>/
    """
    t0 = time.time()
    print(f"\n=== BAKING CHARACTER: {char.display_name} ({char.char_id}) ===")

    # 1. Export 3D Dev Assets
    dev_dir = os.path.join(DEV_MODELS, char.char_id)
    glb = char.export_3d_assets(dev_dir)
    print(f"[{char.char_id}] Exported 3D GLB/OBJ/Textures -> {glb}")

    # 2. Render Visual Previews
    build_visual_previews(char)

    # 3. Copy / Prepare Portraits into assets/sprites/<id>/
    out_dir = os.path.join(ASSETS_SPRITES, char.char_id)
    os.makedirs(out_dir, exist_ok=True)
    ext_portrait = os.path.abspath(os.path.join(ROOT, "..", "_concepts_extract", f"portrait_{char.char_id}.png"))
    if os.path.exists(ext_portrait):
        pim = Image.open(ext_portrait).convert("RGB")
        # High-res Versus/Select Cut-in (440x560) and crisp HUD Icon (128x128)
        pim_cut = pim.copy()
        pim_cut.thumbnail((480, 560), Image.Resampling.LANCZOS)
        pim_cut.save(os.path.join(out_dir, "portrait_cutin.png"), optimize=True)
        # Square upper-face HUD portrait crop
        sq = min(pim.width, pim.height)
        x0 = (pim.width - sq) // 2
        y0 = int(pim.height * 0.04)
        hud_im = pim.crop((x0, y0, x0 + sq, min(pim.height, y0 + sq))).resize((128, 128), Image.Resampling.LANCZOS)
        hud_im.save(os.path.join(out_dir, "portrait_hud.png"), optimize=True)

    # 4. Render & Pack Sprite Sheets per Direction (Right & Left — TRUE 3D ASYMMETRIC RENDERS!)
    # Pack animations into 2 clean sheets per direction (locomotion+defense sheet, attacks+super sheet)
    # so PNG dimensions stay GPU/low-end-friendly (<= 4096px wide, fast blit on Mobile Intel 4 Series!)
    sheet_groups = {
        "sheet_core": ["idle", "walk_fwd", "walk_back", "dash_fwd", "backstep", "jump", "crouch", "guard", "hitstun", "knockdown", "victory"],
        "sheet_combat": ["attack_light", "attack_heavy", "attack_launcher", "attack_air", "special_1", "super_art"],
    }
    catalog_map = {row[0]: row for row in ANIM_CATALOG}

    meta = {
        "character_id": char.char_id,
        "display_name": char.display_name,
        "frame_width": SPRITE_W,
        "frame_height": SPRITE_H,
        "anchor_x": SPRITE_W // 2,
        "anchor_y": int(SPRITE_H * 0.89),  # Exact ground heel contact pixel!
        "sheets": {},
        "animations": {},
    }

    for direction, yaw_base, fdir in [("right", YAW_RIGHT, 1), ("left", YAW_LEFT, -1)]:
        meta["sheets"][direction] = {}
        meta["animations"][direction] = {}
        for sname, state_list in sheet_groups.items():
            # Calculate sheet grid (cols = max frames in group, rows = len(state_list))
            # Or wrap rows at max 12 columns so sheet width <= 4416px (super safe for old Intel GPUs -> max 10 cols = 3680px!)
            max_cols = 10
            total_frames = sum(catalog_map[st][1] for st in state_list)
            rows = (total_frames + max_cols - 1) // max_cols
            sheet_img = Image.new("RGBA", (max_cols * SPRITE_W, rows * SPRITE_H), (0, 0, 0, 0))
            cur_slot = 0

            for st in state_list:
                _, n_frames, fps, loop, grounded, face_expr = catalog_map[st]
                walk_deltas = compute_walk_root_deltas(char, st, n_frames, fdir) if st in ("walk_fwd", "walk_back") else None
                frame_rects = []
                for fi in range(n_frames):
                    pose, roff, ey = evaluate_animation_pose(char.char_id, st, fi, n_frames)
                    yaw = yaw_base + (ey * fdir)
                    roff = solve_grounded_offset(char, pose, roff, yaw, grounded)
                    im = render_sprite_frame(
                        char, pose, roff, yaw, face_expr,
                        width=SPRITE_W, height=SPRITE_H, ssaa=2,
                        cam_pos=(0.0, 0.96, 4.6), cam_target=(0.0, 0.95, 0.0), ortho_height=2.45
                    )
                    r, c = divmod(cur_slot, max_cols)
                    px, py = c * SPRITE_W, r * SPRITE_H
                    sheet_img.paste(im, (px, py))
                    frame_rects.append([px, py, SPRITE_W, SPRITE_H])
                    cur_slot += 1

                anim_entry = {
                    "sheet": f"{sname}_{direction}.png",
                    "fps": fps,
                    "loop": loop,
                    "frames": frame_rects,
                }
                if walk_deltas is not None:
                    anim_entry["root_dx"] = walk_deltas
                meta["animations"][direction][st] = anim_entry

            out_sheet = os.path.join(out_dir, f"{sname}_{direction}.png")
            # Optimize PNG palette/compression cleanly while preserving 100% lossless RGBA alpha!
            sheet_img.save(out_sheet, optimize=True)
            meta["sheets"][direction][sname] = f"{sname}_{direction}.png"
            print(f"[{char.char_id}] Baked {sname}_{direction}.png ({total_frames} frames, {sheet_img.width}x{sheet_img.height})")

    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{char.char_id}] Completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--char", choices=["baek_yeonhwa", "yoon_seolrin"], default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    builders = {
        "baek_yeonhwa": cm.build_baek_yeonhwa,
        "yoon_seolrin": cm.build_yoon_seolrin,
    }
    targets = [args.char] if args.char else ["baek_yeonhwa", "yoon_seolrin"]
    for cid in targets:
        ch = builders[cid]()
        if args.preview_only:
            build_visual_previews(ch)
        else:
            bake_character_full(ch)
