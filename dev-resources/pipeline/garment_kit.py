"""
Immortal Blades Tournament - Garment Kit v1 (production cloth modelling helpers).

Why this exists (lessons from the quality audit of the v6 characters):
  * Skirts were open single-sided cones whose top edge floated at hip radius -> a visible flat "lid" over the corset/blazer,
    zero thickness at the hem (paper-doll read in profile); pleats were only +-1.2 cm and then erased by the cloth solver.
  * Tattered trains were flat rectangular grids relying on alpha-cut noise to fake a ragged silhouette.

Rules enforced by this kit for every garment from now on:
  1. A skirt starts HUGGING the body at the waist (radius sampled from the real torso profile) and flares by metres, not percent.
  2. Skirts are one continuous double-layer surface: outer shell -> rounded hem lip -> inner lining. Real thickness, real inside.
  3. Folds / pleats are authored in metres (amplitude grows from waist to hem) and carry per-vertex AO so the cel shader
     gets a crisp shadow in every valley and under the garment above (contact shadow).
  4. Ragged hems are modelled as geometry (tapered shard panels with curvature), never as alpha noise on a rectangle.
"""
import math
from typing import Callable, List, Optional, Tuple

import numpy as np

import engine3d as e3d

# Torso rings of mesh_subd.build_unified_anime_body (kept in sync; garments hug the real body).
_TORSO_Y = np.array([0.838, 0.882, 0.930, 0.984, 1.050, 1.110, 1.162, 1.212, 1.258, 1.298, 1.338, 1.368, 1.412, 1.474], np.float32)
_STYLE = {
    "baek": dict(hip_s=1.08, waist_c=0.92),
    "yoon": dict(hip_s=1.05, waist_c=0.96),
    "han":  dict(hip_s=1.07, waist_c=0.91),
    "ryu":  dict(hip_s=1.08, waist_c=0.90),
    "kang": dict(hip_s=1.07, waist_c=0.92),
    "shin": dict(hip_s=1.10, waist_c=0.89),
    "seo":  dict(hip_s=1.08, waist_c=0.88),
    "song": dict(hip_s=1.06, waist_c=0.89),
    "kwon": dict(hip_s=1.07, waist_c=0.88),
    "lim":  dict(hip_s=1.09, waist_c=0.89),
    "jo":   dict(hip_s=1.06, waist_c=0.87),
    "moon": dict(hip_s=1.07, waist_c=0.90),
    "jang": dict(hip_s=1.09, waist_c=0.86),
    "yoo":  dict(hip_s=1.06, waist_c=0.89),
    "heo":  dict(hip_s=1.08, waist_c=0.87),
    "cha":  dict(hip_s=1.09, waist_c=0.85),
    "oh":   dict(hip_s=1.05, waist_c=0.90),
}


def _profile(style: str):
    c = _STYLE[style]
    hs, wc = c["hip_s"], c["waist_c"]
    rx = np.array([0.151 * hs, 0.162 * hs, 0.156 * hs, 0.129, 0.098 * wc, 0.113, 0.130, 0.140, 0.146, 0.150, 0.140, 0.054, 0.0325, 0.0315], np.float32)
    rzf = np.array([0.098 * hs, 0.105 * hs, 0.103 * hs, 0.090, 0.074 * wc, 0.082, 0.092, 0.100, 0.095, 0.083, 0.064, 0.040, 0.0330, 0.0320], np.float32)
    rzb = np.array([0.112 * hs, 0.130 * hs, 0.120 * hs, 0.096, 0.072 * wc, 0.080, 0.088, 0.094, 0.093, 0.086, 0.068, 0.042, 0.0338, 0.0330], np.float32)
    zc = np.array([-0.012, -0.014, -0.008, 0.004, 0.013, 0.009, 0.004, 0.002, 0.0, -0.003, -0.006, -0.009, -0.013, -0.018], np.float32)
    return rx, rzf, rzb, zc


def torso_radii(style: str, y):
    """(rx, rz_front, rz_back, z_center) of the body at height y (clamped to the pelvis ring below the torso)."""
    rx, rzf, rzb, zc = _profile(style)
    y = np.asarray(y, np.float32)
    return tuple(np.interp(y, _TORSO_Y, a).astype(np.float32) for a in (rx, rzf, rzb, zc))


def smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def skirt_bone_weights(skel, pos: np.ndarray, t: np.ndarray, dir_w: float = 0.54, leg_w: float = 0.26):
    """Pelvis + skirt_f/b + thigh blend (same rig contract as the legacy skirts, vectorised)."""
    n = len(pos)
    b_pel = skel.name_to_idx["pelvis"]
    b_sf, b_sb = skel.name_to_idx["skirt_f"], skel.name_to_idx["skirt_b"]
    b_thr, b_thl = skel.name_to_idx["thigh_r"], skel.name_to_idx["thigh_l"]
    bi = np.zeros((n, 4), np.int32)
    bw = np.zeros((n, 4), np.float32)
    w_leg = (t ** 1.35) * leg_w * np.minimum(1.0, np.abs(pos[:, 0]) / 0.08)
    w_dir = t * dir_w
    w_pel = np.maximum(0.05, 1.0 - w_leg - w_dir)
    tot = w_pel + w_dir + w_leg
    bi[:, 0], bw[:, 0] = b_pel, w_pel / tot
    bi[:, 1] = np.where(pos[:, 2] >= 0, b_sf, b_sb)
    bw[:, 1] = w_dir / tot
    bi[:, 2] = np.where(pos[:, 0] >= 0, b_thl, b_thr)
    bw[:, 2] = w_leg / tot
    return bi, bw


def _grid(vg: np.ndarray, ug: np.ndarray, flip: bool = False):
    n_r, n_c, _ = vg.shape
    ids = np.arange(n_r * n_c).reshape(n_r, n_c)
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    d, e = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    if flip:
        tris = np.concatenate([np.stack([a, d, e], 1), np.stack([a, e, b], 1)])
    else:
        tris = np.concatenate([np.stack([a, b, e], 1), np.stack([a, e, d], 1)])
    return vg.reshape(-1, 3).astype(np.float32), ug.reshape(-1, 2).astype(np.float32), tris.astype(np.int32)


def build_lined_skirt(
    skel,
    style: str,
    name: str,
    mat_name: str,
    *,
    y_top: float,
    hem_y: Callable[[np.ndarray], np.ndarray],             # th -> hem height
    flare: float,                                           # metres the hem stands out from the hip silhouette
    fold: Callable[[np.ndarray, np.ndarray], np.ndarray],   # (u, th) -> fold factor in [-1, 1]
    flare_pow: float = 0.9,
    margin: float = 0.005,                                  # gap between waist and cloth
    fold_amp: Tuple[float, float] = (0.002, 0.030),         # metres at waist / at hem
    thickness: float = 0.0065,
    n_rows: int = 22,
    n_cols: int = 120,
    contact_y: Optional[float] = None,                      # height of the garment above (blazer hem / belt)
    contact_span: float = 0.075,
    ao_valley: float = 0.30,
    amp_pow: float = 1.25,                                   # fold growth waist->hem (higher = calmer under the jacket)
) -> e3d.MeshPart:
    """Double-layer skirt (outer shell -> rolled hem -> inner lining) as ONE grid so the cloth solver keeps it welded."""
    R, C = n_rows, n_cols + 1
    t = np.linspace(0.0, 1.0, R, dtype=np.float32)[:, None] * np.ones((1, C), np.float32)
    u = np.ones((R, 1), np.float32) * np.linspace(0.0, 1.0, C, dtype=np.float32)[None, :]
    th = (u - 0.5) * 2.0 * math.pi
    st, ct = np.sin(th), np.cos(th)
    hy = hem_y(th)
    y = y_top * (1.0 - t) + hy * t
    rx_b, rzf_b, rzb_b, zc = torso_radii(style, y)
    rz_b = rzb_b + (rzf_b - rzb_b) * smooth01((ct + 0.35) / 0.7)
    k = fold(u, th)
    amp = fold_amp[0] + (fold_amp[1] - fold_amp[0]) * (t ** amp_pow)
    stand = margin + flare * (t ** flare_pow)
    rx = rx_b + stand + amp * k
    rz = rz_b + stand * 0.92 + amp * k
    # Rolled hem: the last few rows turn outward then curl under, so the skirt has a real
    # thickness silhouette in profile instead of a paper cut-out edge.
    hem_roll = np.clip((t - 0.90) / 0.10, 0.0, 1.0) ** 1.5
    y = y + 0.006 * hem_roll
    rx = rx + 0.0035 * hem_roll
    rz = rz + 0.0035 * hem_roll
    outer = np.stack([st * rx, y, zc * 0.6 - 0.006 + ct * rz], axis=-1)
    # The lining sits ABOVE the outer hem lip (never below it) so it can never poke out
    # as a dark fringe under the rolled hem.
    inner = np.stack([st * (rx - thickness), y + 0.0045 - 0.004 * t, zc * 0.6 - 0.006 + ct * (rz - thickness)], axis=-1)
    grid = np.concatenate([outer, inner[::-1]], axis=0)                      # (2R, C, 3)
    uv1 = np.stack([u, t], -1)
    uvg = np.concatenate([uv1, uv1[::-1]], axis=0)

    # per-vertex AO: pleat valleys + contact shadow under the garment above + lining shade
    valley = (1.0 - (k * 0.5 + 0.5)) * (0.35 + 0.65 * t)
    ao_o = 1.0 - ao_valley * valley
    if contact_y is not None:
        ct_t = smooth01((contact_y - y) / contact_span)                      # 0 at the contact line .. 1 far below
        ao_o = ao_o * (0.46 + 0.54 * ct_t)
    ao_i = ao_o * 0.74
    ao = np.concatenate([ao_o, ao_i[::-1]], axis=0).reshape(-1).astype(np.float32)

    verts, uvs, tris = _grid(grid, uvg)
    bi, bw = skirt_bone_weights(skel, verts, uvs[:, 1])
    return e3d.MeshPart(name, verts, uvs, tris, mat_name, bi, bw, ao=ao, sim_role="skirt", sim_grid_shape=(2 * R, C))


def build_waist_belt(skel, style: str, name: str, mat_name: str, y0: float, y1: float, bone: str = "pelvis",
                     n_seg: int = 56, lift: float = 0.0085, roll: float = 0.006) -> e3d.MeshPart:
    """Beveled belt / waistband ring that hugs the real torso profile (hides every garment seam)."""
    rows = 7
    ys = np.linspace(y0, y1, rows)
    prof = np.sin(np.linspace(0.0, math.pi, rows)) ** 0.5               # rounded bevel
    th = np.linspace(0.0, 2.0 * math.pi, n_seg + 1, dtype=np.float32)
    g = np.zeros((rows, n_seg + 1, 3), np.float32)
    uvg = np.zeros((rows, n_seg + 1, 2), np.float32)
    for i, (y, p) in enumerate(zip(ys, prof)):
        rx, rzf, rzb, zc = torso_radii(style, np.float32(y))
        ct = np.cos(th)
        rz = rzb + (rzf - rzb) * smooth01((ct + 0.35) / 0.7)
        g[i, :, 0] = np.sin(th) * (rx + lift + roll * p)
        g[i, :, 1] = y
        g[i, :, 2] = zc * 0.6 - 0.006 + ct * (rz + lift + roll * p)
        uvg[i] = np.stack([th / (2 * math.pi), np.full_like(th, i / (rows - 1))], -1)
    v, uv, tr = _grid(g, uvg)
    bi = np.zeros((len(v), 4), np.int32)
    bw = np.zeros((len(v), 4), np.float32)
    bi[:, 0], bw[:, 0] = skel.name_to_idx[bone], 1.0
    return e3d.MeshPart(name, v, uv, tr, mat_name, bi, bw, ao=np.full((len(v),), 0.98, np.float32))


def build_shard_train(skel, style: str, name_prefix: str, mat_name: str, shards: List[dict],
                      y_top: float = 0.95, n_rows: int = 16, n_cols: int = 7) -> List[e3d.MeshPart]:
    """Tattered train as tapered shard panels (geometry-cut silhouette).
    Shard keys: ang (deg around the back, 0=char-left .. 180=char-right), w (half width deg), y_end, off (extra radius m),
    flare, curl, ripple, ragged, seed, sway(rad)."""
    parts = []
    b_pel = skel.name_to_idx["pelvis"]
    b_cl1, b_cl2 = skel.name_to_idx["cloth_l1"], skel.name_to_idx["cloth_l2"]
    for i, sh in enumerate(shards):
        t = np.linspace(0.0, 1.0, n_rows, dtype=np.float32)[:, None] * np.ones((1, n_cols), np.float32)
        s = np.ones((n_rows, 1), np.float32) * np.linspace(-1.0, 1.0, n_cols, dtype=np.float32)[None, :]
        y = y_top * (1.0 - t) + sh["y_end"] * t
        taper = 1.0 - 0.94 * (t ** (1.35 + 0.25 * (i % 3)))             # width shrinks to a spike
        ang = math.radians(sh["ang"]) + math.radians(sh["w"]) * s * taper + sh.get("sway", 0.0) * (t ** 1.6)
        rx_b, rzf_b, rzb_b, zc = torso_radii(style, y)
        base_x = rx_b + 0.010 + sh["off"]
        base_z = rzb_b + 0.010 + sh["off"]
        flare = sh.get("flare", 0.12) * (t ** 0.8)
        edge_wave = sh.get("ripple", 0.012) * np.sin(s * 3.1 + sh.get("seed", 0.0)) * (t ** 1.2)
        curl = sh.get("curl", 0.02) * (t ** 2.0) * (1.0 - 0.6 * np.abs(s))      # cupped panel, edges flick outward
        rr_x = base_x + flare + edge_wave + curl
        rr_z = base_z + flare * 0.9 + edge_wave + curl
        g = np.stack([np.cos(ang) * rr_x, y, zc * 0.6 - 0.006 - np.sin(ang) * rr_z], axis=-1)
        ragged = sh.get("ragged", 0.035) * np.abs(np.sin(s * 5.3 + sh.get("seed", 0.0) * 2.0)) * (t ** 3)
        g[..., 1] = g[..., 1] + ragged
        uvg = np.stack([(s * 0.5 + 0.5) * 0.45 + 0.5 * ((i * 0.37) % 1.0), t], -1)
        v, uv, tr = _grid(g, uvg)
        bi = np.zeros((len(v), 4), np.int32)
        bw = np.zeros((len(v), 4), np.float32)
        yy = v[:, 1]
        w2 = smooth01((0.62 - yy) / 0.30)
        w1 = np.clip(1.0 - np.abs(yy - 0.66) / 0.30, 0.0, 1.0)
        w0 = smooth01((yy - 0.66) / 0.26)
        tot = w0 + w1 + w2 + 1e-6
        bi[:, 0], bw[:, 0] = b_pel, w0 / tot
        bi[:, 1], bw[:, 1] = b_cl1, w1 / tot
        bi[:, 2], bw[:, 2] = b_cl2, w2 / tot
        ao = ((0.64 + 0.36 * (1.0 - t) ** 0.6) * (1.0 - 0.12 * (i % 2))).reshape(-1)
        parts.append(e3d.MeshPart(f"{name_prefix}_{i}", v, uv, tr, mat_name, bi, bw, ao=ao.astype(np.float32),
                                  sim_role="cloth_tail", sim_grid_shape=(n_rows, n_cols)))
    return parts


def build_pencil_skirt(
    skel,
    style: str,
    name: str,
    mat_name: str,
    y_top: float = 1.032,
    y_hem: float = 0.652,
    margin: float = 0.0085,
    hem_taper: float = -0.008,
    thickness: float = 0.011,
    n_rows: int = 26,
    n_cols: int = 112,
) -> e3d.MeshPart:
    """Tailored body-hugging double-layer high-waisted pencil mini-skirt (Han Chae-ryeon, 3.png)."""
    R, C = n_rows, n_cols + 1
    t = np.linspace(0.0, 1.0, R, dtype=np.float32)[:, None] * np.ones((1, C), np.float32)
    u = np.ones((R, 1), np.float32) * np.linspace(0.0, 1.0, C, dtype=np.float32)[None, :]
    th = (u - 0.5) * 2.0 * math.pi
    st, ct = np.sin(th), np.cos(th)
    y = y_top * (1.0 - t) + y_hem * t
    rx_b, rzf_b, rzb_b, zc = torso_radii(style, np.maximum(y, 0.838))
    # Below pelvis (y < 0.838), smoothly follow sculpted outer thighs with subtle pencil taper!
    below = np.clip((0.838 - y) / 0.22, 0.0, 1.0)
    rx_b = rx_b * (1.0 - 0.075 * below)
    rzf_b = rzf_b * (1.0 - 0.05 * below)
    rzb_b = rzb_b * (1.0 - 0.06 * below)
    rz_b = rzb_b + (rzf_b - rzb_b) * smooth01((ct + 0.35) / 0.7)
    stand = margin + hem_taper * (t ** 1.8)
    # Subtle realistic tension fold near lower hip/hem
    fold = 0.0032 * np.sin(th * 6.0 + 0.4) * (t ** 1.5) * (1.0 - 0.65 * np.clip((t - 0.86) / 0.14, 0.0, 1.0))
    rx = rx_b + stand + fold
    rz = rz_b + stand * 0.94 + fold
    # Rolled hem: the last few rows turn outward then curl under, so the skirt has a real
    # thickness silhouette in profile instead of a paper cut-out edge.
    hem_roll = np.clip((t - 0.90) / 0.10, 0.0, 1.0) ** 1.5
    y = y + 0.006 * hem_roll
    rx = rx + 0.0035 * hem_roll
    rz = rz + 0.0035 * hem_roll
    outer = np.stack([st * rx, y, zc * 0.6 - 0.006 + ct * rz], axis=-1)
    # The lining sits ABOVE the outer hem lip (never below it) so it can never poke out
    # as a dark fringe under the rolled hem.
    inner = np.stack([st * (rx - thickness), y + 0.0045 - 0.004 * t, zc * 0.6 - 0.006 + ct * (rz - thickness)], axis=-1)
    grid = np.concatenate([outer, inner[::-1]], axis=0)
    uv1 = np.stack([u, t], -1)
    uvg = np.concatenate([uv1, uv1[::-1]], axis=0)
    ao_o = 0.86 + 0.14 * (1.0 - 0.5 * t)
    ao_i = ao_o * 0.68
    ao = np.concatenate([ao_o, ao_i[::-1]], axis=0).reshape(-1).astype(np.float32)
    verts, uvs, tris = _grid(grid, uvg)
    bi, bw = skirt_bone_weights(skel, verts, uvs[:, 1], dir_w=0.40, leg_w=0.30)
    return e3d.MeshPart(name, verts, uvs, tris, mat_name, bi, bw, ao=ao, sim_role="skirt", sim_grid_shape=(2 * R, C))


def build_ruffled_skirt_tier(
    skel,
    style: str,
    name: str,
    mat_name: str,
    *,
    y_top: float,
    hem_front: float,
    hem_back: float,
    flare_front: float,
    flare_back: float,
    ruffles: int = 18,
    ruffle_amp: float = 0.032,
    scallop_amp: float = 0.016,
    margin: float = 0.010,
    thickness: float = 0.0055,
    n_rows: int = 22,
    n_cols: int = 144,
    contact_y: Optional[float] = None,
    sim_role: str = "skirt",
) -> e3d.MeshPart:
    """Double-layer scalloped Victorian Gothic ruffled skirt tier / high-low cathedral train (Ryu Seol-ah, 4.jpg)."""
    R, C = n_rows, n_cols + 1
    t = np.linspace(0.0, 1.0, R, dtype=np.float32)[:, None] * np.ones((1, C), np.float32)
    u = np.ones((R, 1), np.float32) * np.linspace(0.0, 1.0, C, dtype=np.float32)[None, :]
    th = (u - 0.5) * 2.0 * math.pi
    st, ct = np.sin(th), np.cos(th)
    back_w = smooth01((-ct + 0.35) / 1.35)  # 0 in front (+Z), 1 at back (-Z)
    scallop = scallop_amp * np.abs(np.sin(th * (ruffles * 0.5)))
    hy = hem_front * (1.0 - back_w) + hem_back * back_w - scallop
    y = y_top * (1.0 - t) + hy * t
    rx_b, rzf_b, rzb_b, zc = torso_radii(style, np.maximum(y, 0.838))
    rz_b = rzb_b + (rzf_b - rzb_b) * smooth01((ct + 0.35) / 0.7)
    flare = flare_front * (1.0 - back_w) + flare_back * back_w
    k = np.sin(th * ruffles) * 0.72 + np.sin(th * (ruffles * 2.0) + 0.7) * 0.28
    amp = 0.002 + ruffle_amp * (t ** 1.35)
    stand = margin + flare * (t ** 0.88)
    rx = rx_b + stand + amp * k
    rz = rz_b + stand * 0.96 + amp * k
    outer = np.stack([st * rx, y, zc * 0.6 - 0.006 + ct * rz], axis=-1)
    inner = np.stack([st * (rx - thickness), y + 0.002, zc * 0.6 - 0.006 + ct * (rz - thickness)], axis=-1)
    grid = np.concatenate([outer, inner[::-1]], axis=0)
    uv1 = np.stack([u, t], -1)
    uvg = np.concatenate([uv1, uv1[::-1]], axis=0)
    valley = (1.0 - (k * 0.5 + 0.5)) * (0.30 + 0.70 * t)
    ao_o = 1.0 - 0.26 * valley
    if contact_y is not None:
        ct_t = smooth01((contact_y - y) / 0.08)
        ao_o = ao_o * (0.58 + 0.42 * ct_t)
    ao_i = ao_o * 0.76
    ao = np.concatenate([ao_o, ao_i[::-1]], axis=0).reshape(-1).astype(np.float32)
    verts, uvs, tris = _grid(grid, uvg)
    bi, bw = skirt_bone_weights(skel, verts, uvs[:, 1], dir_w=0.58, leg_w=0.22)
    return e3d.MeshPart(name, verts, uvs, tris, mat_name, bi, bw, ao=ao, sim_role=sim_role, sim_grid_shape=(2 * R, C))


def build_kimono_sleeve(
    skel,
    side: float,
    name: str,
    mat_outer: str,
    mat_lining: str,
    drop_len: float = 0.54,
    n_u: int = 20,
    n_v: int = 28,
) -> List[e3d.MeshPart]:
    """Furisode sleeve v8 (Kang Ye-seul, 6.jpg).

    Authored as a plain flared tube whose rings are PERPENDICULAR to the arm axis (v7 built the rings in the YZ plane, so the sleeve
    was a flat fin). The pouch / hanging cuff is NOT baked here: `sim_role="sleeve"` makes the solver sag the lower side of every
    ring along WORLD down (see engine3d._solve_sleeve), so the sleeve drapes correctly in every pose.
    UVs: x = around the sleeve (x1.5 repeat), y = along the arm -> the brocade's gold trim lands on the cuff hem.
    """
    sname = "r" if side < 0 else "l"
    b_sh = skel.name_to_idx[f"shoulder_{sname}"]
    b_ua = skel.name_to_idx[f"upper_arm_{sname}"]
    b_fa = skel.name_to_idx[f"forearm_{sname}"]
    p_sh = np.array(skel.bones[b_ua].head, np.float32)
    p_el = np.array(skel.bones[b_fa].head, np.float32)
    p_wr = np.array(skel.bones[skel.name_to_idx[f"hand_{sname}"]].head, np.float32)

    u_arr = np.linspace(0.0, 1.0, n_u, dtype=np.float32)
    v_arr = np.linspace(0.0, 1.0, n_v, dtype=np.float32)
    parts = []
    for layer_idx, (mat_n, rad_off, ao_mul) in enumerate([(mat_outer, 0.004, 0.96), (mat_lining, -0.004, 0.74)]):
        g = np.zeros((n_u, n_v, 3), np.float32)
        uvg = np.zeros((n_u, n_v, 2), np.float32)
        bi = np.zeros((n_u * n_v, 4), np.int32)
        bw = np.zeros((n_u * n_v, 4), np.float32)
        ao = np.zeros((n_u * n_v,), np.float32)
        aux = np.zeros((n_u * n_v, 4), np.float32)
        aux[:, 2] = side
        for iu, uu in enumerate(u_arr):
            if uu < 0.55:
                f = uu / 0.55
                c = p_sh * (1.0 - f) + p_el * f
                ax = p_el - p_sh
            else:
                f = (uu - 0.55) / 0.45
                c = p_el * (1.0 - f) + p_wr * f
                ax = p_wr - p_el
            ax = ax / max(float(np.linalg.norm(ax)), 1e-6)
            e1 = np.cross(ax, np.array([0.0, 0.0, 1.0], np.float32)); e1 /= max(float(np.linalg.norm(e1)), 1e-6)
            e2 = np.cross(ax, e1)
            # snug at the shoulder, bell-flared toward the cuff (silhouette of a hanging furisode sleeve)
            rad = 0.047 + 0.050 * (uu ** 1.6) + rad_off
            pouch = drop_len * (uu ** 1.5)
            cuff = 0.10 * max(0.0, (uu - 0.62) / 0.38) ** 1.4
            for iv, vv in enumerate(v_arr):
                ang = vv * 2.0 * math.pi
                ripple = 1.0 + 0.10 * uu * math.sin(ang * 5.0 + uu * 3.0)       # soft vertical fold ribs
                g[iu, iv] = c + (e1 * math.cos(ang) * 1.06 + e2 * math.sin(ang) * 0.94) * (rad * ripple)
                uvg[iu, iv] = [vv * 1.5, uu]
                idx = iu * n_v + iv
                w_fa = float(np.clip((uu - 0.30) / 0.55, 0.0, 1.0))
                w_sh = float(np.clip((0.18 - uu) / 0.18, 0.0, 1.0)) * 0.35
                w_ua = max(0.0, 1.0 - w_fa - w_sh)
                tot = w_ua + w_fa + w_sh + 1e-6
                bi[idx, 0], bw[idx, 0] = b_ua, w_ua / tot
                bi[idx, 1], bw[idx, 1] = b_fa, w_fa / tot
                bi[idx, 2], bw[idx, 2] = b_sh, w_sh / tot
                aux[idx, 0], aux[idx, 1] = pouch, cuff
                ao[idx] = ao_mul * (0.80 + 0.20 * (0.5 + 0.5 * math.sin(ang * 5.0 + uu * 3.0))) * (1.0 - 0.14 * (1.0 - uu))
        verts, uvs, tris = _grid(g, uvg, flip=(layer_idx == 1) ^ (side < 0))
        parts.append(e3d.MeshPart(f"{name}_{layer_idx}", verts, uvs, tris, mat_n, bi, bw, ao=ao,
                                  sim_role="sleeve", sim_grid_shape=(n_u, n_v), sim_aux=aux))
    return parts
