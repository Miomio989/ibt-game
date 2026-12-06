"""
Immortal Blades Tournament — Stage 1: Sanctum of the Crimson Lotus Rose (v3)
True AAA 3-Step Environment Pipeline matching concept/stages.zip -> sheet-01.jpg:
  Step 1 (3D Raw Base): Procedural 3D architectural & sculptural meshes (vaulted Gothic cathedral
          nave, cusped central pointed portal, twin 3-tiered curved-eave golden-tiled Oriental
          pagoda towers, deeply recessed side arcades, sculpted 3D armored stone Guardian Warriors,
          sculpted 3D carved Haetae/Foo-Lions on stepped pedestals, bronze tripod braziers, and
          perspective beveled flagstone floor) exported as OBJ/GLB and rendered per parallax depth
          through our C++ OpenMP 3D engine (shaderType=9 chiaroscuro lighting + normal maps + AO).
  Step 2 (Vector Fine Details): High-precision mathematical 16-petal Gothic-Lotus stained-glass
          rose window (saved to rose_window_vector.svg and rasterized at 2x supersampling) plus
          crisp gilded Gothic-Oriental cusp filigree & cornice moldings.
  Step 3 (Digital Brush Painting & Post-Production): Directional Wacom oil/gouache brushwork
          simulation, misty Oriental ink-wash mountain valley vista, volumetric amber-crimson
          god-rays, flickering brazier firelight bounce, wet-stone central aisle reflection,
          animated flame & god-ray frame sheets, and cinematic Heretic/Dark Souls chiaroscuro grading.
"""
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageChops
import trimesh

sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "assets", "stages", "lotus_rose_sanctum")
DEV_DIR = os.path.join(ROOT, "dev-resources", "stages", "lotus_rose_sanctum")
PREVIEW_DIR = os.path.join(ROOT, "visual-preview")

STAGE_W = 2300
SCREEN_W = 1366
SCREEN_H = 768
SCROLL_RNG = STAGE_W - SCREEN_W  # 934


def layer_width(parallax: float) -> int:
    return int(round(SCREEN_W + SCROLL_RNG * parallax)) + 2


# ============================================================================
# 1. PROCEDURAL ARCHITECTURAL & PAINTERLY TEXTURES (STONE, GOLD TILE, MARBLE)
# ============================================================================

def _fbm_noise(h: int, w: int, octaves: int = 5, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    for o in range(octaves):
        gh = max(2, h // (2 ** (octaves - o + 1)))
        gw = max(2, w // (2 ** (octaves - o + 1)))
        grid = rng.uniform(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        im = Image.fromarray((grid * 255).astype(np.uint8), "L").resize((w, h), Image.Resampling.BICUBIC)
        acc += (np.asarray(im, dtype=np.float32) / 255.0) * amp
        amp *= 0.52
    acc = (acc - acc.min()) / max(1e-5, acc.max() - acc.min())
    return acc


def make_gothic_stone_textures(w=512, h=512, seed=10) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Weathered dark basalt-slate cathedral ashlar stonework with painterly dry-brush grain."""
    n1 = _fbm_noise(h, w, 5, seed=seed)
    n2 = _fbm_noise(h, w, 4, seed=seed + 7)
    # Ashlar block mortar joints
    rows, cols = 12, 6
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ry = yy / (h / rows)
    row_i = np.floor(ry).astype(np.int32)
    rx = (xx + (row_i % 2) * (w / (cols * 2.0))) / (w / cols)
    fy = np.abs((ry - np.floor(ry)) - 0.5)
    fx = np.abs((rx - np.floor(rx)) - 0.5)
    # Subtle beveled block relief + dark weathered mortar seams
    mortar = np.maximum(np.clip((fy - 0.46) / 0.04, 0, 1), np.clip((fx - 0.47) / 0.03, 0, 1))
    # Per-block tonal variation (authentic hand-painted medieval stonework!)
    block_hash = np.sin(row_i * 17.3 + np.floor(rx) * 41.7) * 0.5 + 0.5
    hfield = np.clip(0.55 + 0.25 * n1 + 0.14 * block_hash - 0.48 * mortar, 0, 1)

    # Rich cool obsidian-charcoal with subtle warm moss/amber dust variation
    base_r = 26 + 24 * n1 + 12 * block_hash - 18 * mortar
    base_g = 27 + 22 * n1 + 10 * block_hash - 18 * mortar
    base_b = 36 + 28 * n2 + 14 * block_hash - 22 * mortar
    rgb = np.stack([base_r, base_g, base_b], axis=-1)
    albedo = Image.fromarray(np.clip(rgb, 8, 255).astype(np.uint8), "RGB")
    norm = e3d.height_to_normal_map(hfield, strength=4.2)
    spec = Image.fromarray(np.stack([
        np.clip((0.30 + 0.35 * n2 - 0.25 * mortar) * 255, 0, 255),
        np.clip((0.68 - 0.18 * n1) * 255, 0, 255),
        np.zeros((h, w)),
    ], axis=-1).astype(np.uint8), "RGB")
    return albedo, norm, spec


def make_carved_statue_stone(w=512, h=512, seed=21) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Warm weathered limestone/sandstone for carved guardian warriors & Haetae foo-lions."""
    n1 = _fbm_noise(h, w, 5, seed=seed)
    n2 = _fbm_noise(h, w, 4, seed=seed + 3)
    # Fine carved relief horizontal bands & weathering patina
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    fluting = 0.08 * np.sin(yy * 28 * np.pi)
    hfield = np.clip(0.5 + 0.35 * n1 + 0.12 * n2 + fluting, 0, 1)
    r = 66 + 36 * n1 + 14 * n2
    g = 62 + 34 * n1 + 12 * n2
    b = 64 + 32 * n1 + 16 * n2
    albedo = Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 16, 255).astype(np.uint8), "RGB")
    norm = e3d.height_to_normal_map(hfield, strength=3.4)
    spec = Image.fromarray(np.stack([
        np.full((h, w), 95), np.full((h, w), 175), np.zeros((h, w))
    ], axis=-1).astype(np.uint8), "RGB")
    return albedo, norm, spec


def make_gilded_roof_tile_textures(w=512, h=512) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Corrugated antique golden Oriental pagoda roof tiles (sheet-01.jpg signature gleam!)."""
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    n = _fbm_noise(h, w, 4, seed=33)
    # Corrugated cylindrical barrel tiles along U + overlapping horizontal tile courses along V
    rib = np.broadcast_to(0.5 + 0.5 * np.cos(u * 26.0 * 2.0 * np.pi), (h, w))
    course = (v * 14.0) % 1.0
    step = np.clip((course - 0.86) / 0.14, 0, 1)
    hfield = np.clip(0.35 + 0.48 * rib - 0.25 * step + 0.10 * n, 0, 1)

    r = 165 + 78 * rib - 48 * step + 20 * n
    g = 122 + 66 * rib - 40 * step + 16 * n
    b = 34 + 32 * rib - 18 * step + 10 * n
    albedo = Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 18, 255).astype(np.uint8), "RGB")
    norm = e3d.height_to_normal_map(hfield, strength=5.0)
    spec = Image.fromarray(np.stack([
        np.clip((0.55 + 0.42 * rib) * 255, 0, 255),
        np.clip((0.28 + 0.20 * (1 - rib)) * 255, 0, 255),
        np.zeros((h, w)),
    ], axis=-1).astype(np.uint8), "RGB")
    return albedo, norm, spec


def make_floor_flagstone_textures(w=512, h=512) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Polished weathered dark marble & basalt temple flagstones with subtle golden seam glints."""
    n1 = _fbm_noise(h, w, 5, seed=44)
    n2 = _fbm_noise(h, w, 4, seed=49)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rows, cols = 8, 8
    ry = yy / (h / rows)
    row_i = np.floor(ry).astype(np.int32)
    rx = (xx + (row_i % 2) * (w / (cols * 2.0))) / (w / cols)
    fy = np.abs((ry - np.floor(ry)) - 0.5)
    fx = np.abs((rx - np.floor(rx)) - 0.5)
    groove = np.maximum(np.clip((fy - 0.465) / 0.035, 0, 1), np.clip((fx - 0.465) / 0.035, 0, 1))
    bvar = np.sin(row_i * 23.1 + np.floor(rx) * 37.9) * 0.5 + 0.5
    vein = np.clip(np.sin((xx * 0.03 + yy * 0.02 + n1 * 7.5)) ** 10, 0, 1)

    hfield = np.clip(0.55 + 0.16 * n1 + 0.10 * bvar - 0.45 * groove, 0, 1)
    r = 34 + 24 * n1 + 14 * bvar + 22 * vein - 24 * groove
    g = 34 + 22 * n1 + 12 * bvar + 20 * vein - 24 * groove
    b = 44 + 26 * n2 + 14 * bvar + 20 * vein - 26 * groove
    albedo = Image.fromarray(np.clip(np.stack([r, g, b], axis=-1), 10, 255).astype(np.uint8), "RGB")
    norm = e3d.height_to_normal_map(hfield, strength=3.6)
    spec = Image.fromarray(np.stack([
        np.clip((0.55 + 0.35 * n2 - 0.45 * groove) * 255, 0, 255),
        np.clip((0.32 + 0.25 * n1) * 255, 0, 255),
        np.zeros((h, w)),
    ], axis=-1).astype(np.uint8), "RGB")
    return albedo, norm, spec


def build_stage_materials() -> Dict[str, e3d.MaterialSpec]:
    st_alb, st_n, st_sp = make_gothic_stone_textures(seed=10)
    stat_alb, stat_n, stat_sp = make_carved_statue_stone(seed=21)
    roof_alb, roof_n, roof_sp = make_gilded_roof_tile_textures()
    fl_alb, fl_n, fl_sp = make_floor_flagstone_textures()

    return {
        "dark_stone": e3d.MaterialSpec(
            name="dark_stone", shader_type=9, albedo_img=st_alb, normal_img=st_n, spec_img=st_sp,
            base_color=(0.95, 0.94, 1.0, 1.0), shadow_tint=(0.30, 0.26, 0.42),
            spec_color=(1.0, 0.78, 0.54), rim_color=(1.0, 0.58, 0.30),
            roughness=0.68, metallic=0.05, rim_strength=0.44, normal_strength=0.65,
            outline_weight=0.0,
        ),
        "deep_stone": e3d.MaterialSpec(
            name="deep_stone", shader_type=9, albedo_img=st_alb, normal_img=st_n, spec_img=st_sp,
            base_color=(0.68, 0.66, 0.76, 1.0), shadow_tint=(0.24, 0.20, 0.35),
            spec_color=(1.0, 0.72, 0.46), rim_color=(1.0, 0.54, 0.26),
            roughness=0.72, metallic=0.05, rim_strength=0.52, normal_strength=0.60,
            outline_weight=0.0,
        ),
        "gilded_gold": e3d.MaterialSpec(
            name="gilded_gold", shader_type=9, albedo_img=roof_alb, normal_img=roof_n, spec_img=roof_sp,
            base_color=(1.08, 0.96, 0.72, 1.0), shadow_tint=(0.40, 0.24, 0.16),
            spec_color=(1.0, 0.92, 0.68), rim_color=(1.0, 0.78, 0.38),
            roughness=0.26, metallic=0.85, rim_strength=0.65, normal_strength=0.70,
            outline_weight=0.0,
        ),
        "gold_trim": e3d.MaterialSpec(
            name="gold_trim", shader_type=9,
            base_color=(0.68, 0.48, 0.18, 1.0), shadow_tint=(0.42, 0.24, 0.16),
            spec_color=(1.0, 0.94, 0.72), rim_color=(1.0, 0.80, 0.42),
            roughness=0.22, metallic=0.90, rim_strength=0.62, normal_strength=0.0,
            outline_weight=0.0,
        ),
        "statue_stone": e3d.MaterialSpec(
            name="statue_stone", shader_type=9, albedo_img=stat_alb, normal_img=stat_n, spec_img=stat_sp,
            base_color=(1.02, 0.98, 0.94, 1.0), shadow_tint=(0.34, 0.28, 0.42),
            spec_color=(1.0, 0.80, 0.54), rim_color=(1.0, 0.62, 0.32),
            roughness=0.62, metallic=0.08, rim_strength=0.58, normal_strength=0.55,
            outline_weight=0.0,
        ),
        "bronze_brazier": e3d.MaterialSpec(
            name="bronze_brazier", shader_type=9,
            base_color=(0.46, 0.34, 0.22, 1.0), shadow_tint=(0.24, 0.16, 0.18),
            spec_color=(1.0, 0.78, 0.44), rim_color=(1.0, 0.64, 0.24),
            roughness=0.30, metallic=0.80, rim_strength=0.72, normal_strength=0.0,
            outline_weight=0.0,
        ),
        "warm_window": e3d.MaterialSpec(
            name="warm_window", shader_type=6,
            base_color=(0.82, 0.44, 0.14, 1.0), outline_weight=0.0,
        ),
        "crimson_lacquer": e3d.MaterialSpec(
            name="crimson_lacquer", shader_type=9,
            base_color=(0.56, 0.10, 0.14, 1.0), shadow_tint=(0.28, 0.10, 0.18),
            spec_color=(1.0, 0.74, 0.56), rim_color=(1.0, 0.54, 0.32),
            roughness=0.38, metallic=0.15, rim_strength=0.45, normal_strength=0.0,
            outline_weight=0.0,
        ),
        "floor_marble": e3d.MaterialSpec(
            name="floor_marble", shader_type=9, albedo_img=fl_alb, normal_img=fl_n, spec_img=fl_sp,
            base_color=(1.02, 0.98, 1.02, 1.0), shadow_tint=(0.34, 0.28, 0.44),
            spec_color=(1.0, 0.80, 0.54), rim_color=(1.0, 0.68, 0.42),
            roughness=0.34, metallic=0.18, rim_strength=0.36, normal_strength=0.60,
            outline_weight=0.0,
        ),
    }


# ============================================================================
# 2. STEP 1: TRUE 3D ARCHITECTURAL & SCULPTURAL MESH BUILDERS
# ============================================================================

def _box_mesh(cx, cy, cz, sx, sy, sz, uv_scale=0.35, ao_bot=0.65, ao_top=1.0):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    # 6 faces with proper outward normals & clean tiling UVs
    faces = [
        # front (+Z)
        ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (sx, sy)),
        # back (-Z)
        ([(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)], (sx, sy)),
        # left (-X)
        ([(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)], (sz, sy)),
        # right (+X)
        ([(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)], (sz, sy)),
        # top (+Y)
        ([(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)], (sx, sz)),
        # bottom (-Y)
        ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (sx, sz)),
    ]
    verts, uvs, tris, aos = [], [], [], []
    vi = 0
    for pts, (us, vs) in faces:
        for pi, (dx, dy, dz) in enumerate(pts):
            verts.append([cx + dx, cy + dy, cz + dz])
            u = (0.0 if pi in (0, 3) else us) * uv_scale
            v = (0.0 if pi in (0, 1) else vs) * uv_scale
            uvs.append([u, v])
            t_y = (dy + hy) / max(1e-5, sy)
            aos.append(ao_bot + (ao_top - ao_bot) * t_y)
        tris.append([vi, vi + 1, vi + 2])
        tris.append([vi, vi + 2, vi + 3])
        vi += 4
    return (
        np.array(verts, np.float32),
        np.array(uvs, np.float32),
        np.array(tris, np.int32),
        np.array(aos, np.float32),
    )


def _cyl_mesh(cx, y0, y1, cz, r0, r1, n_seg=20, fluted=False, uv_scale=0.5, ao_bot=0.65, ao_top=1.0):
    rings = []
    n_r = 6
    for i in range(n_r):
        t = i / float(n_r - 1)
        y = y0 * (1 - t) + y1 * t
        r = r0 * (1 - t) + r1 * t
        rings.append((np.array([cx, y, cz], np.float32), r, r, t * (y1 - y0) * uv_scale, 0.0))
    prof = (lambda th, ri, nr: (1.0 + 0.06 * math.cos(th * 12.0), 1.0 + 0.06 * math.cos(th * 12.0))) if fluted else None
    v, u, tr = e3d.build_lofted_tube(rings, n_seg=n_seg, profile_fn=prof)
    ao = ao_bot + (ao_top - ao_bot) * np.clip((v[:, 1] - y0) / max(1e-5, y1 - y0), 0, 1)
    return v, u, tr, ao.astype(np.float32)


def _arch_extrude(cx, y_base, z_front, z_back, half_w, spring_h, peak_h, thickness, n_arc=18, uv_scale=0.35):
    """Build a genuine 3D Gothic pointed arch voussoir ring (inner curve to outer curve, extruded in Z)."""
    # Inner pointed Gothic arch curve (two circular/ogive arcs meeting at apex!)
    ts = np.linspace(0.0, 1.0, n_arc)
    inner_pts = []
    outer_pts = []
    # Right side bottom -> apex -> left side bottom
    for s in (1.0, -1.0):
        t_seq = ts if s > 0 else ts[::-1]
        for t in t_seq:
            # Pointed Gothic ogive curve from (s*half_w, spring_h) -> (0, peak_h)
            x_in = s * half_w * ((1.0 - t) ** 1.15)
            y_in = y_base + spring_h + (peak_h - spring_h) * math.sin(t * math.pi * 0.5)
            # Outward normal for outer archivolt molding
            nx = s * (0.45 + 0.55 * (1.0 - t))
            ny = 0.25 + 0.85 * t
            nl = math.hypot(nx, ny) + 1e-6
            x_out = x_in + (nx / nl) * thickness
            y_out = y_in + (ny / nl) * thickness
            inner_pts.append((cx + x_in, y_in))
            outer_pts.append((cx + x_out, y_out))

    n_p = len(inner_pts)
    verts, uvs, tris, aos = [], [], [], []
    # Front face, back face, inner intrados soffit, outer extrados
    for i in range(n_p - 1):
        ix0, iy0 = inner_pts[i]
        ix1, iy1 = inner_pts[i + 1]
        ox0, oy0 = outer_pts[i]
        ox1, oy1 = outer_pts[i + 1]
        u0, u1 = i * 0.25, (i + 1) * 0.25
        quads = [
            # Front face
            ([(ix0, iy0, z_front), (ox0, oy0, z_front), (ox1, oy1, z_front), (ix1, iy1, z_front)], 0.95),
            # Inner soffit (shaded darker for Gothic depth!)
            ([(ix0, iy0, z_back), (ix0, iy0, z_front), (ix1, iy1, z_front), (ix1, iy1, z_back)], 0.52),
            # Outer rim
            ([(ox0, oy0, z_front), (ox0, oy0, z_back), (ox1, oy1, z_back), (ox1, oy1, z_front)], 0.88),
        ]
        for q, aov in quads:
            vi = len(verts)
            for pi, p in enumerate(q):
                verts.append(list(p))
                uvs.append([(u0 if pi in (0, 1) else u1) * uv_scale, (0.0 if pi in (0, 3) else 1.0) * uv_scale])
                aos.append(aov)
            tris.append([vi, vi + 1, vi + 2])
            tris.append([vi, vi + 2, vi + 3])

    return np.array(verts, np.float32), np.array(uvs, np.float32), np.array(tris, np.int32), np.array(aos, np.float32)


def build_curved_pagoda_roof(cx, y_base, cz, half_w, half_d, height, eave_lift=0.65, n_s=14) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build an authentic sweeping curved-eave Oriental pagoda roof (concave Korean/Tang choma curve!)
    with upturned pointed corners and dramatic roof overhang matching sheet-01.jpg!
    """
    # 4 sides of a square/rectangular pagoda roof with concave downward slope & upturned corners
    verts, uvs, tris, aos = [], [], [], []
    n_u = n_s
    n_v = 10
    for side in range(4):
        ang0 = side * math.pi * 0.5 - math.pi * 0.25
        ang1 = ang0 + math.pi * 0.5
        gp = np.zeros((n_v, n_u, 3), dtype=np.float32)
        guv = np.zeros((n_v, n_u, 2), dtype=np.float32)
        for iv in range(n_v):
            tv = iv / float(n_v - 1)  # 0=ridge top, 1=sweeping eave edge
            # Concave Oriental roof sag + dramatic upturned corner lift at outer edge!
            sag = 1.0 - (tv ** 0.72)
            r_scale = 0.22 + 0.78 * (tv ** 1.08)
            for iu in range(n_u):
                tu = iu / float(n_u - 1)  # 0=left corner, 0.5=mid side, 1=right corner
                corner_f = abs(tu * 2.0 - 1.0) ** 2.2  # 0 at middle, 1 at corners!
                # Interpolate along edge between corner 0 and corner 1
                c0 = np.array([math.cos(ang0) * half_w * 1.414, math.sin(ang0) * half_d * 1.414])
                c1 = np.array([math.cos(ang1) * half_w * 1.414, math.sin(ang1) * half_d * 1.414])
                edge_xz = c0 * (1.0 - tu) + c1 * tu
                # Corner flares outward dramatically as tv -> 1!
                flare = 1.0 + 0.26 * corner_f * (tv ** 1.8)
                x = cx + edge_xz[0] * r_scale * flare
                z = cz + edge_xz[1] * r_scale * flare
                y = y_base + height * sag + eave_lift * corner_f * (tv ** 2.0)
                gp[iv, iu] = [x, y, z]
                guv[iv, iu] = [tu * 2.0, tv * 1.6]
        vi = len(verts)
        for iv in range(n_v):
            for iu in range(n_u):
                verts.append(gp[iv, iu].tolist())
                uvs.append(guv[iv, iu].tolist())
                aos.append(0.75 + 0.25 * (1.0 - iv / float(n_v - 1)))
        for iv in range(n_v - 1):
            for iu in range(n_u - 1):
                a = vi + iv * n_u + iu
                b = a + 1
                c = a + n_u
                d = c + 1
                tris.append([a, c, b])
                tris.append([b, c, d])
    return np.array(verts, np.float32), np.array(uvs, np.float32), np.array(tris, np.int32), np.array(aos, np.float32)


def add_pagoda_tower_3d(meshes: list, cx: float, y_floor: float, cz: float, scale: float = 1.0):
    """Build a complete 3-tiered Oriental-Gothic golden-roofed pagoda tower (matching sheet-01.jpg!)."""
    s = scale
    # Supporting carved stone Gothic gallery base & corner piers
    v, u, t, a = _box_mesh(cx, y_floor + 1.8 * s, cz, 3.8 * s, 3.6 * s, 3.2 * s)
    meshes.append((v, u, t, "dark_stone", None, a))
    # Carved stone balustrade railing along gallery top
    v, u, t, a = _box_mesh(cx, y_floor + 3.8 * s, cz + 1.45 * s, 4.1 * s, 0.55 * s, 0.28 * s)
    meshes.append((v, u, t, "dark_stone", None, a))
    v, u, t, a = _box_mesh(cx, y_floor + 4.12 * s, cz + 1.45 * s, 4.25 * s, 0.14 * s, 0.36 * s)
    meshes.append((v, u, t, "gold_trim", None, a))

    # 3 ascending pagoda tiers with curved golden roofs, dark timber cores, and warm glowing lattice windows!
    tiers = [
        (3.6, 2.8, 2.3, 1.5, 1.35, 0.55),
        (6.4, 2.2, 1.9, 1.3, 1.15, 0.50),
        (8.7, 1.7, 1.5, 1.1, 1.10, 0.45),
    ]
    for y_off, rw, rd, wall_h, roof_h, lift in tiers:
        ty = y_floor + y_off * s
        # Dark lacquered pavilion core
        v, u, t, a = _box_mesh(cx, ty + wall_h * 0.5 * s, cz, rw * 1.15 * s, wall_h * s, rd * 1.15 * s)
        meshes.append((v, u, t, "deep_stone", None, a))
        # Warm glowing temple windows on front facade
        for wx in (-0.34, 0.0, 0.34):
            v, u, t, a = _box_mesh(cx + wx * rw * s, ty + wall_h * 0.48 * s, cz + rd * 0.59 * s,
                                   0.20 * rw * s, 0.58 * wall_h * s, 0.08 * s)
            meshes.append((v, u, t, "warm_window", None, a))
        # Corner crimson/gold lacquered columns
        for sx_ in (-1, 1):
            v, u, t, a = _cyl_mesh(cx + sx_ * rw * 0.58 * s, ty, ty + wall_h * s, cz + rd * 0.56 * s,
                                   0.11 * s, 0.10 * s, n_seg=10)
            meshes.append((v, u, t, "gold_trim", None, a))
        # Dramatic sweeping curved golden-tiled Oriental pagoda roof!
        v, u, t, a = build_curved_pagoda_roof(cx, ty + wall_h * 0.90 * s, cz, rw * 1.12 * s, rd * 1.05 * s,
                                              roof_h * s, eave_lift=lift * s)
        meshes.append((v, u, t, "gilded_gold", None, a))

    # Gilded spire finial (Sangryun) crowning the pagoda apex!
    top_y = y_floor + 10.9 * s
    v, u, t, a = _cyl_mesh(cx, top_y, top_y + 1.65 * s, cz, 0.22 * s, 0.02 * s, n_seg=12)
    meshes.append((v, u, t, "gold_trim", None, a))
    for r_y, r_rad in [(0.3, 0.28), (0.65, 0.22), (1.0, 0.16)]:
        sv, su, st = e3d.build_uv_sphere((cx, top_y + r_y * s, cz), r_rad * s, 0.10 * s, r_rad * s, 12, 8)
        meshes.append((sv, su, st, "gold_trim", None, np.full((len(sv),), 0.95, np.float32)))


def add_sculpted_foo_lion_3d(meshes: list, cx: float, y_base: float, cz: float, facing_sign: float, scale: float = 1.0):
    """
    Sculpt a genuine 3D weathered stone Guardian Foo-Lion (Haetae / Shishi) on a stepped carved
    pedestal — muscular seated body, broad chest, sculpted roaring lion head, layered spiral mane
    curls, forelegs & paws, curling flame-tail (replacing the old 2D MS-Paint circle lions!).
    facing_sign: +1 looks toward +X (center from left), -1 looks toward -X (center from right).
    """
    s = scale
    fs = facing_sign
    # 1. Stepped carved stone pedestal with antique gold inset band
    v, u, t, a = _box_mesh(cx, y_base + 0.24 * s, cz, 1.55 * s, 0.48 * s, 1.35 * s, ao_bot=0.55)
    meshes.append((v, u, t, "dark_stone", None, a))
    v, u, t, a = _box_mesh(cx, y_base + 0.56 * s, cz, 1.32 * s, 0.18 * s, 1.15 * s)
    meshes.append((v, u, t, "statue_stone", None, a))
    v, u, t, a = _box_mesh(cx, y_base + 0.47 * s, cz, 1.40 * s, 0.06 * s, 1.22 * s)
    meshes.append((v, u, t, "gold_trim", None, a))

    py = y_base + 0.65 * s

    def _add_sph(dx, dy, dz, rx, ry, rz, mat="statue_stone", ao_v=0.92):
        sv, su, st = e3d.build_uv_sphere((cx + dx * fs * s, py + dy * s, cz + dz * s), rx * s, ry * s, rz * s, 14, 10)
        meshes.append((sv, su, st, mat, None, np.full((len(sv),), ao_v, np.float32)))

    # 2. Seated muscular lion haunches & broad barrel chest
    _add_sph(-0.22, 0.34, -0.02, 0.34, 0.34, 0.32, ao_v=0.80)  # hind haunches
    _add_sph(0.06, 0.62, 0.04, 0.32, 0.38, 0.30, ao_v=0.94)    # proud chest
    _add_sph(0.16, 0.44, 0.14, 0.18, 0.22, 0.18, ao_v=0.90)    # muscular shoulder

    # 3. Carved Forelegs & Paws planted firmly on plinth
    for lz in (-0.18, 0.18):
        v, u, t, a = _cyl_mesh(cx + 0.22 * fs * s, py + 0.05 * s, py + 0.58 * s, cz + lz * s, 0.11 * s, 0.13 * s, 10)
        meshes.append((v, u, t, "statue_stone", None, a))
        _add_sph(0.28, 0.09, lz, 0.14, 0.09, 0.12, ao_v=0.82)  # carved lion paw!

    # 4. Sculpted Roaring Lion Head (turned heroically 3/4 toward center & viewer!)
    _add_sph(0.18, 1.04, 0.12, 0.26, 0.25, 0.24, ao_v=0.98)    # cranium
    _add_sph(0.32, 0.97, 0.24, 0.16, 0.13, 0.16, ao_v=0.96)    # broad snout/muzzle
    _add_sph(0.34, 0.87, 0.24, 0.12, 0.08, 0.13, ao_v=0.72)    # roaring lower jaw
    # Sculpted prominent brow ridges & cheeks
    for ez in (-0.09, 0.09):
        _add_sph(0.30, 1.11, 0.22 + ez * 0.8, 0.07, 0.05, 0.06, ao_v=1.0)
        _add_sph(0.06, 1.24, 0.08 + ez * 1.4, 0.06, 0.08, 0.06, ao_v=0.92)  # ears

    # 5. Iconic Layered Spiral-Curled Oriental Lion Mane Whorls (14 sculpted 3D stone curls!)
    for k in range(12):
        ang = (k / 12.0) * math.pi * 2.0
        mx = 0.06 + 0.10 * math.cos(ang)
        my = 1.00 + 0.30 * math.sin(ang)
        mz = 0.05 + 0.28 * math.cos(ang)
        _add_sph(mx, my, mz, 0.11, 0.10, 0.10, ao_v=0.86 + 0.10 * math.sin(ang))
    # Dorsal spine ridge curls
    for k in range(4):
        _add_sph(-0.08 - k * 0.10, 0.86 - k * 0.12, -0.10, 0.11, 0.10, 0.11, ao_v=0.84)
    # Curled flame-tail rising behind haunch
    _add_sph(-0.46, 0.54, -0.06, 0.14, 0.22, 0.13, ao_v=0.85)
    _add_sph(-0.50, 0.78, -0.04, 0.11, 0.14, 0.10, ao_v=0.92)


def add_sculpted_guardian_warrior_3d(meshes: list, cx: float, y_base: float, cz: float, facing_sign: float, scale: float = 1.0):
    """
    High-detail sculpted weathered stone Oriental Armored Temple Guardian Statue (sheet-01.jpg):
    stepped plinth, armored greaves, layered pleated lamellar war-tassets, carved dragon chest
    medallion, tiered shoulder pauldrons, arms clasping an upright ceremonial broadsword,
    sculpted stoic brow/nose/jaw face, and winged golden-crested Tang/Korean war helmet!
    """
    s = scale
    # Stepped carved stone pedestal with weathered bronze trim
    v, u, t, a = _box_mesh(cx, y_base + 0.34 * s, cz, 1.72 * s, 0.68 * s, 1.50 * s, ao_bot=0.48)
    meshes.append((v, u, t, "dark_stone", None, a))
    v, u, t, a = _box_mesh(cx, y_base + 0.72 * s, cz, 1.46 * s, 0.16 * s, 1.28 * s)
    meshes.append((v, u, t, "statue_stone", None, a))
    v, u, t, a = _box_mesh(cx, y_base + 0.63 * s, cz, 1.54 * s, 0.06 * s, 1.36 * s)
    meshes.append((v, u, t, "gold_trim", None, a))

    py = y_base + 0.80 * s
    # Armored greaves & planted stone boots
    for lx in (-0.22, 0.22):
        v, u, t, a = _cyl_mesh(cx + lx * s, py, py + 1.05 * s, cz, 0.18 * s, 0.21 * s, 12)
        meshes.append((v, u, t, "statue_stone", None, a))
        v, u, t, a = _box_mesh(cx + lx * s, py + 0.12 * s, cz + 0.14 * s, 0.26 * s, 0.24 * s, 0.42 * s)
        meshes.append((v, u, t, "dark_stone", None, a))

    # Tiered carved lamellar tasset skirt (3 overlapping sculpted armor tiers, fluted!)
    for ty, r0, r1 in [(0.72, 0.56, 0.49), (1.02, 0.51, 0.44), (1.28, 0.46, 0.40)]:
        v, u, t, a = _cyl_mesh(cx, py + ty * s, py + (ty + 0.34) * s, cz, r0 * s, r1 * s, 18, fluted=True)
        meshes.append((v, u, t, "statue_stone", None, a))
    # Heavy carved war belt & center clasp medallion
    v, u, t, a = _cyl_mesh(cx, py + 1.52 * s, py + 1.66 * s, cz, 0.44 * s, 0.44 * s, 18)
    meshes.append((v, u, t, "bronze_brazier", None, a))
    sv, su, st = e3d.build_uv_sphere((cx, py + 1.59 * s, cz + 0.44 * s), 0.14 * s, 0.12 * s, 0.08 * s, 12, 10)
    meshes.append((sv, su, st, "gold_trim", None, np.full((len(sv),), 0.95, np.float32)))

    # Sculpted armored cuirass torso + twin pectoral plates + chest mirror medallion
    v, u, t, a = _cyl_mesh(cx, py + 1.62 * s, py + 2.48 * s, cz, 0.41 * s, 0.52 * s, 18, fluted=True)
    meshes.append((v, u, t, "statue_stone", None, a))
    for px_ in (-0.18, 0.18):
        sv, su, st = e3d.build_uv_sphere((cx + px_ * s, py + 2.18 * s, cz + 0.36 * s), 0.19 * s, 0.22 * s, 0.14 * s, 12, 10)
        meshes.append((sv, su, st, "statue_stone", None, np.full((len(sv),), 0.94, np.float32)))
    sv, su, st = e3d.build_uv_sphere((cx, py + 2.08 * s, cz + 0.48 * s), 0.15 * s, 0.15 * s, 0.07 * s, 12, 10)
    meshes.append((sv, su, st, "gold_trim", None, np.full((len(sv),), 0.96, np.float32)))

    # Tiered layered dragon-scale shoulder pauldrons + draped forearms clasping upright ceremonial sword!
    for sx_ in (-1.0, 1.0):
        for pi, (dy, rx_) in enumerate([(2.40, 0.25), (2.22, 0.27), (2.06, 0.24)]):
            sv, su, st = e3d.build_uv_sphere((cx + sx_ * (0.50 + pi * 0.04) * s, py + dy * s, cz + 0.04 * s),
                                             rx_ * s, 0.13 * s, 0.26 * s, 12, 8)
            meshes.append((sv, su, st, "statue_stone", None, np.full((len(sv),), 0.92 - pi * 0.05, np.float32)))
        # Upper arm -> angled forearm clasping sword pommel in front of waist!
        v, u, t, a = _cyl_mesh(cx + sx_ * 0.54 * s, py + 1.62 * s, py + 2.15 * s, cz + 0.12 * s, 0.14 * s, 0.17 * s, 10)
        meshes.append((v, u, t, "statue_stone", None, a))
        sv, su, st = e3d.build_uv_sphere((cx + sx_ * 0.26 * s, py + 1.56 * s, cz + 0.46 * s), 0.24 * s, 0.12 * s, 0.15 * s, 10, 8)
        meshes.append((sv, su, st, "statue_stone", None, np.full((len(sv),), 0.92, np.float32)))

    # Upright Ceremonial Stone Temple Broadsword planted between boots!
    v, u, t, a = _box_mesh(cx, py + 0.85 * s, cz + 0.54 * s, 0.14 * s, 1.55 * s, 0.06 * s)
    meshes.append((v, u, t, "deep_stone", None, a))
    v, u, t, a = _box_mesh(cx, py + 1.48 * s, cz + 0.54 * s, 0.44 * s, 0.10 * s, 0.12 * s)
    meshes.append((v, u, t, "gold_trim", None, a))
    sv, su, st = e3d.build_uv_sphere((cx, py + 1.78 * s, cz + 0.54 * s), 0.09 * s, 0.09 * s, 0.09 * s, 10, 8)
    meshes.append((sv, su, st, "gold_trim", None, np.full((len(sv),), 0.96, np.float32)))

    # Sculpted stoic Guardian Head (brow ridge, nose, jawline) + Winged Tang/Korean Ceremonial War Helmet!
    v, u, t, a = _cyl_mesh(cx, py + 2.45 * s, py + 2.66 * s, cz, 0.19 * s, 0.17 * s, 12)
    meshes.append((v, u, t, "statue_stone", None, a))
    sv, su, st = e3d.build_uv_sphere((cx, py + 2.82 * s, cz + 0.04 * s), 0.21 * s, 0.26 * s, 0.23 * s, 14, 12)
    meshes.append((sv, su, st, "statue_stone", None, np.full((len(sv),), 0.95, np.float32)))
    # Helmet dome + gilded diadem brow band + sweeping side wing-plumes + golden flame crest!
    v, u, t, a = _cyl_mesh(cx, py + 2.90 * s, py + 3.22 * s, cz, 0.27 * s, 0.15 * s, 14)
    meshes.append((v, u, t, "deep_stone", None, a))
    v, u, t, a = _cyl_mesh(cx, py + 2.88 * s, py + 2.98 * s, cz + 0.02 * s, 0.26 * s, 0.26 * s, 14)
    meshes.append((v, u, t, "gold_trim", None, a))
    v, u, t, a = _cyl_mesh(cx, py + 3.16 * s, py + 3.72 * s, cz + 0.04 * s, 0.12 * s, 0.02 * s, 10)
    meshes.append((v, u, t, "gold_trim", None, a))
    for sx_ in (-1.0, 1.0):
        sv, su, st = e3d.build_uv_sphere((cx + sx_ * 0.28 * s, py + 3.22 * s, cz), 0.16 * s, 0.24 * s, 0.07 * s, 10, 8)
        meshes.append((sv, su, st, "gold_trim", None, np.full((len(sv),), 0.92, np.float32)))


def add_bronze_brazier_3d(meshes: list, cx: float, y_base: float, cz: float, scale: float = 1.0):
    """Sculpted Oriental bronze tripod incense/fire brazier."""
    s = scale
    # Stepped base & 3 legs
    v, u, t, a = _cyl_mesh(cx, y_base, y_base + 0.22 * s, cz, 0.48 * s, 0.38 * s, 14)
    meshes.append((v, u, t, "dark_stone", None, a))
    for k in range(3):
        ang = k * 2.0 * math.pi / 3.0
        v, u, t, a = _cyl_mesh(cx + math.cos(ang) * 0.24 * s, y_base + 0.20 * s, y_base + 0.95 * s,
                               cz + math.sin(ang) * 0.24 * s, 0.07 * s, 0.09 * s, 8)
        meshes.append((v, u, t, "bronze_brazier", None, a))
    # Broad ornate bronze fire bowl + gilded rim
    v, u, t, a = _cyl_mesh(cx, y_base + 0.85 * s, y_base + 1.32 * s, cz, 0.26 * s, 0.56 * s, 18)
    meshes.append((v, u, t, "bronze_brazier", None, a))
    v, u, t, a = _cyl_mesh(cx, y_base + 1.28 * s, y_base + 1.38 * s, cz, 0.58 * s, 0.62 * s, 18)
    meshes.append((v, u, t, "gold_trim", None, a))
    # Glowing ember bed inside bowl
    sv, su, st = e3d.build_uv_sphere((cx, y_base + 1.32 * s, cz), 0.44 * s, 0.12 * s, 0.44 * s, 12, 8)
    meshes.append((sv, su, st, "warm_window", None, np.full((len(sv),), 1.0, np.float32)))


# ============================================================================
# 3. STEP 2: HIGH-PRECISION VECTOR GOTHIC-LOTUS STAINED-GLASS ROSE WINDOW (SVG + 2X RASTER)
# ============================================================================

def build_vector_rose_window(diameter_px: int = 440, svg_out: Optional[str] = None) -> Image.Image:
    """
    Craft an ultra-intricate 16-petal Gothic-Lotus stained-glass rose window (exact centerpiece
    of concept/stages.zip -> sheet-01.jpg!) using pure mathematical Bezier/polar vector geometry.
    Writes vector SVG to dev-resources and renders at 2x supersampling with luminous stained-glass
    mottling, crisp leaded cames, gilded tracery ribs, and molten amber-crimson radiance!
    """
    SS = 2
    S = diameter_px * SS
    cx = cy = S * 0.5
    R = S * 0.47

    # 1. Generate luminous hammered stained-glass background disk (incandescent cream-gold -> molten amber -> fiery crimson!)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx = (xx - cx) / R
    dy = (yy - cy) / R
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    n_glass = _fbm_noise(S, S, 4, seed=77)

    # Lower-center sun burst bias (just like sheet-01.jpg where the sun blazes near lower center of the rose!)
    r_sun = np.sqrt((dx) ** 2 + (dy - 0.18) ** 2)
    glow = np.clip(1.0 - r_sun * 0.85, 0.0, 1.0)
    # Rich multi-stop stained-glass color ramp
    r_ch = 255 * np.clip(0.68 + 0.52 * glow + 0.12 * n_glass, 0, 1)
    g_ch = 255 * np.clip(0.18 + 0.74 * (glow ** 1.25) + 0.14 * n_glass * glow, 0, 1)
    b_ch = 255 * np.clip(0.06 + 0.56 * (glow ** 2.6) + 0.06 * n_glass, 0, 1)
    # Petal-cell jewel tint variation (alternating warm amber / fiery vermilion / molten gold glass panes!)
    sector = np.sin(ang * 16.0) * 0.5 + 0.5
    g_ch = np.clip(g_ch + (sector - 0.5) * 34.0 * (1.0 - rr * 0.4), 10, 255)
    alpha = np.clip((1.02 - rr) * 35.0, 0.0, 1.0) * 255.0
    glass = Image.fromarray(np.stack([r_ch, g_ch, b_ch, alpha], axis=-1).astype(np.uint8), "RGBA")

    # 2. Build vector tracery layer + SVG source simultaneously!
    tracery = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(tracery)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{diameter_px}" height="{diameter_px}">',
        '<defs><radialGradient id="sun" cx="50%" cy="58%" r="55%">',
        '<stop offset="0%" stop-color="#FFF5C8"/><stop offset="45%" stop-color="#FF9A2E"/>',
        '<stop offset="82%" stop-color="#C8341A"/><stop offset="100%" stop-color="#4A1214"/>',
        '</radialGradient></defs>',
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R:.1f}" fill="url(#sun)"/>',
    ]

    def draw_petal_loop(r0, r1, a_center, half_span, lw_stone, lw_gold=0):
        pts = []
        steps = 18
        # Pointed Gothic-Lotus ogive petal (wide belly -> graceful pointed tip!)
        for i in range(steps + 1):
            t = i / float(steps)
            rad = r0 + (r1 - r0) * t
            w = math.sin(t * math.pi) ** 0.72 * (1.0 - 0.25 * t)
            a = a_center + half_span * w
            pts.append((cx + math.cos(a) * rad, cy + math.sin(a) * rad))
        for i in range(steps, -1, -1):
            t = i / float(steps)
            rad = r0 + (r1 - r0) * t
            w = math.sin(t * math.pi) ** 0.72 * (1.0 - 0.25 * t)
            a = a_center - half_span * w
            pts.append((cx + math.cos(a) * rad, cy + math.sin(a) * rad))
        d.line(pts + [pts[0]], fill=(32, 18, 20, 255), width=lw_stone, joint="curve")
        if lw_gold > 0:
            d.line(pts + [pts[0]], fill=(142, 88, 36, 200), width=lw_gold, joint="curve")
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        svg.append(f'<polygon points="{pstr}" fill="none" stroke="#241214" stroke-width="{lw_stone}"/>')

    # Outer carved Gothic stone wheel rim & gilded bezel rings
    for rr_f, lw, col in [
        (1.00, int(R * 0.085), (28, 22, 30, 255)),
        (0.96, int(R * 0.025), (156, 108, 42, 240)),
        (0.91, int(R * 0.032), (34, 20, 22, 255)),
        (0.62, int(R * 0.020), (36, 20, 22, 255)),
        (0.32, int(R * 0.020), (36, 20, 22, 255)),
        (0.14, int(R * 0.024), (36, 18, 20, 255)),
    ]:
        rr_p = R * rr_f
        d.ellipse([cx - rr_p, cy - rr_p, cx + rr_p, cy + rr_p], outline=col, width=max(2, lw))
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rr_p:.1f}" fill="none" stroke="#261416" stroke-width="{lw}"/>')

    # Tier 1 (Outer): 16 Grand Pointed Lotus Petals + inner leaded vein ribs
    for k in range(16):
        a = k * (2.0 * math.pi / 16.0)
        draw_petal_loop(R * 0.56, R * 0.93, a, math.pi / 16.0 * 1.08, max(5, int(R * 0.024)), max(2, int(R * 0.007)))
        # Delicate Gothic trefoil cusp arch inside each outer petal
        draw_petal_loop(R * 0.64, R * 0.87, a, math.pi / 16.0 * 0.54, max(3, int(R * 0.012)))
        # Inter-petal trefoil medallion
        a_mid = a + math.pi / 16.0
        mx, my = cx + math.cos(a_mid) * R * 0.84, cy + math.sin(a_mid) * R * 0.84
        mr = R * 0.042
        d.ellipse([mx - mr, my - mr, mx + mr, my + mr], outline=(32, 18, 20, 255), width=max(3, int(R * 0.015)))

    # Tier 2 (Middle): 16 Staggered Overlapping Lotus Petals (classic Buddhist-Gothic mandala!)
    for k in range(16):
        a = (k + 0.5) * (2.0 * math.pi / 16.0)
        draw_petal_loop(R * 0.28, R * 0.68, a, math.pi / 16.0 * 1.02, max(4, int(R * 0.020)), max(2, int(R * 0.006)))
        # Fine leaded radial spoke
        p0 = (cx + math.cos(a) * R * 0.14, cy + math.sin(a) * R * 0.14)
        p1 = (cx + math.cos(a) * R * 0.66, cy + math.sin(a) * R * 0.66)
        d.line([p0, p1], fill=(38, 20, 22, 235), width=max(2, int(R * 0.009)))

    # Tier 3 (Inner): 16 Delicate Sun-Lotus Petals radiating from central medallion
    for k in range(16):
        a = k * (2.0 * math.pi / 16.0)
        draw_petal_loop(R * 0.12, R * 0.34, a, math.pi / 16.0 * 0.96, max(3, int(R * 0.015)))

    # Central sacred lotus seed-pod rosette
    for k in range(8):
        a = k * math.pi / 4.0
        sx_, sy_ = cx + math.cos(a) * R * 0.065, cy + math.sin(a) * R * 0.065
        sr = R * 0.022
        d.ellipse([sx_ - sr, sy_ - sr, sx_ + sr, sy_ + sr], fill=(255, 236, 178, 255), outline=(42, 20, 20, 255), width=2)

    svg.append("</svg>")
    if svg_out:
        os.makedirs(os.path.dirname(svg_out), exist_ok=True)
        with open(svg_out, "w", encoding="utf-8") as f:
            f.write("\n".join(svg))

    comp = Image.alpha_composite(glass, tracery)
    return comp.resize((diameter_px, diameter_px), Image.Resampling.LANCZOS)


# ============================================================================
# 4. STEP 3: DIGITAL BRUSHWORK POST-PRODUCTION & LAYER BUILDERS
# ============================================================================

def apply_digital_brushwork(im: Image.Image, strength: float = 0.16, seed: int = 101) -> Image.Image:
    """
    Simulate Wacom tablet digital oil/gouache brushwork & painterly grit across rendered 3D layers:
    directional soft paint grain, warm/cool atmospheric color harmony, crisp detail preservation.
    """
    has_a = im.mode == "RGBA"
    a = im.split()[3] if has_a else None
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = rgb.shape

    # Directional painterly brush texture (anisotropic horizontal/diagonal oil stroke noise)
    rng = np.random.default_rng(seed)
    brush_raw = rng.normal(0.0, 1.0, size=(h // 3, w // 3)).astype(np.float32)
    b_im = Image.fromarray(np.clip((brush_raw * 0.25 + 0.5) * 255, 0, 255).astype(np.uint8), "L")
    b_im = b_im.resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.BoxBlur(1.5))
    grain = (np.asarray(b_im, dtype=np.float32) / 255.0 - 0.5) * 2.0

    # Painterly gentle unsharp edge accent + oil texture modulation
    soft = np.asarray(im.convert("RGB").filter(ImageFilter.GaussianBlur(1.4)), dtype=np.float32) / 255.0
    detail = rgb - soft
    out = rgb + detail * 0.45 + grain[..., None] * (strength * 0.14)
    # Chromatic Gothic-Oriental color polish: cool rich shadows, luminous golden highlights
    lum = out @ np.array([0.299, 0.587, 0.114], np.float32)
    warm_hi = np.clip((lum - 0.45) * 1.4, 0, 1)[..., None] * np.array([0.045, 0.015, -0.025], np.float32)
    cool_sh = np.clip((0.35 - lum) * 1.6, 0, 1)[..., None] * np.array([-0.015, -0.010, 0.032], np.float32)
    out = np.clip(out + warm_hi + cool_sh, 0.0, 1.0)

    res = Image.fromarray((out * 255).astype(np.uint8), "RGB")
    if has_a:
        res = res.convert("RGBA")
        res.putalpha(a)
    return res


def build_sky_mountain_vista(w: int, h: int) -> Image.Image:
    """
    Paint the ethereal Oriental ink-wash misty mountain valley seen through the central Gothic
    archway (concept/stages.zip -> sheet-01.jpg): warm sunlit mist, layered jagged karst peaks,
    drifting gilded dusk clouds, atmospheric perspective!
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = yy / float(h)
    nx = (xx - w * 0.5) / float(w)
    clouds = _fbm_noise(h, w, 5, seed=88)

    # Luminous warm dusk sky behind central arch (pale amber-cream horizon -> warm peach -> smoky indigo zenith)
    sky_r = np.interp(ny, [0.0, 0.35, 0.62, 0.85, 1.0], [32, 86, 212, 246, 232])
    sky_g = np.interp(ny, [0.0, 0.35, 0.62, 0.85, 1.0], [28, 66, 168, 216, 198])
    sky_b = np.interp(ny, [0.0, 0.35, 0.62, 0.85, 1.0], [54, 88, 162, 206, 188])
    # Sunlit center bloom behind portal
    sun = np.exp(-((nx * 3.8) ** 2 + ((ny - 0.62) * 3.2) ** 2))
    sky_r = np.clip(sky_r + 54 * sun + 24 * (clouds - 0.5), 0, 255)
    sky_g = np.clip(sky_g + 42 * sun + 18 * (clouds - 0.5), 0, 255)
    sky_b = np.clip(sky_b + 26 * sun + 14 * (clouds - 0.5), 0, 255)
    canvas = np.stack([sky_r, sky_g, sky_b], axis=-1)

    # 5 receding layers of painted Oriental karst mountain ridges with valley mist between them!
    xs = np.linspace(0, 1, w, dtype=np.float32)
    ridges = [
        (0.58, 0.085, (158, 146, 158), 11, 0.72),
        (0.62, 0.072, (124, 114, 134), 23, 0.82),
        (0.66, 0.064, (92, 86, 108),   37, 0.90),
        (0.70, 0.050, (66, 62, 82),    53, 0.95),
        (0.74, 0.036, (48, 44, 60),    71, 0.98),
    ]
    for base_y, amp, col, sd, alpha_m in ridges:
        rng = np.random.default_rng(sd)
        # Sharp craggy Chinese/Korean shanshui ink-wash peak silhouette
        prof = np.zeros(w, dtype=np.float32)
        for freq, a in [(3.5, 0.45), (7.5, 0.30), (15.0, 0.16), (31.0, 0.09)]:
            ph = rng.uniform(0, 2 * math.pi)
            prof += a * np.abs(np.sin(xs * freq * math.pi + ph))
        # Dip valley slightly in dead center so distant horizon vista opens dramatically!
        valley = 1.0 - 0.38 * np.exp(-(((xs - 0.5) / 0.10) ** 2))
        y_line = (base_y - amp * prof * valley) * h
        mask = np.clip((yy - y_line[None, :]) / 3.0, 0.0, 1.0)
        # Misty fading at mountain base!
        mist = np.clip((yy - (y_line[None, :] + 14)) / 95.0, 0.0, 1.0)
        m_col = np.array(col, dtype=np.float32)[None, None, :]
        mist_col = np.array([224, 198, 184], dtype=np.float32)[None, None, :]
        ridge_rgb = m_col * (1.0 - mist[..., None] * 0.55) + mist_col * (mist[..., None] * 0.55)
        canvas = canvas * (1.0 - mask[..., None] * alpha_m) + ridge_rgb * (mask[..., None] * alpha_m)

    im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), "RGB")
    return apply_digital_brushwork(im, strength=0.22, seed=89)


def build_animated_godrays(w_frame=683, h_frame=384) -> Image.Image:
    """8-frame seamless shimmering volumetric amber-crimson cathedral god-rays streaming from rose window."""
    sheet = Image.new("RGBA", (w_frame * 4, h_frame * 2), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:h_frame, 0:w_frame].astype(np.float32)
    cx, cy = w_frame * 0.5, h_frame * 0.20
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy) + 1e-4
    ang = np.arctan2(dy, dx)

    # Rays shine predominantly downward/outward in a broad cathedral cone (ang in [0.18..2.96])
    cone = np.clip(np.sin(np.clip(ang, 0.0, math.pi)), 0.0, 1.0) ** 0.75
    radial_falloff = np.exp(-((dist / (h_frame * 0.88)) ** 1.6)) * np.clip((dist - 12.0) / 38.0, 0.0, 1.0)
    haze_noise = _fbm_noise(h_frame, w_frame, 4, seed=131)

    for fi in range(8):
        ph = (fi / 8.0) * 2.0 * math.pi
        # 7 distinct dramatic god-ray shafts shimmering softly with drifting temple incense
        shafts = (
            0.34 * (np.sin(ang * 9.0 + 0.35 * math.sin(ph)) * 0.5 + 0.5) ** 3.2
            + 0.30 * (np.sin(ang * 15.0 - 0.5 + 0.25 * math.cos(ph)) * 0.5 + 0.5) ** 4.0
            + 0.22 * (np.sin(ang * 5.0 + 1.1) * 0.5 + 0.5) ** 2.2
            + 0.14
        )
        shimmer = 0.86 + 0.14 * np.sin(ph + haze_noise * 6.283)
        inten = np.clip(shafts * cone * radial_falloff * shimmer * 1.18, 0.0, 1.0)
        # Warm blazing gold core transitioning to crimson-amber edges (exact sheet-01.jpg rays!)
        r = np.clip(255 * (0.95 + 0.05 * inten), 0, 255)
        g = np.clip(255 * (0.42 + 0.44 * (inten ** 0.8)), 0, 255)
        b = np.clip(255 * (0.14 + 0.24 * (inten ** 1.5)), 0, 255)
        a = np.clip(inten * 215.0, 0, 255)
        fr = Image.fromarray(np.stack([r, g, b, a], axis=-1).astype(np.uint8), "RGBA")
        row, col = divmod(fi, 4)
        sheet.paste(fr, (col * w_frame, row * h_frame))
    return sheet


def build_animated_flames(fw=96, fh=170, frames=8) -> Image.Image:
    """8-frame painterly looping sacred brazier fire with golden core, orange tongues & rising embers."""
    sheet = Image.new("RGBA", (fw * frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    nx = (xx - fw * 0.5) / (fw * 0.32)
    ny = (fh - 1 - yy) / float(fh)  # 0 at base, 1 at top
    n_base = _fbm_noise(fh, fw, 4, seed=205)

    for fi in range(frames):
        ph = (fi / float(frames)) * 2.0 * math.pi
        # Seamless scrolling turbulence upward
        shift = int((fi / float(frames)) * fh)
        turb = np.roll(n_base, -shift, axis=0)
        sway = 0.24 * (ny ** 1.3) * np.sin(ny * 7.5 - ph) + 0.16 * (turb - 0.5) * (0.4 + ny)
        width_env = np.clip((1.0 - ny * 0.92) ** 0.72, 0.08, 1.0)
        dist = np.abs(nx - sway) / width_env
        core = np.clip(1.0 - dist * 1.12, 0.0, 1.0) * np.clip(ny * 7.5, 0, 1) * np.clip((1.0 - ny) * 2.8, 0, 1)
        flame = np.clip((core ** 0.85) * (0.78 + 0.42 * turb), 0.0, 1.0)

        r = np.clip(255 * np.clip(flame * 2.4, 0, 1), 0, 255)
        g = np.clip(255 * np.clip((flame - 0.16) * 1.75, 0, 1), 0, 255)
        b = np.clip(255 * np.clip((flame - 0.58) * 2.2, 0, 1), 0, 255)
        a = np.clip(flame * 255 * 1.25, 0, 255)
        fr = Image.fromarray(np.stack([r, g, b, a], axis=-1).astype(np.uint8), "RGBA")
        # Add 3 tiny rising glowing sparks per frame
        d = ImageDraw.Draw(fr)
        for sp in range(4):
            t_sp = ((fi / float(frames)) + sp * 0.27) % 1.0
            sx = int(fw * 0.5 + math.sin(t_sp * 6.28 + sp * 2.1) * fw * 0.22)
            sy = int(fh * (0.82 - t_sp * 0.72))
            sa = int(255 * (1.0 - t_sp))
            d.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=(255, 224, 128, sa))
        sheet.paste(fr, (fi * fw, 0))
    return sheet


# ============================================================================
# 5. BUILD ALL 3D ARCHITECTURAL LAYERS + EXPORT UNIFIED 3D BASE OBJ/GLB
# ============================================================================

def build_all():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(DEV_DIR, exist_ok=True)
    os.makedirs(os.path.join(DEV_DIR, "textures"), exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    mats = build_stage_materials()
    # Save dev textures
    for mn, m in mats.items():
        if m.albedo_img is not None:
            m.albedo_img.save(os.path.join(DEV_DIR, "textures", f"{mn}_albedo.png"))
        if m.normal_img is not None:
            m.normal_img.save(os.path.join(DEV_DIR, "textures", f"{mn}_normal.png"))

    # Common perspective camera framing for the grand cathedral nave (looking down -Z toward the portal & rose window!)
    # Camera at (0, 3.6, 17.5) looking at (0, 4.4, -18.0), FOV=44° -> horizon sits cleanly at y≈548px (71% down)!
    CAM_POS = (0.0, 3.3, 18.0)
    CAM_TGT = (0.0, 4.9, -18.0)
    FOV = 43.0
    KEY_DIR = (0.0, 0.58, 0.81)     # Warm molten rose-window & skylight shining forward into the nave!
    KEY_COL = (1.02, 0.72, 0.46)    # Blazing golden-amber Gothic sanctum key light!
    RIM_DIR = (0.0, 0.45, -0.88)    # Back-glow from central rose window & portal catching silhouettes!
    RIM_COL = (1.15, 0.62, 0.28)
    SKY_FILL = (0.14, 0.14, 0.26)   # Deep nocturnal indigo cathedral vault shadows!
    GND_FILL = (0.38, 0.19, 0.10)   # Warm brazier & reflected floor amber bounce!

    all_dev_meshes = []  # Collect complete 3D architectural scene for OBJ/GLB export!

    # ------------------------------------------------------------------
    # LAYER 1: SKY + ORIENTAL INK-WASH MOUNTAIN VALLEY (parallax 0.04)
    # ------------------------------------------------------------------
    w_sky = layer_width(0.04)
    sky_im = build_sky_mountain_vista(w_sky, SCREEN_H)
    sky_im.save(os.path.join(OUT_DIR, "layer_sky.png"), optimize=True)
    print(f"[Stage v3] layer_sky.png {sky_im.size}", flush=True)

    # ------------------------------------------------------------------
    # LAYER 2: 3D GRAND CATHEDRAL BACK WALL + POINTED PORTAL + VECTOR ROSE WINDOW (parallax 0.12)
    # ------------------------------------------------------------------
    w_wall = layer_width(0.12)
    wall_meshes = []
    zw = -20.0
    # Soaring full-height dark obsidian Gothic cathedral nave wall reaching all the way past top of screen!
    for s in (-1.0, 1.0):
        wall_meshes.append((*_box_mesh(s * 15.5, 13.5, zw - 0.8, 25.0, 29.0, 1.8), "dark_stone", None))
        # Clustered Gothic soaring cathedral piers & carved golden capitals
        for px in (3.4, 6.8, 10.6, 14.8, 19.2):
            wall_meshes.append((*_cyl_mesh(s * px, 0.0, 26.0, zw + 0.25, 0.62, 0.56, 16, fluted=True), "deep_stone", None))
            wall_meshes.append((*_cyl_mesh(s * (px - 0.36), 0.0, 24.0, zw + 0.52, 0.24, 0.22, 10), "dark_stone", None))
            wall_meshes.append((*_cyl_mesh(s * (px + 0.36), 0.0, 24.0, zw + 0.52, 0.24, 0.22, 10), "dark_stone", None))
            wall_meshes.append((*_box_mesh(s * px, 8.6, zw + 0.35, 1.48, 0.52, 1.25), "gold_trim", None))
            wall_meshes.append((*_box_mesh(s * px, 15.8, zw + 0.35, 1.52, 0.58, 1.25), "gold_trim", None))
            wall_meshes.append((*_box_mesh(s * px, 0.45, zw + 0.35, 1.55, 0.90, 1.45), "dark_stone", None))
        # High vaulted stone stringcourses & deep cathedral nave ribs arching overhead
        wall_meshes.append((*_box_mesh(s * 15.5, 8.85, zw + 0.15, 25.0, 0.52, 0.85), "deep_stone", None))
        wall_meshes.append((*_box_mesh(s * 15.5, 9.18, zw + 0.28, 25.0, 0.14, 0.92), "gold_trim", None))
        # Blind Gothic lancet arches carved into upper cathedral clerestory wall
        wall_meshes.append((*_arch_extrude(s * 8.7, 9.2, zw + 0.65, zw - 0.5, 1.85, 6.2, 10.5, 0.48, n_arc=14), "deep_stone", None))
        wall_meshes.append((*_arch_extrude(s * 12.7, 9.2, zw + 0.65, zw - 0.5, 1.85, 6.2, 10.5, 0.48, n_arc=14), "deep_stone", None))
    # Continuous solid spandrel & upper nave masonry sealing EVERYTHING above the pointed central portal (y > 7.8)!
    wall_meshes.append((*_box_mesh(0.0, 18.0, zw - 0.8, 10.0, 20.6, 1.8), "dark_stone", None))
    # Spandrel side-triangles cleanly closing the arch shoulders between y=5.0..7.8
    for s in (-1.0, 1.0):
        wall_meshes.append((*_box_mesh(s * 2.55, 7.6, zw - 0.6, 2.2, 2.6, 1.4), "dark_stone", None))
    # Multi-order stepped 3D Gothic Pointed Central Portal Arch (clean pointed peak at y=8.1, cleanly BELOW rose window!)
    wall_meshes.append((*_arch_extrude(0.0, 0.0, zw + 0.72, zw - 1.5, 2.95, 4.6, 7.85, 0.58, n_arc=22), "dark_stone", None))
    wall_meshes.append((*_arch_extrude(0.0, 0.0, zw + 1.02, zw - 0.9, 3.48, 4.6, 8.42, 0.44, n_arc=22), "deep_stone", None))
    wall_meshes.append((*_arch_extrude(0.0, 0.0, zw + 1.12, zw + 0.45, 3.40, 4.6, 8.34, 0.14, n_arc=22), "gold_trim", None))
    # Delicate Gothic arch cusp spikes hanging inside central portal apex (matches sheet-01.jpg!)
    for s in (-1.0, 1.0):
        for cx_, cy_ in [(s * 1.45, 6.45), (s * 2.25, 5.45)]:
            wall_meshes.append((*_cyl_mesh(cx_, cy_ - 0.35, cy_ + 0.15, zw + 0.45, 0.03, 0.16, 8), "deep_stone", None))
    # Ornate gilded Oriental-Gothic spire finial crowning the central portal apex!
    wall_meshes.append((*_cyl_mesh(0.0, 8.30, 9.25, zw + 0.95, 0.24, 0.03, 12), "gold_trim", None))
    # Soaring Grand Cathedral Vault Ribs framing the giant Rose Window oculus overhead!
    wall_meshes.append((*_arch_extrude(0.0, 7.5, zw + 0.95, zw - 0.5, 6.6, 8.8, 19.8, 0.85, n_arc=26), "deep_stone", None))
    wall_meshes.append((*_arch_extrude(0.0, 7.5, zw + 1.12, zw + 0.5, 6.50, 8.8, 19.65, 0.18, n_arc=26), "gold_trim", None))

    def _to_render(lst):
        out = []
        for item in lst:
            if isinstance(item[3], str):
                out.append(item)
            else:
                v, u, t, a, m, vc = item
                out.append((v, u, t, m, vc, a))
        return out

    def _to_dev(lst):
        return [(v, u, t, m) for (v, u, t, m, vc, a) in _to_render(lst)]

    # Render 3D wall layer
    # Map world -> image: use equivalent FOV for wider parallax canvas so central arch stays centered!
    wall_raw = e3d.render_static_meshes(
        _to_render(wall_meshes), mats,
        width=w_wall, height=SCREEN_H, ssaa=2,
        cam_pos=CAM_POS, cam_target=CAM_TGT, fov_deg=FOV,
        key_dir=KEY_DIR, key_color=KEY_COL, rim_dir=RIM_DIR, rim_color=RIM_COL,
        sky_fill=SKY_FILL, ground_fill=GND_FILL,
    )
    all_dev_meshes.extend(_to_dev(wall_meshes))

    # Composite Step 2 Vector Gothic-Lotus Rose Window cleanly into the upper cathedral oculus!
    rose_dia = 314
    rose_im = build_vector_rose_window(rose_dia, svg_out=os.path.join(DEV_DIR, "rose_window_vector.svg"))
    rcx = w_wall // 2
    rcy = 166  # sits majestically right above the Gothic pointed central arch!

    # Paint warm blazing stained-glass radiance onto the 3D stone vaults around the rose window!
    wall_comp = Image.new("RGBA", (w_wall, SCREEN_H), (0, 0, 0, 0))
    wall_comp.alpha_composite(wall_raw)
    # Warm stone light spill glow around rose window
    glow_rad = Image.new("RGBA", (w_wall, SCREEN_H), (0, 0, 0, 0))
    gy, gx = np.mgrid[0:SCREEN_H, 0:w_wall].astype(np.float32)
    dr = np.sqrt((gx - rcx) ** 2 + (gy - rcy) ** 2)
    spill = np.exp(-((dr / 285.0) ** 1.65))
    # Only spill light onto solid wall stone (preserve portal sky opening alpha!)
    wall_a = np.asarray(wall_comp.split()[3], dtype=np.float32) / 255.0
    w_arr = np.asarray(wall_comp, dtype=np.float32)
    w_arr[..., 0] = np.clip(w_arr[..., 0] + spill * 118.0 * wall_a, 0, 255)
    w_arr[..., 1] = np.clip(w_arr[..., 1] + spill * 54.0 * wall_a, 0, 255)
    w_arr[..., 2] = np.clip(w_arr[..., 2] + spill * 18.0 * wall_a, 0, 255)
    wall_comp = Image.fromarray(w_arr.astype(np.uint8), "RGBA")

    # Punch crisp dark stone bezel shadow and composite the glowing vector rose window!
    rose_pos = (rcx - rose_dia // 2, rcy - rose_dia // 2)
    wall_comp.alpha_composite(rose_im, rose_pos)
    # Soft bloom halo over stained glass
    bloom_r = rose_im.filter(ImageFilter.GaussianBlur(14.0))
    w_arr = np.asarray(wall_comp, dtype=np.float32)
    b_arr = np.asarray(bloom_r, dtype=np.float32)
    x0, y0 = rose_pos
    y1, x1 = min(SCREEN_H, y0 + rose_dia), min(w_wall, x0 + rose_dia)
    sy0, sx0 = max(0, -y0), max(0, -x0)
    dy0, dx0 = max(0, y0), max(0, x0)
    bh, bw = y1 - dy0, x1 - dx0
    if bh > 0 and bw > 0:
        w_arr[dy0:y1, dx0:x1, :3] = np.clip(
            w_arr[dy0:y1, dx0:x1, :3] + b_arr[sy0:sy0 + bh, sx0:sx0 + bw, :3] * (b_arr[sy0:sy0 + bh, sx0:sx0 + bw, 3:] / 255.0) * 0.36,
            0, 255,
        )
    wall_final = apply_digital_brushwork(Image.fromarray(w_arr.astype(np.uint8), "RGBA"), strength=0.16, seed=112)
    wall_final.save(os.path.join(OUT_DIR, "layer_wall.png"), optimize=True)
    print(f"[Stage v3] layer_wall.png {wall_final.size} (rose at {rcx},{rcy})", flush=True)

    # ------------------------------------------------------------------
    # LAYER 3: 3D ORIENTAL-GOTHIC PAGODA TOWERS & VAULTED ARCADE (parallax 0.34)
    # ------------------------------------------------------------------
    w_mid = layer_width(0.34)
    mid_meshes = []
    # Twin iconic 3-tiered curved golden-roof Oriental Pagoda Towers flanking the central rose window!
    for s in (-1.0, 1.0):
        # Main inner twin pagoda towers matching sheet-01.jpg composition!
        add_pagoda_tower_3d(mid_meshes, s * 8.4, 2.2, -10.5, scale=0.92)
        # Outer taller pagoda flank towers visible as camera pans left/right!
        add_pagoda_tower_3d(mid_meshes, s * 15.8, 1.8, -8.5, scale=1.02)

        # Deeply recessed Gothic side colonnade arches beneath the pagoda galleries
        for gx, gz in [(5.4, -12.5), (9.0, -9.2), (12.6, -6.5), (16.4, -4.5)]:
            # Heavy carved Gothic pier column + base + gilded capital
            mid_meshes.append((*_cyl_mesh(s * gx, 0.0, 6.2, gz, 0.56, 0.50, 16, fluted=True), "dark_stone", None))
            mid_meshes.append((*_box_mesh(s * gx, 0.45, gz, 1.45, 0.90, 1.45), "dark_stone", None))
            mid_meshes.append((*_box_mesh(s * gx, 6.15, gz, 1.42, 0.42, 1.42), "gold_trim", None))
            # Pointed Gothic arcade arch connecting piers!
            mid_meshes.append((*_arch_extrude(s * (gx + 1.85), 0.0, gz + 0.45, gz - 0.85, 1.65, 3.6, 5.7, 0.46, n_arc=14), "deep_stone", None))
            mid_meshes.append((*_arch_extrude(s * (gx + 1.85), 0.0, gz + 0.52, gz + 0.15, 1.58, 3.6, 5.62, 0.12, n_arc=14), "gold_trim", None))
            # Hanging crimson Oriental sanctuary lantern under arch
            mid_meshes.append((*_cyl_mesh(s * (gx + 1.85), 4.0, 4.9, gz + 0.1, 0.24, 0.24, 12), "crimson_lacquer", None))
            mid_meshes.append((*_cyl_mesh(s * (gx + 1.85), 4.88, 5.05, gz + 0.1, 0.26, 0.18, 12), "gold_trim", None))
            mid_meshes.append((*_cyl_mesh(s * (gx + 1.85), 3.85, 4.02, gz + 0.1, 0.18, 0.26, 12), "gold_trim", None))

        # Distant inner stone Foo-Lions receding toward the portal (sheet-01.jpg deep perspective colonnade!)
        add_sculpted_foo_lion_3d(mid_meshes, s * 4.4, 0.0, -14.2, facing_sign=-s, scale=0.72)
        add_sculpted_foo_lion_3d(mid_meshes, s * 5.6, 0.0, -10.4, facing_sign=-s, scale=0.84)
        # Mid-ground bronze fire brazier (aligned with stage.json braziers at parallax 0.34!)
        add_bronze_brazier_3d(mid_meshes, s * 6.8, 0.0, -8.5, scale=0.88)

    mid_raw = e3d.render_static_meshes(
        _to_render(mid_meshes), mats,
        width=w_mid, height=SCREEN_H, ssaa=2,
        cam_pos=CAM_POS, cam_target=CAM_TGT, fov_deg=FOV,
        key_dir=KEY_DIR, key_color=KEY_COL, rim_dir=RIM_DIR, rim_color=RIM_COL,
        sky_fill=SKY_FILL, ground_fill=GND_FILL,
    )
    all_dev_meshes.extend(_to_dev(mid_meshes))
    mid_final = apply_digital_brushwork(mid_raw, strength=0.18, seed=123)
    mid_final.save(os.path.join(OUT_DIR, "layer_mid.png"), optimize=True)
    print(f"[Stage v3] layer_mid.png {mid_final.size}", flush=True)

    # ------------------------------------------------------------------
    # LAYER 4: 3D PERSPECTIVE WET-REFLECTIVE FLAGSTONE FLOOR & DAIS STEPS (parallax 1.0)
    # ------------------------------------------------------------------
    w_fl = layer_width(1.0)  # 2300
    floor_meshes = []
    # Main grand flagstone nave floor receding smoothly from z=+16 to z=-22!
    n_fx, n_fz = 36, 36
    fgp = np.zeros((n_fz, n_fx, 3), dtype=np.float32)
    fgu = np.zeros((n_fz, n_fx, 2), dtype=np.float32)
    for iz in range(n_fz):
        tz = iz / float(n_fz - 1)
        z = 16.0 * (1 - tz) + (-22.0) * tz
        for ix in range(n_fx):
            tx = ix / float(n_fx - 1)
            x = -24.0 + 48.0 * tx
            fgp[iz, ix] = [x, 0.0, z]
            fgu[iz, ix] = [tx * 10.0, tz * 10.0]
    fv, fu, ftr = [], [], []
    fao = []
    for iz in range(n_fz):
        for ix in range(n_fx):
            fv.append(fgp[iz, ix].tolist())
            fu.append(fgu[iz, ix].tolist())
            # Subtle vignette darkening near edges, luminous down central aisle!
            x_v = fgp[iz, ix, 0]
            fao.append(float(np.clip(1.0 - (abs(x_v) / 26.0) * 0.45, 0.45, 1.0)))
    for iz in range(n_fz - 1):
        for ix in range(n_fx - 1):
            a = iz * n_fx + ix
            b = a + 1
            c = a + n_fx
            d = c + 1
            ftr.append([a, b, c])
            ftr.append([b, d, c])
    floor_meshes.append((np.array(fv, np.float32), np.array(fu, np.float32), np.array(ftr, np.int32), np.array(fao, np.float32), "floor_marble", None))

    # Gilded inlaid ceremonial aisle runners + flanking stone steps along sides!
    for s in (-1.0, 1.0):
        floor_meshes.append((*_box_mesh(s * 4.6, 0.025, -3.0, 0.34, 0.05, 34.0), "bronze_brazier", None))
        floor_meshes.append((*_box_mesh(s * 9.8, 0.14, -3.0, 6.2, 0.28, 34.0), "dark_stone", None))
        floor_meshes.append((*_box_mesh(s * 12.6, 0.34, -3.0, 5.4, 0.36, 34.0), "dark_stone", None))

    fl_raw = e3d.render_static_meshes(
        _to_render(floor_meshes), mats,
        width=w_fl, height=SCREEN_H, ssaa=2,
        cam_pos=CAM_POS, cam_target=CAM_TGT, fov_deg=FOV,
        key_dir=(0.0, 0.48, 0.88), key_color=(1.18, 0.86, 0.56),
        rim_dir=RIM_DIR, rim_color=RIM_COL, sky_fill=SKY_FILL, ground_fill=GND_FILL,
    )
    all_dev_meshes.extend(_to_dev(floor_meshes))

    # Paint lush wet-stone amber-gold reflection of the central portal & rose window down the aisle!
    fl_arr = np.asarray(fl_raw, dtype=np.float32)
    gy, gx = np.mgrid[0:SCREEN_H, 0:w_fl].astype(np.float32)
    fl_a = fl_arr[..., 3] / 255.0
    dx_c = (gx - w_fl * 0.5) / 290.0
    dy_h = np.clip((gy - 535.0) / 235.0, 0.0, 1.0)
    # Perspective trapezoid reflection expanding toward viewer!
    refl_w = 0.55 + dy_h * 1.45
    refl = np.exp(-((dx_c / refl_w) ** 2)) * np.exp(-((dy_h - 0.15) / 0.72) ** 2) * fl_a
    # Subtle stone tile ripple breakup in reflection
    ripple = 0.78 + 0.22 * np.sin(gy * 0.45 + gx * 0.06)
    fl_arr[..., 0] = np.clip(fl_arr[..., 0] + refl * ripple * 116.0, 0, 255)
    fl_arr[..., 1] = np.clip(fl_arr[..., 1] + refl * ripple * 68.0, 0, 255)
    fl_arr[..., 2] = np.clip(fl_arr[..., 2] + refl * ripple * 28.0, 0, 255)
    # Soft atmospheric horizon mist blending floor smoothly into distant portal
    hmist = np.exp(-(((gy - 548.0) / 36.0) ** 2)) * fl_a
    fl_arr[..., 0] = np.clip(fl_arr[..., 0] + hmist * 48.0, 0, 255)
    fl_arr[..., 1] = np.clip(fl_arr[..., 1] + hmist * 32.0, 0, 255)
    fl_arr[..., 2] = np.clip(fl_arr[..., 2] + hmist * 26.0, 0, 255)

    # Darken outer stage wings for dramatic Gothic cathedral chiaroscuro framing!
    vig_x = np.clip(1.0 - ((gx - w_fl * 0.5) / (w_fl * 0.52)) ** 2 * 0.42, 0.48, 1.0)
    fl_arr[..., :3] *= vig_x[..., None]
    fl_final = apply_digital_brushwork(Image.fromarray(fl_arr.astype(np.uint8), "RGBA"), strength=0.18, seed=145)
    fl_final.save(os.path.join(OUT_DIR, "layer_floor.png"), optimize=True)
    print(f"[Stage v3] layer_floor.png {fl_final.size}", flush=True)

    # ------------------------------------------------------------------
    # LAYER 5: 3D SCULPTED GUARDIAN WARRIORS, CARVED FOO-LIONS & BRAZIERS (parallax 0.68)
    # ------------------------------------------------------------------
    w_row = layer_width(0.68)
    row_meshes = []
    # Match sheet-01.jpg foreground-mid flanking statues: sculpted Foo-Lions + Armored Guardians + Bronze Braziers!
    for s in (-1.0, 1.0):
        # Prominent foreground-flank Foo-Lions guarding the battle lane!
        add_sculpted_foo_lion_3d(row_meshes, s * 6.8, 0.14, -4.6, facing_sign=-s, scale=1.08)
        # Towering Armored Stone Guardian Warriors flanking outside the lions (exact sheet-01.jpg composition!)
        add_sculpted_guardian_warrior_3d(row_meshes, s * 10.6, 0.24, -2.2, facing_sign=-s, scale=1.22)
        # Outer Foo-Lions visible during stage corner pressure!
        add_sculpted_foo_lion_3d(row_meshes, s * 13.6, 0.20, -2.0, facing_sign=-s, scale=1.15)
        # Flanking carved bronze tripod fire braziers aligned with animated flames!
        add_bronze_brazier_3d(row_meshes, s * 8.6, 0.14, -3.5, scale=1.02)

    row_raw = e3d.render_static_meshes(
        _to_render(row_meshes), mats,
        width=w_row, height=SCREEN_H, ssaa=2,
        cam_pos=CAM_POS, cam_target=CAM_TGT, fov_deg=FOV,
        key_dir=(0.0, 0.52, 0.85), key_color=(1.22, 0.86, 0.54),
        rim_dir=(0.0, 0.40, -0.92), rim_color=(1.20, 0.66, 0.30),
        sky_fill=SKY_FILL, ground_fill=(0.56, 0.30, 0.14),
    )
    all_dev_meshes.extend(_to_dev(row_meshes))
    row_final = apply_digital_brushwork(row_raw, strength=0.18, seed=156)
    row_final.save(os.path.join(OUT_DIR, "layer_row.png"), optimize=True)
    print(f"[Stage v3] layer_row.png {row_final.size}", flush=True)

    # ------------------------------------------------------------------
    # LAYER 6: DRAMATIC FOREGROUND GOTHIC FRAMING PILLARS (parallax 1.38)
    # ------------------------------------------------------------------
    w_fg = layer_width(1.38)
    fg_meshes = []
    # Extreme left/right silhouetted Gothic foreground buttress pillars + corner arch framing (never hides fighters!)
    for s in (-1.0, 1.0):
        fg_meshes.append((*_cyl_mesh(s * 11.4, -1.0, 12.0, 6.2, 1.05, 0.98, 16, fluted=True), "deep_stone", None))
        fg_meshes.append((*_box_mesh(s * 11.4, 6.6, 6.2, 2.5, 0.72, 2.5), "gold_trim", None))
        fg_meshes.append((*_box_mesh(s * 12.6, 5.0, 6.0, 2.2, 12.0, 2.4), "deep_stone", None))
    fg_raw = e3d.render_static_meshes(
        _to_render(fg_meshes), mats,
        width=w_fg, height=SCREEN_H, ssaa=2,
        cam_pos=CAM_POS, cam_target=CAM_TGT, fov_deg=FOV,
        key_dir=(0.0, 0.4, 0.9), key_color=(0.55, 0.42, 0.38),
        rim_dir=(0.0, 0.4, -0.9), rim_color=(1.05, 0.58, 0.28),
        sky_fill=(0.12, 0.10, 0.20), ground_fill=(0.24, 0.14, 0.10),
    )
    # Darken slightly for deep foreground arcade silhouette contrast & save lean palette PNG
    fg_arr = np.asarray(fg_raw, dtype=np.float32)
    fg_arr[..., :3] *= 0.62
    fg_im = Image.fromarray(fg_arr.astype(np.uint8), "RGBA")
    fg_im.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(
        os.path.join(OUT_DIR, "layer_fg.png"), optimize=True
    )
    print(f"[Stage v3] layer_fg.png {fg_im.size}", flush=True)

    # ------------------------------------------------------------------
    # ANIMATED SHEETS (GOD-RAYS + SACRED BRAZIER FLAMES)
    # ------------------------------------------------------------------
    godrays = build_animated_godrays(683, 384)
    godrays.save(os.path.join(OUT_DIR, "anim_godrays.png"), optimize=True)
    flames = build_animated_flames(96, 170, 8)
    flames.save(os.path.join(OUT_DIR, "anim_flames.png"), optimize=True)
    print("[Stage v3] anim_godrays.png & anim_flames.png saved", flush=True)

    # ------------------------------------------------------------------
    # COMPUTE EXACT SCREEN-SPACE BRAZIER FLAME POSITIONS FROM 3D PROJECTION!
    # ------------------------------------------------------------------
    def project_brazier(wx, wy, wz, layer_w):
        view = e3d.mat4_look_at(CAM_POS, CAM_TGT)
        proj = e3d.mat4_perspective(FOV, layer_w / float(SCREEN_H), 0.2, 160.0)
        vp = proj @ view
        p = vp @ np.array([wx, wy, wz, 1.0], dtype=np.float32)
        ndc_x = p[0] / p[3]
        ndc_y = p[1] / p[3]
        px_x = (ndc_x * 0.5 + 0.5) * layer_w
        px_y = (0.5 - ndc_y * 0.5) * SCREEN_H
        return round(float(px_x / layer_w), 4), int(round(px_y))

    b1_l, by1 = project_brazier(-8.6, 1.54, -3.5, w_row)
    b1_r, _ = project_brazier(8.6, 1.54, -3.5, w_row)
    b2_l, by2 = project_brazier(-6.8, 1.24, -8.5, w_mid)
    b2_r, _ = project_brazier(6.8, 1.24, -8.5, w_mid)

    stage_meta = {
        "name": "Sanctum of the Crimson Lotus Rose",
        "stage_width": STAGE_W,
        "ground_y": 670,
        "horizon_y": 548,
        "layers": [
            {"id": "sky", "file": "layer_sky.png", "parallax": 0.04, "y": 0},
            {"id": "wall", "file": "layer_wall.png", "parallax": 0.12, "y": 0},
            {"id": "godrays", "anim": "godrays", "parallax": 0.20, "blend": "add", "x": 0, "y": 24, "scale": 2.35, "alpha": 0.72},
            {"id": "floor", "file": "layer_floor.png", "parallax": 1.00, "y": 0},
            {"id": "mid", "file": "layer_mid.png", "parallax": 0.34, "y": 0},
            {"id": "row", "file": "layer_row.png", "parallax": 0.68, "y": 0},
        ],
        "foreground": {"id": "fg", "file": "layer_fg.png", "parallax": 1.38},
        "animated": {
            "flames": {"file": "anim_flames.png", "frames": 8, "cols": 8, "rows": 1, "fps": 12},
            "godrays": {"file": "anim_godrays.png", "frames": 8, "cols": 4, "rows": 2, "fps": 3},
        },
        "braziers": [
            {"layer_parallax": 0.68, "x": b1_l, "scale": 0.92, "y": by1},
            {"layer_parallax": 0.68, "x": b1_r, "scale": 0.92, "y": by1},
            {"layer_parallax": 0.34, "x": b2_l, "scale": 0.56, "y": by2},
            {"layer_parallax": 0.34, "x": b2_r, "scale": 0.56, "y": by2},
        ],
        "rose_window_center": [rcx, rcy],
    }
    with open(os.path.join(OUT_DIR, "stage.json"), "w", encoding="utf-8") as f:
        json.dump(stage_meta, f, indent=1)
    print(f"[Stage v3] braziers projected: row=({b1_l},{by1}), mid=({b2_l},{by2})", flush=True)

    # ------------------------------------------------------------------
    # EXPORT COMPLETE 3D ARCHITECTURAL BASE SCENE (OBJ + GLB) TO dev-resources/
    # ------------------------------------------------------------------
    scene = trimesh.Scene()
    obj_lines = ["# Sanctum of the Crimson Lotus Rose — 3D Base Architectural Scene (v3)"]
    v_off = 1
    for idx, (pos, uvs, tris, mname) in enumerate(all_dev_meshes):
        tm = trimesh.Trimesh(vertices=pos, faces=tris, process=False)
        scene.add_geometry(tm, node_name=f"{mname}_{idx}", geom_name=f"{mname}_{idx}")
        obj_lines.append(f"\no {mname}_{idx}")
        obj_lines.append(f"usemtl {mname}")
        for p in pos:
            obj_lines.append(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
        for tr in tris:
            obj_lines.append(f"f {int(tr[0])+v_off} {int(tr[1])+v_off} {int(tr[2])+v_off}")
        v_off += len(pos)
    with open(os.path.join(DEV_DIR, "lotus_rose_sanctum_base.obj"), "w") as f:
        f.write("\n".join(obj_lines) + "\n")
    scene.export(os.path.join(DEV_DIR, "lotus_rose_sanctum_base.glb"))
    print(f"[Stage v3] Exported 3D base OBJ & GLB ({v_off-1} verts)", flush=True)

    # Render in-game visual-preview composite!
    import stage_preview as sp
    prev = sp.compose()
    prev.save(os.path.join(PREVIEW_DIR, "stage_lotus_rose_sanctum.png"), optimize=True)
    print("[Stage v3] visual-preview/stage_lotus_rose_sanctum.png updated!", flush=True)


if __name__ == "__main__":
    build_all()
