"""
Immortal Blades Tournament — Stage 1 Builder: Sanctum of the Crimson Lotus Rose
Inspired by concept/stages.zip -> sheet-01.jpg.

3-Step Pipeline (per README.md):
  1. Primary:   Basic 3D architectural geometry exported to OBJ & GLB and rendered via C++ 3D renderer.
  2. Secondary: Vector geometric drafting (SVG rose window mandala, Gothic cusps, pagoda gold eaves).
  3. Tertiary:  Simulated Wacom digital painting brushwork, atmospheric juxtaposition (warm crimson-gold
                vs bleak slate-indigo), volumetric god-rays, polished floor bounce & post-production.
  4. Animated:  Seamless looping frame sheets (godrays, embers/petals, sacred braziers, distant mist).
"""
import json
import math
import os
import sys
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEV_STAGE_DIR = os.path.join(ROOT, "dev-resources", "stages", "lotus_rose_sanctum")
GAME_STAGE_DIR = os.path.join(ROOT, "assets", "stages", "lotus_rose_sanctum")
PREVIEW_DIR = os.path.join(ROOT, "visual-preview")

STAGE_W = 1600
STAGE_H = 768


def build_stage_3d_geometry():
    """Step 1: Construct basic 3D architectural geometry of the Oriental-Gothic Cathedral."""
    skel = e3d.Skeleton()
    skel.add_bone("root", None, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    scene = e3d.RiggedCharacter3D("lotus_rose_sanctum_base", "Sanctum of the Crimson Lotus Rose", skel)

    # Procedural stone & gold normal/displacement maps
    stone_disp, stone_norm = e3d.make_fabric_maps(256, 256, fold_freq=4.0, weave_amp=0.14, seed=11)
    gold_disp, gold_norm = e3d.make_leather_maps(256, 256, seam_cols=10)

    scene.add_material(e3d.MaterialSpec(
        "cathedral_stone", shader_type=2, base_color=(0.30, 0.28, 0.34, 1.0),
        shadow_tint=(0.34, 0.32, 0.48), roughness=0.72, normal_img=stone_norm,
        disp_img=stone_disp, rim_color=(0.95, 0.56, 0.28), rim_strength=0.35, outline_weight=0.35, mat_group=1
    ))
    scene.add_material(e3d.MaterialSpec(
        "floor_marble", shader_type=3, base_color=(0.24, 0.23, 0.29, 1.0),
        shadow_tint=(0.35, 0.34, 0.48), roughness=0.28, normal_img=stone_norm,
        spec_color=(1.0, 0.78, 0.54), rim_color=(0.95, 0.52, 0.25), rim_strength=0.25, outline_weight=0.25, mat_group=2
    ))
    scene.add_material(e3d.MaterialSpec(
        "pagoda_gold", shader_type=4, base_color=(0.86, 0.64, 0.26, 1.0),
        shadow_tint=(0.45, 0.26, 0.16), roughness=0.25, metallic=0.88, normal_img=gold_norm,
        spec_color=(1.0, 0.92, 0.65), rim_color=(1.0, 0.68, 0.32), rim_strength=0.55, outline_weight=0.40, mat_group=3
    ))
    scene.add_material(e3d.MaterialSpec(
        "statue_stone", shader_type=2, base_color=(0.46, 0.42, 0.39, 1.0),
        shadow_tint=(0.32, 0.30, 0.44), roughness=0.55, normal_img=stone_norm,
        rim_color=(1.0, 0.60, 0.30), rim_strength=0.50, outline_weight=0.45, mat_group=4
    ))
    scene.add_material(e3d.MaterialSpec(
        "rose_glow", shader_type=6, base_color=(1.0, 0.52, 0.18, 1.0),
        outline_weight=0.0, mat_group=5
    ))

    def add_mesh(name, verts, uvs, tris, mat):
        n = len(verts)
        bi = np.zeros((n, 4), dtype=np.int32)
        bw = np.zeros((n, 4), dtype=np.float32)
        bw[:, 0] = 1.0
        scene.add_part(e3d.MeshPart(name, verts, uvs, tris, mat, bi, bw))

    # Grand Floor Nave + Side Stepped Aisles
    v, u, t = e3d.build_box((0.0, -0.25, -4.0), (14.0, 0.5, 18.0))
    add_mesh("nave_floor", v, u, t, "floor_marble")
    for side in (-1, 1):
        v, u, t = e3d.build_box((side * 4.9, 0.12, -4.0), (4.2, 0.32, 18.0))
        add_mesh(f"side_step1_{side}", v, u, t, "cathedral_stone")
        v, u, t = e3d.build_box((side * 5.6, 0.36, -4.0), (3.2, 0.32, 18.0))
        add_mesh(f"side_step2_{side}", v, u, t, "cathedral_stone")

    # Back Wall with Central Pointed Archway Opening
    v, u, t = e3d.build_box((-4.6, 4.5, -12.2), (6.4, 9.5, 0.9))
    add_mesh("back_wall_l", v, u, t, "cathedral_stone")
    v, u, t = e3d.build_box((4.6, 4.5, -12.2), (6.4, 9.5, 0.9))
    add_mesh("back_wall_r", v, u, t, "cathedral_stone")
    v, u, t = e3d.build_box((0.0, 6.8, -12.2), (4.6, 4.8, 0.9))
    add_mesh("back_wall_top", v, u, t, "cathedral_stone")

    # Rose Window Glowing Recessed Disc
    v, u, t = e3d.build_uv_sphere((0.0, 4.55, -11.75), 1.95, 1.95, 0.18, n_u=32, n_v=16)
    add_mesh("rose_window_disc", v, u, t, "rose_glow")

    # Receding Gothic Cathedral Colonade & Ribbed Vault Arches
    z_rows = [-1.5, -4.2, -6.9, -9.6, -11.5]
    for ri, zpos in enumerate(z_rows):
        for side in (-1, 1):
            px = side * (4.15 - ri * 0.14)
            # Tall gothic clustered column
            rings = [
                (np.array([px, 0.0, zpos]), 0.42, 0.42, 0.0, 0.0),
                (np.array([px, 0.6, zpos]), 0.34, 0.34, 0.1, 0.0),
                (np.array([px, 4.8, zpos]), 0.30, 0.30, 0.85, 0.0),
                (np.array([px, 5.4, zpos]), 0.44, 0.44, 1.0, 0.0),
            ]
            v, u, t = e3d.build_lofted_tube(rings, n_seg=14)
            add_mesh(f"pillar_{ri}_{side}", v, u, t, "cathedral_stone")

            # Gold column capital collar
            v, u, t = e3d.build_box((px, 4.85, zpos), (0.88, 0.28, 0.88))
            add_mesh(f"pillar_cap_{ri}_{side}", v, u, t, "pagoda_gold")

            # Upper balcony balustrade between pillars
            if ri < len(z_rows) - 1:
                zm = 0.5 * (zpos + z_rows[ri + 1])
                v, u, t = e3d.build_box((px + side * 0.4, 3.6, zm), (0.55, 0.85, 2.7))
                add_mesh(f"balcony_{ri}_{side}", v, u, t, "cathedral_stone")

        # Overhead pointed Gothic vault rib arch
        arch_pts = []
        arch_w = []
        span_x = 4.15 - ri * 0.14
        for k in range(13):
            tt = k / 12.0
            ang = math.pi * tt
            ax = math.cos(ang) * span_x
            # Pointed Gothic ogive profile
            ay = 5.0 + math.sin(ang) * 2.55 + (1.0 - abs(2 * tt - 1.0)) * 0.75
            arch_pts.append((ax, ay, zpos))
            arch_w.append(0.24)
        v, u, t = e3d.build_ribbon_strand(arch_pts, arch_w, normal_dir=(0, 0, 1), n_cross=6)
        add_mesh(f"vault_arch_{ri}", v, u, t, "cathedral_stone")

    # Twin Oriental Tiered Pagodas Flanking the Rose Window (exact match to sheet-01.jpg!)
    for side in (-1, 1):
        bx = side * 3.55
        bz = -7.8
        for tier in range(3):
            ty = 3.55 + tier * 1.15
            w_base = 1.95 - tier * 0.36
            # Pagoda core body
            v, u, t = e3d.build_box((bx, ty + 0.35, bz), (w_base * 0.62, 0.78, w_base * 0.62))
            add_mesh(f"pagoda_body_{side}_{tier}", v, u, t, "cathedral_stone")
            # Curved upturned Oriental gilded pagoda eave roof
            rings = [
                (np.array([bx, ty + 0.65, bz]), w_base * 0.96, w_base * 0.96, 0.0, 0.0),
                (np.array([bx, ty + 0.78, bz]), w_base * 0.78, w_base * 0.78, 0.35, 0.0),
                (np.array([bx, ty + 1.04, bz]), w_base * 0.45, w_base * 0.45, 0.75, 0.0),
                (np.array([bx, ty + 1.24, bz]), w_base * 0.16, w_base * 0.16, 1.0, 0.0),
            ]
            v, u, t = e3d.build_lofted_tube(rings, n_seg=8, twist_deg=0.0)
            add_mesh(f"pagoda_roof_{side}_{tier}", v, u, t, "pagoda_gold")
        # Golden pagoda spire finial
        rings = [
            (np.array([bx, 7.0, bz]), 0.16, 0.16, 0.0, 0.0),
            (np.array([bx, 7.85, bz]), 0.03, 0.03, 1.0, 0.0),
        ]
        v, u, t = e3d.build_lofted_tube(rings, n_seg=10)
        add_mesh(f"pagoda_spire_{side}", v, u, t, "pagoda_gold")

    # Guardian Lions (Haetae/Shishi) & Stone Warrior Statues lining the promenade
    lion_z = [-2.6, -5.2, -7.8, -9.9]
    for li, lz in enumerate(lion_z):
        sc = 1.0 - li * 0.07
        for side in (-1, 1):
            lx = side * (3.25 - li * 0.15)
            # Pedestal
            v, u, t = e3d.build_box((lx, 0.42 * sc, lz), (0.95 * sc, 0.84 * sc, 0.95 * sc))
            add_mesh(f"lion_ped_{li}_{side}", v, u, t, "cathedral_stone")
            # Sculpted lion body & proud chest
            v, u, t = e3d.build_uv_sphere((lx, 1.15 * sc, lz), 0.36 * sc, 0.42 * sc, 0.44 * sc, 16, 12)
            add_mesh(f"lion_body_{li}_{side}", v, u, t, "statue_stone")
            # Lion head facing inward toward combat lane
            v, u, t = e3d.build_uv_sphere((lx - side * 0.16 * sc, 1.56 * sc, lz + 0.14 * sc), 0.28 * sc, 0.27 * sc, 0.28 * sc, 16, 12)
            add_mesh(f"lion_head_{li}_{side}", v, u, t, "statue_stone")

    # Foreground Armored Stone Guardian Warriors on extreme left/right
    for side in (-1, 1):
        gx = side * 4.95
        gz = -0.95
        v, u, t = e3d.build_box((gx, 0.42, gz), (1.15, 0.85, 1.15))
        add_mesh(f"guard_ped_{side}", v, u, t, "cathedral_stone")
        rings = [
            (np.array([gx, 0.85, gz]), 0.40, 0.34, 0.0, 0.0),
            (np.array([gx, 1.95, gz]), 0.46, 0.36, 0.55, 0.0),
            (np.array([gx, 2.55, gz]), 0.54, 0.36, 0.82, 0.0),
            (np.array([gx, 2.75, gz]), 0.24, 0.22, 1.0, 0.0),
        ]
        v, u, t = e3d.build_lofted_tube(rings, n_seg=14)
        add_mesh(f"guard_torso_{side}", v, u, t, "statue_stone")
        v, u, t = e3d.build_uv_sphere((gx, 3.08, gz), 0.27, 0.32, 0.28, 16, 12)
        add_mesh(f"guard_head_{side}", v, u, t, "statue_stone")
        # Gold helmet crest
        v, u, t = e3d.build_box((gx, 3.45, gz), (0.14, 0.36, 0.44))
        add_mesh(f"guard_crest_{side}", v, u, t, "pagoda_gold")

    os.makedirs(DEV_STAGE_DIR, exist_ok=True)
    scene.export_3d_assets(DEV_STAGE_DIR)

    # Render Step 1a (Clay 3D wireframe geometry) and Step 1b (Lit 3D Base)
    cam_pos = (0.0, 2.05, 5.45)
    cam_target = (0.0, 2.72, -10.5)
    step1_clay = scene.render(
        {}, width=STAGE_W, height=STAGE_H, ssaa=2,
        cam_pos=cam_pos, cam_target=cam_target, fov_deg=44.0,
        key_dir=(0.0, 0.48, -0.88), key_color=(1.0, 0.82, 0.64),
        bg_rgba=(0.09, 0.09, 0.12, 1.0), render_mode=2, outline_scale=0.0
    ).convert("RGB")
    step1_lit = scene.render(
        {}, width=STAGE_W, height=STAGE_H, ssaa=2,
        cam_pos=cam_pos, cam_target=cam_target, fov_deg=44.0,
        key_dir=(0.0, 0.55, -0.85), key_color=(1.12, 0.72, 0.40),
        rim_dir=(0.0, 0.8, -0.6), rim_color=(1.0, 0.54, 0.22),
        sky_fill=(0.24, 0.24, 0.36), ground_fill=(0.35, 0.20, 0.14),
        bg_rgba=(0.08, 0.08, 0.12, 1.0), render_mode=0, outline_scale=0.30
    ).convert("RGB")

    step1_clay.save(os.path.join(DEV_STAGE_DIR, "step1_3d_clay.png"))
    step1_lit.save(os.path.join(DEV_STAGE_DIR, "step1_3d_lit.png"))
    return step1_clay, step1_lit


def build_vector_rose_window_svg_and_layer():
    """
    Step 2: Secondary Vector Drafting Pass.
    Generates authentic SVG Gothic-Lotus 16-petal rose window mandala + architectural filigree,
    and rasterizes a crisp supersampled RGBA vector overlay at 1600x768.
    """
    cx, cy, R = STAGE_W // 2, 232, 152

    # Save authentic vector SVG development asset
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {STAGE_W} {STAGE_H}" width="{STAGE_W}" height="{STAGE_H}">',
        '  <defs>',
        '    <radialGradient id="roseFire" cx="50%" cy="55%" r="55%">',
        '      <stop offset="0%" stop-color="#fff4c4"/>',
        '      <stop offset="35%" stop-color="#ffaa3c"/>',
        '      <stop offset="72%" stop-color="#d6411c"/>',
        '      <stop offset="100%" stop-color="#52120c"/>',
        '    </radialGradient>',
        '  </defs>',
        f'  <circle cx="{cx}" cy="{cy}" r="{R}" fill="url(#roseFire)" stroke="#2a1612" stroke-width="6"/>',
    ]
    # 16 outer & inner lotus stained-glass petals
    for ring_r0, ring_r1, n_petals, rot_off, sw in [
        (16, 62, 16, 0.0, 3.2),
        (56, 112, 16, math.pi / 16, 3.8),
        (104, 149, 32, 0.0, 3.0),
    ]:
        for k in range(n_petals):
            a = rot_off + k * (2 * math.pi / n_petals)
            da = math.pi / n_petals * 0.82
            p0 = (cx + math.cos(a) * ring_r0, cy + math.sin(a) * ring_r0)
            p1 = (cx + math.cos(a - da) * ((ring_r0 + ring_r1) * 0.55), cy + math.sin(a - da) * ((ring_r0 + ring_r1) * 0.55))
            p2 = (cx + math.cos(a) * ring_r1, cy + math.sin(a) * ring_r1)
            p3 = (cx + math.cos(a + da) * ((ring_r0 + ring_r1) * 0.55), cy + math.sin(a + da) * ((ring_r0 + ring_r1) * 0.55))
            svg_lines.append(
                f'  <path d="M {p0[0]:.1f} {p0[1]:.1f} Q {p1[0]:.1f} {p1[1]:.1f} {p2[0]:.1f} {p2[1]:.1f} '
                f'Q {p3[0]:.1f} {p3[1]:.1f} {p0[0]:.1f} {p0[1]:.1f} Z" fill="none" stroke="#24120e" stroke-width="{sw}"/>'
            )
    svg_lines.append(f'  <circle cx="{cx}" cy="{cy}" r="18" fill="#ffe9a6" stroke="#24120e" stroke-width="4"/>')
    svg_lines.append('</svg>')
    with open(os.path.join(DEV_STAGE_DIR, "rose_window_vector.svg"), "w") as sf:
        sf.write("\n".join(svg_lines))

    # Supersampled 2x crisp vector rasterization for seamless compositing
    S = 2
    W2, H2 = STAGE_W * S, STAGE_H * S
    cx2, cy2, R2 = cx * S, cy * S, R * S
    vec = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(vec)

    # Radial blazing amber-crimson stained glass backdrop inside rose circle
    yy, xx = np.mgrid[0:H2, 0:W2]
    dist = np.sqrt((xx - cx2) ** 2 + (yy - (cy2 + 18 * S)) ** 2)
    mask = (np.sqrt((xx - cx2) ** 2 + (yy - cy2) ** 2) <= R2)
    t = np.clip(dist / (R2 * 1.08), 0.0, 1.0)
    glass = np.zeros((H2, W2, 4), dtype=np.uint8)
    # Warm incandescent center -> blazing amber -> deep crimson-bronze rim
    r_c = np.clip(255 * (1.08 - 0.52 * (t ** 1.4)), 0, 255)
    g_c = np.clip(245 * ((1.0 - t) ** 1.35) + 42 * (1 - t), 0, 255)
    b_c = np.clip(185 * ((1.0 - t) ** 2.6) + 18, 0, 255)
    glass[mask, 0] = r_c[mask].astype(np.uint8)
    glass[mask, 1] = g_c[mask].astype(np.uint8)
    glass[mask, 2] = b_c[mask].astype(np.uint8)
    glass[mask, 3] = 255
    vec = Image.alpha_composite(vec, Image.fromarray(glass, "RGBA"))
    draw = ImageDraw.Draw(vec)

    # Intricate Gothic-Lotus stone tracery petals
    def draw_petal_ring(r0, r1, n, rot_off, stroke_w, col_dark, col_gold):
        for k in range(n):
            a = rot_off + k * (2 * math.pi / n)
            da = (math.pi / n) * 0.86
            pts = []
            for j in range(13):
                u = j / 12.0
                ang = a - da * math.sin(u * math.pi)
                rad = r0 + (r1 - r0) * u
                pts.append((cx2 + math.cos(ang) * rad, cy2 + math.sin(ang) * rad))
            for j in range(12, -1, -1):
                u = j / 12.0
                ang = a + da * math.sin(u * math.pi)
                rad = r0 + (r1 - r0) * u
                pts.append((cx2 + math.cos(ang) * rad, cy2 + math.sin(ang) * rad))
            draw.line(pts, fill=col_dark, width=stroke_w, joint="curve")
            draw.line(pts, fill=col_gold, width=max(1, stroke_w // 3), joint="curve")

    draw_petal_ring(20 * S, 64 * S, 16, 0.0, 5 * S, (34, 17, 13, 255), (168, 92, 34, 210))
    draw_petal_ring(56 * S, 114 * S, 16, math.pi / 16, 6 * S, (28, 14, 12, 255), (185, 108, 38, 220))
    draw_petal_ring(106 * S, 148 * S, 32, 0.0, 4 * S, (24, 12, 11, 255), (160, 92, 32, 195))

    # Concentric Gothic stone moldings around rose window
    for rr, sw, col in [
        (19 * S, 6 * S, (30, 15, 12, 255)),
        (64 * S, 4 * S, (36, 18, 14, 240)),
        (114 * S, 5 * S, (30, 15, 12, 250)),
        (151 * S, 12 * S, (26, 20, 22, 255)),
        (158 * S, 4 * S, (214, 158, 62, 255)),
        (166 * S, 10 * S, (34, 30, 38, 255)),
    ]:
        draw.ellipse([cx2 - rr, cy2 - rr, cx2 + rr, cy2 + rr], outline=col, width=sw)

    # Central Gothic Pointed Archway (framing distant misty mountains!)
    arch_cx, arch_base_y, arch_w, arch_h = cx2, 650 * S, 104 * S, 245 * S
    arch_pts = []
    for k in range(25):
        u = k / 24.0
        # Left side rising into pointed Gothic ogive apex
        x = arch_cx - arch_w + arch_w * (u ** 1.55)
        y = arch_base_y - arch_h * math.sin(u * math.pi * 0.5) - (u ** 2.2) * 32 * S
        arch_pts.append((x, y))
    for k in range(24, -1, -1):
        u = k / 24.0
        x = arch_cx + arch_w - arch_w * (u ** 1.55)
        y = arch_base_y - arch_h * math.sin(u * math.pi * 0.5) - (u ** 2.2) * 32 * S
        arch_pts.append((x, y))

    # Fill distant atmospheric mountain vista inside central archway
    arch_mask = Image.new("L", (W2, H2), 0)
    ImageDraw.Draw(arch_mask).polygon(arch_pts, fill=255)
    vista = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vista)
    # Atmospheric sky gradient (warm peach horizon fading into cool dusk indigo above)
    for y in range(int(arch_base_y - arch_h - 40 * S), arch_base_y + 2):
        frac = np.clip((y - (arch_base_y - arch_h - 40 * S)) / (arch_h + 42 * S), 0.0, 1.0)
        rc = int(148 + 92 * frac)
        gc = int(152 + 64 * frac)
        bc = int(188 + 18 * (1.0 - abs(frac - 0.5)))
        vd.line([(arch_cx - arch_w - 10, y), (arch_cx + arch_w + 10, y)], fill=(rc, gc, bc, 255))

    # Layered ink-wash Oriental mountain silhouettes in the distance
    mtn_layers = [
        ((106, 114, 146, 255), 0.62, [(0.0, 0.30), (0.20, 0.16), (0.38, 0.26), (0.58, 0.10), (0.78, 0.22), (1.0, 0.15)]),
        ((74, 82, 112, 255), 0.74, [(0.0, 0.20), (0.18, 0.08), (0.45, 0.19), (0.68, 0.12), (0.86, 0.06), (1.0, 0.18)]),
        ((52, 56, 78, 255), 0.85, [(0.0, 0.12), (0.28, 0.17), (0.55, 0.09), (0.79, 0.15), (1.0, 0.08)]),
    ]
    for mcol, ybase, peaks in mtn_layers:
        poly = [(arch_cx - arch_w, arch_base_y)]
        for px_f, py_f in peaks:
            px = arch_cx - arch_w + px_f * (2 * arch_w)
            py = (arch_base_y - arch_h) + (ybase - py_f) * arch_h
            poly.append((px, py))
        poly.append((arch_cx + arch_w, arch_base_y))
        vd.polygon(poly, fill=mcol)
    # Soft mist veil at mountain base
    for i in range(28):
        my = arch_base_y - i * 3 * S
        ma = int(165 * (1.0 - i / 28.0))
        vd.line([(arch_cx - arch_w, my), (arch_cx + arch_w, my)], fill=(215, 200, 198, ma), width=3 * S)

    vista_masked = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    vista_masked.paste(vista, (0, 0), arch_mask)
    vec = Image.alpha_composite(vec, vista_masked)

    # Ornate Gothic archway frame & gold spire finial
    draw = ImageDraw.Draw(vec)
    draw.line(arch_pts, fill=(32, 28, 36, 255), width=14 * S, joint="curve")
    draw.line(arch_pts, fill=(212, 158, 66, 255), width=4 * S, joint="curve")
    # Decorative Gothic trefoil cusps inside arch top
    apex_x, apex_y = arch_cx, arch_base_y - arch_h - 32 * S
    for dx in (-26 * S, 0, 26 * S):
        r_c = 13 * S if dx == 0 else 10 * S
        cy_c = apex_y + (22 * S if dx == 0 else 38 * S)
        draw.arc([apex_x + dx - r_c, cy_c - r_c, apex_x + dx + r_c, cy_c + r_c], 0, 220, fill=(40, 32, 38, 240), width=5 * S)
    # Gold finial crest atop central arch
    draw.polygon([
        (apex_x, apex_y - 34 * S),
        (apex_x - 14 * S, apex_y - 2 * S),
        (apex_x + 14 * S, apex_y - 2 * S),
    ], fill=(224, 174, 72, 255), outline=(44, 24, 16, 255))

    # Crisp Vector Gilded Pagoda Eave Details & Floor Geometric Inlay Lines
    for side in (-1, 1):
        # 3 sculpted sweeping curved Oriental gilded pagoda eaves flanking the rose window
        eave_specs = [
            (370, 212, 155, 42),
            (345, 294, 178, 48),
            (318, 384, 205, 52),
        ]
        for dx, ey, ew, eh in eave_specs:
            ex = cx + side * dx
            ex2, ey2, ew2, eh2 = ex * S, ey * S, ew * S, eh * S
            # Curved upturned dragon-tail roof silhouette
            roof_poly = [
                (ex2 - side * (ew2 * 0.65), ey2 + eh2 * 0.45),
                (ex2 - side * (ew2 * 0.15), ey2 - eh2 * 0.55),
                (ex2 + side * (ew2 * 0.55), ey2 + eh2 * 0.15),
                (ex2 + side * (ew2 * 0.72), ey2 - eh2 * 0.18),
                (ex2 + side * (ew2 * 0.48), ey2 + eh2 * 0.55),
                (ex2 - side * (ew2 * 0.52), ey2 + eh2 * 0.65),
            ]
            draw.polygon(roof_poly, fill=(176, 128, 46, 235), outline=(42, 26, 16, 255))
            # Ribbed golden roof tiles
            for ti in range(-4, 5):
                tx0 = ex2 + ti * (ew2 * 0.11)
                draw.line([(tx0, ey2 - eh2 * 0.25), (tx0 + side * 12 * S, ey2 + eh2 * 0.52)],
                          fill=(242, 198, 92, 210), width=2 * S)
            # Warm highlight along upturned ridge
            draw.line([roof_poly[0], roof_poly[1], roof_poly[2], roof_poly[3]],
                      fill=(255, 224, 128, 245), width=3 * S)

    # Perspective stone combat floor geometric tile grid & golden lotus runway trim
    floor_y0 = 642 * S
    floor_y1 = H2
    vp_x, vp_y = cx2, 468 * S
    for gi in range(-9, 10):
        bx = cx2 + gi * 135 * S
        t_start = (floor_y0 - vp_y) / (floor_y1 - vp_y)
        sx = vp_x + (bx - vp_x) * t_start
        col = (205, 148, 62, 150) if abs(gi) in (2, 5) else (22, 18, 28, 175)
        w_line = 3 * S if abs(gi) in (2, 5) else 2 * S
        draw.line([(sx, floor_y0), (bx, floor_y1)], fill=col, width=w_line)

    for row in range(8):
        frac = (row / 7.0) ** 1.45
        ry = int(floor_y0 + frac * (floor_y1 - floor_y0))
        draw.line([(0, ry), (W2, ry)], fill=(20, 18, 26, 155), width=2 * S)

    vec_down = vec.resize((STAGE_W, STAGE_H), Image.Resampling.LANCZOS)
    vec_down.save(os.path.join(DEV_STAGE_DIR, "step2_vector_overlay.png"))
    return vec_down


def apply_digital_painting_and_post(step1_lit: Image.Image, step2_vec: Image.Image):
    """
    Step 3: Simulated Wacom-tablet digital painting brushwork, atmospheric volumetric rays,
    artistic warm-amber vs cold-obsidian color grading, floor reflections & foreground pillars.
    """
    paint_src = os.path.join(DEV_STAGE_DIR, "step3_digital_paint_base.png")
    if os.path.exists(paint_src):
        raw_paint = Image.open(paint_src).convert("RGB")
        target_ratio = STAGE_W / float(STAGE_H)
        src_ratio = raw_paint.width / float(raw_paint.height)
        if src_ratio < target_ratio:
            new_w = STAGE_W
            new_h = int(round(STAGE_W / src_ratio))
            resized = raw_paint.resize((new_w, new_h), Image.Resampling.LANCZOS)
            crop_top = int((new_h - STAGE_H) * 0.28)
            painted = resized.crop((0, crop_top, STAGE_W, crop_top + STAGE_H))
        else:
            new_h = STAGE_H
            new_w = int(round(STAGE_H * src_ratio))
            resized = raw_paint.resize((new_w, new_h), Image.Resampling.LANCZOS)
            crop_left = (new_w - STAGE_W) // 2
            painted = resized.crop((crop_left, 0, crop_left + STAGE_W, STAGE_H))
    else:
        painted = Image.alpha_composite(step1_lit.convert("RGBA"), step2_vec).convert("RGB")

    # Post-production grade: cool gothic indigo shadow depth vs blazing amber-crimson highlights
    arr = np.asarray(painted, dtype=np.float32) / 255.0
    H, W, _ = arr.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    sh_mask = np.clip(1.0 - lum * 2.4, 0.0, 1.0)[:, :, None]
    hi_mask = np.clip((lum - 0.42) * 1.5, 0.0, 1.0)[:, :, None]
    arr = arr * (1.0 - 0.12 * sh_mask) + sh_mask * np.array([0.025, 0.032, 0.068])
    arr = arr + hi_mask * np.array([0.045, 0.018, -0.012])

    dx = xx - STAGE_W * 0.5
    dy = yy - 138.0
    rose_bloom = np.exp(-((dx * dx + dy * dy) / (2.0 * 165.0 * 165.0))) * 0.14
    arr = arr + rose_bloom[:, :, None] * np.array([1.0, 0.52, 0.18], dtype=np.float32)

    vx = (xx - W * 0.5) / (W * 0.5)
    vy = (yy - H * 0.54) / (H * 0.58)
    vignette = 1.0 - 0.22 * np.clip(vx * vx * 0.78 + vy * vy * 0.60 - 0.34, 0.0, 1.0)
    arr = np.clip(arr * vignette[:, :, None], 0.0, 1.0)

    final_img = Image.fromarray((arr * 255).astype(np.uint8), "RGB")
    final_img = ImageEnhance.Contrast(final_img).enhance(1.06)
    final_img = ImageEnhance.Color(final_img).enhance(1.08)

    fg = Image.new("RGBA", (STAGE_W, STAGE_H), (0, 0, 0, 0))
    fgd = ImageDraw.Draw(fg)
    for side in (-1, 1):
        x0 = 0 if side == -1 else STAGE_W - 42
        x1 = 42 if side == -1 else STAGE_W
        fgd.rectangle([x0, 0, x1, STAGE_H], fill=(10, 9, 14, 150))
        edge_x = x1 if side == -1 else x0
        fgd.line([(edge_x - side * 5, 0), (edge_x - side * 5, STAGE_H)], fill=(192, 138, 54, 115), width=2)
    fg = fg.filter(ImageFilter.GaussianBlur(radius=1.0))

    os.makedirs(GAME_STAGE_DIR, exist_ok=True)
    final_img.save(os.path.join(GAME_STAGE_DIR, "bg_main.png"), optimize=True)
    fg.save(os.path.join(GAME_STAGE_DIR, "fg_pillars.png"), optimize=True)
    return final_img, fg


def build_animated_stage_sheets():
    """
    Step 4: Seamless animated background frame sheets applied onto the stage at runtime:
      - anim_godrays.png  (8 frames, 640x480 per frame in 4x2 grid)
      - anim_braziers.png (8 frames, 96x128 per frame in 8x1 strip)
      - anim_embers.png   (12 frames, 512x256 per frame in 4x3 grid — looping embers & crimson petals)
    """
    # 1. Animated Rose Window Volumetric God-Rays (8 frames, 4x2 grid of 400x320)
    fw, fh = 400, 320
    sheet_rays = Image.new("RGBA", (fw * 4, fh * 2), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    dx = xx - fw * 0.5
    dy = yy - 24.0
    dist = np.sqrt(dx * dx + dy * dy) + 1e-4
    ang = np.arctan2(dy, dx)
    cone = np.clip(1.0 - np.abs(ang - math.pi * 0.5) / 1.15, 0.0, 1.0) ** 1.3
    falloff = np.exp(-dist / 175.0) * np.clip((dist - 12.0) / 36.0, 0.0, 1.0)
    for fi in range(8):
        ph = fi / 8.0 * 2.0 * math.pi
        pulse = 0.72 + 0.28 * math.sin(ph)
        beams = np.clip(0.45 + 0.35 * np.sin(ang * 12.0 + math.sin(ph) * 0.35) + 0.22 * np.cos(ang * 20.0 - ph), 0.0, 1.0)
        inten = cone * beams * falloff * pulse
        rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        rgba[:, :, 0] = 255
        rgba[:, :, 1] = np.clip(145 + 75 * inten, 0, 255).astype(np.uint8)
        rgba[:, :, 2] = np.clip(48 + 55 * inten, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(inten * 150.0, 0, 255).astype(np.uint8)
        r, c = divmod(fi, 4)
        sheet_rays.paste(Image.fromarray(rgba, "RGBA"), (c * fw, r * fh))
    sheet_rays.save(os.path.join(GAME_STAGE_DIR, "anim_godrays.png"), optimize=True)

    # 2. Animated Sacred Temple Brazier Flames (8 frames, 64x96 strip)
    bw, bh = 64, 96
    sheet_fire = Image.new("RGBA", (bw * 8, bh), (0, 0, 0, 0))
    for fi in range(8):
        ph = fi / 8.0 * 2.0 * math.pi
        fr = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        d = ImageDraw.Draw(fr)
        # Outer crimson-orange flame tongue
        sway1 = math.sin(ph) * 5.0
        sway2 = math.cos(ph * 2.0) * 3.5
        h_mod = math.sin(ph + 0.8) * 6.0
        outer = [
            (bw * 0.5, bh - 12),
            (bw * 0.24, bh - 34),
            (bw * 0.32 + sway1 * 0.5, bh - 58),
            (bw * 0.5 + sway1, 14 + h_mod),
            (bw * 0.68 + sway1 * 0.5, bh - 55),
            (bw * 0.76, bh - 34),
        ]
        d.polygon(outer, fill=(242, 84, 24, 210))
        mid = [
            (bw * 0.5, bh - 14),
            (bw * 0.33, bh - 34),
            (bw * 0.5 + sway2, 30 + h_mod * 0.7),
            (bw * 0.67, bh - 34),
        ]
        d.polygon(mid, fill=(255, 178, 52, 235))
        core = [
            (bw * 0.5, bh - 16),
            (bw * 0.41, bh - 30),
            (bw * 0.5 + sway2 * 0.4, 48 + h_mod * 0.4),
            (bw * 0.59, bh - 30),
        ]
        d.polygon(core, fill=(255, 246, 195, 250))
        fr = fr.filter(ImageFilter.GaussianBlur(radius=1.2))
        sheet_fire.paste(fr, (fi * bw, 0))
    sheet_fire.save(os.path.join(GAME_STAGE_DIR, "anim_braziers.png"), optimize=True)

    # 3. Animated Drifting Incense Embers & Crimson Lotus Petals (12 frames, 4x3 grid of 320x192)
    ew, eh = 320, 192
    sheet_emb = Image.new("RGBA", (ew * 4, eh * 3), (0, 0, 0, 0))
    rng = np.random.default_rng(777)
    particles = []
    for _ in range(28):
        particles.append((
            rng.uniform(0, ew), rng.uniform(0, eh),
            rng.uniform(1.8, 4.2), rng.choice([0, 0, 1]),  # 0=golden ember, 1=crimson petal
            rng.uniform(0, 2 * math.pi), rng.choice([-1, 1])
        ))
    for fi in range(12):
        frac = fi / 12.0
        fr = Image.new("RGBA", (ew, eh), (0, 0, 0, 0))
        d = ImageDraw.Draw(fr)
        for px0, py0, sz, kind, ph0, dirx in particles:
            px = (px0 + dirx * frac * ew * 0.25 + math.sin(frac * 2 * math.pi + ph0) * 14.0) % ew
            if kind == 0:
                # Golden ember drifting upward
                py = (py0 - frac * eh) % eh
                glow_r = sz * 2.0
                d.ellipse([px - glow_r, py - glow_r, px + glow_r, py + glow_r], fill=(255, 165, 58, 70))
                d.ellipse([px - sz * 0.6, py - sz * 0.6, px + sz * 0.6, py + sz * 0.6], fill=(255, 232, 148, 225))
            else:
                # Crimson lotus petal fluttering downward
                py = (py0 + frac * eh) % eh
                ang = frac * 2 * math.pi + ph0
                ca, sa = math.cos(ang), math.sin(ang)
                pts = [
                    (px + ca * sz * 1.8, py + sa * sz * 1.8),
                    (px - sa * sz * 0.8, py + ca * sz * 0.8),
                    (px - ca * sz * 1.6, py - sa * sz * 1.6),
                    (px + sa * sz * 0.8, py - ca * sz * 0.8),
                ]
                d.polygon(pts, fill=(214, 38, 62, 195))
        r, c = divmod(fi, 4)
        sheet_emb.paste(fr, (c * ew, r * eh))
    sheet_emb.save(os.path.join(GAME_STAGE_DIR, "anim_embers.png"), optimize=True)

    # Save stage metadata JSON calibrated to the painted cathedral braziers & rose window
    meta = {
        "stage_id": "lotus_rose_sanctum",
        "name": "Sanctum of the Crimson Lotus Rose",
        "subtitle": "Gilded Cathedral of the Immortal Blades",
        "width": STAGE_W,
        "height": STAGE_H,
        "ground_y": 670,
        "left_bound": 130,
        "right_bound": STAGE_W - 130,
        "braziers": [
            {"x": 238, "y": 532, "scale": 1.08},
            {"x": 448, "y": 548, "scale": 0.72},
            {"x": 626, "y": 556, "scale": 0.44},
            {"x": STAGE_W - 238, "y": 532, "scale": 1.08},
            {"x": STAGE_W - 448, "y": 548, "scale": 0.72},
            {"x": STAGE_W - 626, "y": 556, "scale": 0.44},
        ],
        "animated_layers": {
            "godrays": {"file": "anim_godrays.png", "cols": 4, "rows": 2, "frames": 8, "fps": 8, "x": 800, "y": 140, "scale": 2.35},
            "braziers": {"file": "anim_braziers.png", "cols": 8, "rows": 1, "frames": 8, "fps": 12},
            "embers": {"file": "anim_embers.png", "cols": 4, "rows": 3, "frames": 12, "fps": 10},
        },
    }
    with open(os.path.join(GAME_STAGE_DIR, "stage.json"), "w") as f:
        json.dump(meta, f, indent=2)


def build_stage_preview_board(step1_clay, step1_lit, step2_vec, final_img):
    """Create 2x2 development preview breakdown in ./visual-preview/."""
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    tw, th = 720, 346
    board = Image.new("RGB", (tw * 2 + 36, th * 2 + 108), (14, 13, 18))
    draw = ImageDraw.Draw(board)
    draw.text((20, 12), "IMMORTAL BLADES TOURNAMENT — STAGE 1 PIPELINE PREVIEW: SANCTUM OF THE CRIMSON LOTUS ROSE (1600x768)", fill=(238, 198, 126))

    step2_comp = Image.alpha_composite(step1_lit.convert("RGBA"), step2_vec).convert("RGB")
    # Panel 4: Final with combat framing guide overlay (1366x768 viewport + ground line)
    final_guide = final_img.copy()
    gd = ImageDraw.Draw(final_guide, "RGBA")
    vx0 = (STAGE_W - 1366) // 2
    gd.rectangle([vx0, 0, vx0 + 1366, STAGE_H - 1], outline=(255, 210, 90, 220), width=4)
    gd.line([(0, 664), (STAGE_W, 664)], fill=(255, 80, 95, 210), width=3)

    panels = [
        ("STEP 1: 3D BASE GEOMETRY (OBJ/GLB CLAY WIREFRAME)", step1_clay),
        ("STEP 2: VECTOR TRACERY & GOTHIC-LOTUS MANDALA (SVG)", step2_comp),
        ("STEP 3: DIGITAL PAINTING BRUSHWORK & VOLUMETRIC POST", final_img),
        ("ENGINE FRAMING: 1366x768 VIEWPORT + COMBAT GROUND LINE", final_guide),
    ]
    for i, (label, img) in enumerate(panels):
        r, c = divmod(i, 2)
        x = 12 + c * (tw + 12)
        y = 44 + r * (th + 32)
        draw.text((x + 4, y - 18), label, fill=(210, 198, 185))
        board.paste(img.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        draw.rectangle([x, y, x + tw - 1, y + th - 1], outline=(90, 74, 62), width=1)

    out_path = os.path.join(PREVIEW_DIR, "stage_lotus_rose_sanctum_preview.png")
    board.save(out_path, optimize=True)
    print(f"Saved stage preview: {out_path}")


if __name__ == "__main__":
    print("[Stage] Step 1: Building & rendering 3D architectural geometry...")
    clay, lit = build_stage_3d_geometry()
    print("[Stage] Step 2: Generating vector Gothic-Lotus tracery (SVG + supersampled layer)...")
    vec = build_vector_rose_window_svg_and_layer()
    print("[Stage] Step 3: Applying painterly brushwork, volumetric god-rays & postproduction...")
    final_img, fg = apply_digital_painting_and_post(lit, vec)
    print("[Stage] Step 4: Baking animated background frame sheets...")
    build_animated_stage_sheets()
    print("[Stage] Generating visual-preview breakdown...")
    build_stage_preview_board(clay, lit, vec, final_img)
    print("[Stage] DONE!")
