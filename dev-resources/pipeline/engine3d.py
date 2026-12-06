"""
Immortal Blades Tournament — 3D Sculpting, Skeletal Rigging, Texture Baking,
GLB/OBJ Export, and C++ NPR Anime Renderer Bridge.
"""
import json
import math
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import trimesh

RENDERER_BIN = "/tmp/anime_renderer"
# v9: renderer samples bilinear (no mip chain). In-game sprites minify 1024px garment textures 3-4x -> moire on
# filigree/lace/brocade. Setting TEX_MAX pre-filters (area-average) oversized maps to the sprite sampling density.
TEX_MAX: Optional[int] = None


def ensure_renderer():
    src = os.path.join(os.path.dirname(__file__), "anime_renderer.cpp")
    if (not os.path.exists(RENDERER_BIN)) or (os.path.getmtime(src) > os.path.getmtime(RENDERER_BIN)):
        subprocess.run(
            ["g++", "-O3", "-fopenmp", "-std=c++17", src, "-o", RENDERER_BIN],
            check=True,
        )


def mat4_identity():
    return np.eye(4, dtype=np.float32)


def mat4_translate(tx, ty, tz):
    m = np.eye(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def mat4_scale(sx, sy, sz):
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
    return m


def mat4_rot_x(deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def mat4_rot_y(deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def mat4_rot_z(deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def mat4_euler_xyz(rx, ry, rz):
    return mat4_rot_z(rz) @ mat4_rot_y(ry) @ mat4_rot_x(rx)


def mat4_look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye = np.array(eye, dtype=np.float32)
    target = np.array(target, dtype=np.float32)
    up = np.array(up, dtype=np.float32)
    f = target - eye
    f /= np.linalg.norm(f) + 1e-9
    r = np.cross(f, up)
    r /= np.linalg.norm(r) + 1e-9
    u = np.cross(r, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = r
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(r, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def mat4_perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(left, right, bottom, top, near, far):
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


@dataclass
class MaterialSpec:
    name: str
    shader_type: int = 2  # 0=skin, 1=hair, 2=cloth, 3=leather, 4=metal, 5=eye, 6=emissive
    translucent: int = 0
    double_sided: int = 1
    albedo_img: Optional[Image.Image] = None
    normal_img: Optional[Image.Image] = None
    spec_img: Optional[Image.Image] = None
    disp_img: Optional[Image.Image] = None
    base_color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    shadow_tint: Tuple[float, float, float] = (0.45, 0.36, 0.54)
    spec_color: Tuple[float, float, float] = (1.0, 0.96, 0.92)
    rim_color: Tuple[float, float, float] = (0.95, 0.72, 0.58)
    roughness: float = 0.45
    metallic: float = 0.0
    rim_strength: float = 0.36
    normal_strength: float = 0.65
    outline_weight: float = 0.70
    outline_color: Tuple[float, float, float] = (0.10, 0.06, 0.09)
    mat_group: int = 0

    def __post_init__(self):
        # Production texture finishing pass (painterly detail merge, vibrance grade, rebuilt normal maps).
        try:
            import texture_refine as _tr
        except ImportError:
            return
        _tr.refine_material(self)


@dataclass
class MeshPart:
    name: str
    positions: np.ndarray       # (N, 3) float32 in bone-local or bind world space
    uvs: np.ndarray             # (N, 2) float32
    tris: np.ndarray            # (M, 3) int32
    mat_name: str
    bone_indices: np.ndarray    # (N, 4) int32
    bone_weights: np.ndarray    # (N, 4) float32
    vcolors: Optional[np.ndarray] = None  # (N, 3) float32
    ao: Optional[np.ndarray] = None       # (N,) float32
    disp_scale: float = 0.0
    custom_normals: Optional[np.ndarray] = None  # (N, 3) bind-space smooth anime shading normals
    sim_role: str = ""  # "", "skirt", "cloth_tail", "hair_back", "hair_side", "hair_bang", "ribbon"
    sim_grid_shape: Optional[Tuple[int, int]] = None  # (R, C) if grid-structured for smooth cloth drape relaxation
    sim_aux: Optional[np.ndarray] = None  # (N, 4) per-vertex solver data (sleeve: pouch metres, cuff sag metres, side sign, unused)


@dataclass
class Bone:
    name: str
    parent: Optional[str]
    head: Tuple[float, float, float]  # bind-pose world joint pivot
    tail: Tuple[float, float, float]


class Skeleton:
    def __init__(self):
        self.bones: List[Bone] = []
        self.name_to_idx: Dict[str, int] = {}

    def add_bone(self, name: str, parent: Optional[str], head, tail):
        idx = len(self.bones)
        self.bones.append(Bone(name, parent, tuple(head), tuple(tail)))
        self.name_to_idx[name] = idx
        return idx

    def compute_pose_matrices(
        self,
        rotations: Dict[str, Tuple[float, float, float]],
        root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        global_yaw_deg: float = 0.0,
    ) -> Tuple[List[np.ndarray], Dict[str, np.ndarray]]:
        """
        Compute skinning matrices M_skin[i] mapping bind-pose world vertices to posed world space,
        plus current world joint positions for IK / ground pinning.
        """
        world_mats: List[np.ndarray] = [mat4_identity() for _ in self.bones]
        skin_mats: List[np.ndarray] = [mat4_identity() for _ in self.bones]
        joint_pos: Dict[str, np.ndarray] = {}

        root_mat = (
            mat4_translate(*root_offset)
            @ mat4_rot_y(global_yaw_deg)
        )

        for i, b in enumerate(self.bones):
            rot = rotations.get(b.name, (0.0, 0.0, 0.0))
            hx, hy, hz = b.head
            if b.parent is None:
                local = mat4_translate(hx, hy, hz) @ mat4_euler_xyz(*rot)
                world = root_mat @ local
            else:
                pidx = self.name_to_idx[b.parent]
                phx, phy, phz = self.bones[pidx].head
                rel = (hx - phx, hy - phy, hz - phz)
                local = mat4_translate(*rel) @ mat4_euler_xyz(*rot)
                world = world_mats[pidx] @ local
            world_mats[i] = world
            # Bind matrix is pure translation to b.head, so inv_bind is translate(-head)
            skin_mats[i] = world @ mat4_translate(-hx, -hy, -hz)
            # Current world position of head & tail
            hp = world @ np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            joint_pos[b.name] = hp[:3]
            tp_rel = np.array(
                [b.tail[0] - hx, b.tail[1] - hy, b.tail[2] - hz, 1.0], dtype=np.float32
            )
            joint_pos[b.name + "_tail"] = (world @ tp_rel)[:3]
        return skin_mats, joint_pos

    def to_dict(self):
        return {
            "bones": [
                {
                    "index": i,
                    "name": b.name,
                    "parent": b.parent,
                    "head": list(b.head),
                    "tail": list(b.tail),
                }
                for i, b in enumerate(self.bones)
            ]
        }


# ---------- Hi-Poly Organic Mesh Primitives & Lofting Builders ----------

def build_lofted_tube(
    rings: List[Tuple[np.ndarray, float, float, float, float]],
    n_seg: int = 24,
    cap_start: bool = True,
    cap_end: bool = True,
    profile_fn=None,
    twist_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a smooth hi-poly organic tube from rings:
      each ring = (center_xyz, rx, rz, v_coord, front_bias_z)
      profile_fn(theta, ring_idx) -> optional (scale_x, scale_z) sculpting modifier
    Returns (positions, uvs, tris).
    """
    n_rings = len(rings)
    verts = []
    uvs = []
    for ri, (center, rx, rz, v_coord, fbias) in enumerate(rings):
        cx, cy, cz = center
        tw = math.radians(twist_deg * (ri / max(1, n_rings - 1)))
        for si in range(n_seg + 1):
            u = si / n_seg
            th = u * 2.0 * math.pi + tw
            ct, st = math.cos(th), math.sin(th)
            sx, sz = 1.0, 1.0
            if profile_fn is not None:
                sx, sz = profile_fn(th, ri, n_rings)
            x = cx + ct * rx * sx
            z = cz + st * rz * sz + fbias * max(0.0, st)
            verts.append([x, cy, z])
            uvs.append([u, v_coord])

    tris = []
    stride = n_seg + 1
    for ri in range(n_rings - 1):
        for si in range(n_seg):
            a = ri * stride + si
            b = a + 1
            c = (ri + 1) * stride + si
            d = c + 1
            tris.append([a, c, b])
            tris.append([b, c, d])

    if cap_start:
        c0 = rings[0][0]
        idx_c = len(verts)
        verts.append([c0[0], c0[1], c0[2]])
        uvs.append([0.5, rings[0][3]])
        for si in range(n_seg):
            tris.append([idx_c, si, si + 1])

    if cap_end:
        c1 = rings[-1][0]
        idx_c = len(verts)
        verts.append([c1[0], c1[1], c1[2]])
        uvs.append([0.5, rings[-1][3]])
        base = (n_rings - 1) * stride
        for si in range(n_seg):
            tris.append([idx_c, base + si + 1, base + si])

    return (
        np.array(verts, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(tris, dtype=np.int32),
    )


def build_uv_sphere(center, rx, ry, rz, n_u=28, n_v=20, deform_fn=None):
    cx, cy, cz = center
    verts = []
    uvs = []
    for iv in range(n_v + 1):
        v = iv / n_v
        phi = v * math.pi  # 0 top, pi bottom
        sp, cp = math.sin(phi), math.cos(phi)
        for iu in range(n_u + 1):
            u = iu / n_u
            th = (u - 0.5) * 2.0 * math.pi  # u=0.5 -> front (+Z)
            st, ct = math.sin(th), math.cos(th)
            x = sp * st * rx
            y = cp * ry
            z = sp * ct * rz
            if deform_fn is not None:
                x, y, z = deform_fn(x, y, z, u, v)
            verts.append([cx + x, cy + y, cz + z])
            uvs.append([u, 1.0 - v])

    tris = []
    stride = n_u + 1
    for iv in range(n_v):
        for iu in range(n_u):
            a = iv * stride + iu
            b = a + 1
            c = (iv + 1) * stride + iu
            d = c + 1
            tris.append([a, b, c])
            tris.append([b, d, c])
    return (
        np.array(verts, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(tris, dtype=np.int32),
    )


def build_ribbon_strand(
    pts: List[Tuple[float, float, float]],
    widths: List[float],
    thicknesses: Optional[List[float]] = None,
    normal_dir=(0.0, 0.0, 1.0),
    n_cross: int = 4,
    smooth: bool = True,
):
    """
    Build a sculpted 3D hair lock / cloth ribbon / flowing banner along a 3D spine curve.
    Creates a smooth diamond/elliptical cross-section that tapers naturally to sharp anime tips!
    """
    pts_arr = np.array(pts, dtype=np.float32)
    n_p = len(pts_arr)
    if thicknesses is None:
        thicknesses = [w * 0.42 for w in widths]
    if smooth and n_p >= 3:
        # v9 base fix: author-time control polylines (3-6 points) used to be meshed 1:1, so any cloth/hair
        # solver bend became a hard crease ("bent paper" tassels, faceted locks). Resample the spine with a
        # centripetal-ish Catmull-Rom spline and smooth-step interpolate width/thickness along it.
        sub = 5 if n_p <= 4 else (4 if n_p <= 6 else 2)
        n_new = (n_p - 1) * sub + 1
        ext = np.vstack([2 * pts_arr[0] - pts_arr[1], pts_arr, 2 * pts_arr[-1] - pts_arr[-2]])
        out = []
        for i in range(n_p - 1):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            for k in range(sub):
                t = k / float(sub)
                t2, t3 = t * t, t * t * t
                out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
        out.append(pts_arr[-1])
        pts_arr = np.asarray(out, dtype=np.float32)
        src_t = np.linspace(0.0, 1.0, n_p)
        dst_t = np.linspace(0.0, 1.0, n_new)
        def _rs(arr):
            arr = np.asarray(arr, dtype=np.float32)
            idx = np.clip(np.searchsorted(src_t, dst_t, side="right") - 1, 0, n_p - 2)
            f = (dst_t - src_t[idx]) * (n_p - 1)
            f = f * f * (3.0 - 2.0 * f)
            return (arr[idx] * (1.0 - f) + arr[idx + 1] * f).tolist()
        widths = _rs(widths)
        thicknesses = _rs(thicknesses)
        n_p = n_new
    nd = np.array(normal_dir, dtype=np.float32)
    nd /= np.linalg.norm(nd) + 1e-9

    verts = []
    uvs = []
    for i in range(n_p):
        if i == 0:
            tang = pts_arr[1] - pts_arr[0]
        elif i == n_p - 1:
            tang = pts_arr[-1] - pts_arr[-2]
        else:
            tang = pts_arr[i + 1] - pts_arr[i - 1]
        tang = tang / (np.linalg.norm(tang) + 1e-9)
        side = np.cross(nd, tang)
        if np.linalg.norm(side) < 1e-4:
            side = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float32), tang)
        side /= np.linalg.norm(side) + 1e-9
        up = np.cross(tang, side)
        up /= np.linalg.norm(up) + 1e-9

        v_coord = i / max(1, n_p - 1)
        w = widths[i]
        thk = thicknesses[i]
        for ci in range(n_cross + 1):
            u = ci / n_cross
            ang = u * 2.0 * math.pi
            p = pts_arr[i] + side * (math.cos(ang) * w) + up * (math.sin(ang) * thk)
            verts.append(p)
            uvs.append([u, 1.0 - v_coord])

    tris = []
    stride = n_cross + 1
    for i in range(n_p - 1):
        for ci in range(n_cross):
            a = i * stride + ci
            b = a + 1
            c = (i + 1) * stride + ci
            d = c + 1
            tris.append([a, b, c])
            tris.append([b, d, c])
    return (
        np.array(verts, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(tris, dtype=np.int32),
    )


def build_extruded_blade(
    outline_2d: List[Tuple[float, float]],
    spine_offset_z: float = 0.0,
    max_half_thick: float = 0.012,
    edge_bevel_idx: Optional[List[int]] = None,
):
    """
    Build a razor-sharp bevelled 3D weapon blade from a 2D silhouette polygon in XY plane.
    Center spine is thicker, edges taper cleanly to razor sharpness so specular gleams pop!
    """
    pts = np.array(outline_2d, dtype=np.float32)
    n = len(pts)
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    minx, maxx = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    miny, maxy = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    dx = max(1e-5, maxx - minx)
    dy = max(1e-5, maxy - miny)

    # Outer edge ring (z=0), inner front spine ring, inner back spine ring
    verts = []
    uvs = []
    # 0..n-1: outer razor edge
    for x, y in pts:
        verts.append([x, y, spine_offset_z])
        uvs.append([(x - minx) / dx, (y - miny) / dy])
    # n..2n-1: front ridge
    for x, y in pts:
        rx = cx + (x - cx) * 0.45
        ry = cy + (y - cy) * 0.45
        verts.append([rx, ry, spine_offset_z + max_half_thick])
        uvs.append([(rx - minx) / dx, (ry - miny) / dy])
    # 2n..3n-1: back ridge
    for x, y in pts:
        rx = cx + (x - cx) * 0.45
        ry = cy + (y - cy) * 0.45
        verts.append([rx, ry, spine_offset_z - max_half_thick])
        uvs.append([(rx - minx) / dx, (ry - miny) / dy])
    # 3n: front center, 3n+1: back center
    verts.append([cx, cy, spine_offset_z + max_half_thick * 1.15])
    uvs.append([(cx - minx) / dx, (cy - miny) / dy])
    verts.append([cx, cy, spine_offset_z - max_half_thick * 1.15])
    uvs.append([(cx - minx) / dx, (cy - miny) / dy])

    tris = []
    fc, bc = 3 * n, 3 * n + 1
    for i in range(n):
        j = (i + 1) % n
        # Front bevel
        tris.append([i, j, n + i])
        tris.append([j, n + j, n + i])
        tris.append([n + i, n + j, fc])
        # Back bevel
        tris.append([j, i, 2 * n + i])
        tris.append([2 * n + i, 2 * n + j, j])
        tris.append([2 * n + j, 2 * n + i, bc])

    return (
        np.array(verts, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(tris, dtype=np.int32),
    )


def build_box(center, size):
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    faces = [
        # +Z
        ([cx-hx, cy-hy, cz+hz], [cx+hx, cy-hy, cz+hz], [cx+hx, cy+hy, cz+hz], [cx-hx, cy+hy, cz+hz]),
        # -Z
        ([cx+hx, cy-hy, cz-hz], [cx-hx, cy-hy, cz-hz], [cx-hx, cy+hy, cz-hz], [cx+hx, cy+hy, cz-hz]),
        # +X
        ([cx+hx, cy-hy, cz+hz], [cx+hx, cy-hy, cz-hz], [cx+hx, cy+hy, cz-hz], [cx+hx, cy+hy, cz+hz]),
        # -X
        ([cx-hx, cy-hy, cz-hz], [cx-hx, cy-hy, cz+hz], [cx-hx, cy+hy, cz+hz], [cx-hx, cy+hy, cz-hz]),
        # +Y
        ([cx-hx, cy+hy, cz+hz], [cx+hx, cy+hy, cz+hz], [cx+hx, cy+hy, cz-hz], [cx-hx, cy+hy, cz-hz]),
        # -Y
        ([cx-hx, cy-hy, cz-hz], [cx+hx, cy-hy, cz-hz], [cx+hx, cy-hy, cz+hz], [cx-hx, cy-hy, cz+hz]),
    ]
    verts, uvs, tris = [], [], []
    for f in faces:
        base = len(verts)
        verts.extend(f)
        uvs.extend([[0, 0], [1, 0], [1, 1], [0, 1]])
        tris.append([base, base + 1, base + 2])
        tris.append([base, base + 2, base + 3])
    return (
        np.array(verts, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(tris, dtype=np.int32),
    )


def compute_normals_and_tangents(pos: np.ndarray, uvs: np.ndarray, tris: np.ndarray):
    n_v = len(pos)
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    fn = np.cross(e1, e2)

    normals = np.zeros((n_v, 3), dtype=np.float32)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(nlen > 1e-8, normals / np.maximum(nlen, 1e-8), np.array([0, 1, 0], dtype=np.float32))

    # Tangents from UV gradients
    uv0 = uvs[tris[:, 0]]
    uv1 = uvs[tris[:, 1]]
    uv2 = uvs[tris[:, 2]]
    du1 = uv1[:, 0] - uv0[:, 0]
    dv1 = uv1[:, 1] - uv0[:, 1]
    du2 = uv2[:, 0] - uv0[:, 0]
    dv2 = uv2[:, 1] - uv0[:, 1]
    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-7, 1.0 / np.where(np.abs(det) > 1e-7, det, 1.0), 0.0)
    ft = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]

    tangents = np.zeros((n_v, 3), dtype=np.float32)
    np.add.at(tangents, tris[:, 0], ft)
    np.add.at(tangents, tris[:, 1], ft)
    np.add.at(tangents, tris[:, 2], ft)
    tlen = np.linalg.norm(tangents, axis=1, keepdims=True)
    fallback = np.cross(normals, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    flen = np.linalg.norm(fallback, axis=1, keepdims=True)
    fallback = np.where(flen > 1e-4, fallback / np.maximum(flen, 1e-4), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    tangents = np.where(tlen > 1e-6, tangents / np.maximum(tlen, 1e-6), fallback)
    return normals.astype(np.float32), tangents.astype(np.float32)


def height_to_normal_map(height_arr: np.ndarray, strength: float = 2.5) -> Image.Image:
    """Convert float32 heightfield [0..1] into tangent-space RGB normal map."""
    h = height_arr.astype(np.float32)
    gy, gx = np.gradient(h)
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(h)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([
        np.clip((nx / norm) * 0.5 + 0.5, 0, 1),
        np.clip((ny / norm) * 0.5 + 0.5, 0, 1),
        np.clip((nz / norm) * 0.5 + 0.5, 0, 1),
    ], axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB")


def make_fabric_maps(w: int, h: int, fold_freq: float = 8.0, weave_amp: float = 0.08, seed: int = 0):
    """Generate procedural cloth fold displacement + tangent-space normal + roughness maps."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    folds = (
        0.50
        + 0.24 * np.sin(u * fold_freq * 2 * np.pi + 0.8 * np.sin(v * 2 * np.pi))
        + 0.14 * np.sin(u * fold_freq * 4 * np.pi - v * 3 * np.pi)
        + weave_amp * np.sin(u * 120 * np.pi) * np.sin(v * 120 * np.pi)
        + 0.02 * rng.normal(size=(h, w)).astype(np.float32)
    )
    folds = np.clip(folds, 0.0, 1.0)
    disp_img = Image.fromarray((folds * 255).astype(np.uint8), "L")
    norm_img = height_to_normal_map(folds, strength=3.6)
    return disp_img, norm_img


def make_hair_normal_map(w: int, h: int, strands: int = 48):
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    hfield = (
        0.5
        + 0.25 * np.sin(u * strands * 2 * np.pi + 0.4 * np.sin(v * 4 * np.pi))
        + 0.15 * np.sin(u * strands * 4 * np.pi)
        + 0.08 * np.cos(v * 6 * np.pi)
    )
    hfield = np.clip(hfield, 0, 1)
    disp_img = Image.fromarray((hfield * 255).astype(np.uint8), "L")
    norm_img = height_to_normal_map(hfield, strength=4.2)
    return disp_img, norm_img


def make_leather_maps(w: int, h: int, seam_cols: int = 6):
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    # Vertical corset/boot seams + fine pebble grain
    seam = np.abs(np.sin(u * seam_cols * np.pi))
    hfield = 0.5 + 0.22 * (seam ** 0.35) + 0.04 * np.sin(u * 90 * np.pi) * np.cos(v * 90 * np.pi)
    hfield = np.clip(hfield, 0, 1)
    disp_img = Image.fromarray((hfield * 255).astype(np.uint8), "L")
    norm_img = height_to_normal_map(hfield, strength=3.2)
    return disp_img, norm_img



def _push_out_tapered_capsule(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    r_a: float,
    r_b: float,
    flex: np.ndarray,
    bias_dir: Optional[np.ndarray] = None,
    bias_weight: float = 0.0,
) -> np.ndarray:
    """Vectorized smooth push-out of vertices from a tapered anatomical capsule A->B."""
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-8:
        t = np.zeros((len(pts),), dtype=np.float32)
        closest = np.broadcast_to(a[None, :], pts.shape)
    else:
        t = np.clip(np.sum((pts - a[None, :]) * ab[None, :], axis=1) / ab2, 0.0, 1.0)
        closest = a[None, :] + t[:, None] * ab[None, :]
    diff = pts - closest
    dist = np.linalg.norm(diff, axis=1)
    rad = r_a * (1.0 - t) + r_b * t
    pen = rad - dist
    mask = (pen > 0.0) & (flex > 1e-4)
    if not np.any(mask):
        return pts
    out = pts.copy()
    d_safe = np.maximum(dist[mask], 1e-5)
    n_dir = diff[mask] / d_safe[:, None]
    if bias_dir is not None and bias_weight > 0.0:
        bd = bias_dir[None, :]
        # Blend outward direction gently toward bias_dir when colliding deeply
        n_dir = n_dir + bd * bias_weight
        n_dir /= np.maximum(np.linalg.norm(n_dir, axis=1, keepdims=True), 1e-6)
    out[mask] = pts[mask] + n_dir * (pen[mask] * flex[mask])[:, None]
    return out


def _relax_cloth_grid(pts: np.ndarray, grid_shape: Tuple[int, int], iters: int = 2, alpha: float = 0.35, wrap_c: bool = True) -> np.ndarray:
    """Smooth tangential cloth relaxation along (R, C) mesh grid while keeping waistband/root row 0 pinned."""
    R, C = grid_shape
    if len(pts) != R * C or R < 3 or C < 3:
        return pts
    g = pts.reshape(R, C, 3).copy()
    for _ in range(iters):
        gn = g.copy()
        if wrap_c:
            left = np.roll(g[:, :-1, :], 1, axis=1)
            right = np.roll(g[:, :-1, :], -1, axis=1)
            horiz = 0.5 * (left + right)
            vert = 0.5 * (g[:-2, :-1, :] + g[2:, :-1, :])
            gn[1:-1, :-1, :] = (1.0 - alpha) * g[1:-1, :-1, :] + alpha * (0.62 * horiz[1:-1] + 0.38 * vert)
            gn[-1, :-1, :] = (1.0 - alpha * 0.65) * g[-1, :-1, :] + (alpha * 0.65) * horiz[-1]
            gn[:, -1, :] = gn[:, 0, :]
        else:
            if C >= 3:
                gn[1:-1, 1:-1, :] = (1.0 - alpha) * g[1:-1, 1:-1, :] + alpha * (
                    0.30 * (g[:-2, 1:-1, :] + g[2:, 1:-1, :]) + 0.20 * (g[1:-1, :-2, :] + g[1:-1, 2:, :])
                )
                # Also smooth side edges vertically
                gn[1:-1, 0, :] = (1.0 - alpha * 0.5) * g[1:-1, 0, :] + (alpha * 0.5) * 0.5 * (g[:-2, 0, :] + g[2:, 0, :])
                gn[1:-1, -1, :] = (1.0 - alpha * 0.5) * g[1:-1, -1, :] + (alpha * 0.5) * 0.5 * (g[:-2, -1, :] + g[2:, -1, :])
        g = gn
    return g.reshape(-1, 3)


def _enforce_pbd_vertical_lengths(pts: np.ndarray, ref_pts: np.ndarray, grid_shape: Tuple[int, int], stiffness: float = 0.65) -> np.ndarray:
    """Position-Based Dynamics vertical rest-length preservation from pinned root row 0 down to free hem/tip."""
    R, C = grid_shape
    if len(pts) != R * C or R < 3:
        return pts
    g = pts.reshape(R, C, 3).copy()
    ref = ref_pts.reshape(R, C, 3)
    rest_lens = np.linalg.norm(ref[1:] - ref[:-1], axis=2)  # (R-1, C)
    for r in range(1, R):
        d = g[r] - g[r - 1]
        cur_len = np.linalg.norm(d, axis=1)
        safe = np.maximum(cur_len, 1e-6)
        target_len = rest_lens[r - 1]
        # Only pull back excessive stretching or severe compression
        ratio = target_len / safe
        blended_len = cur_len * (1.0 - stiffness) + target_len * stiffness
        g[r] = g[r - 1] + d * (blended_len / safe)[:, None]
    return g.reshape(-1, 3)


def _solve_sleeve(posed, uvs, grid_shape, joint_pos, skin_mats, skel, mv, aux):
    """Gravity-aware furisode sleeve (v8).

    The sleeve is authored as a plain flared tube around the arm. A world-space pouch is added here: the lower side of every ring
    (measured against WORLD down, not bone-local down) sags by `pouch` metres and the cuff hangs `cuff` metres, so the fabric always
    drapes under gravity whatever the arm does (raised swing, guard, knockdown). Previously the pouch was baked in bone-local space and
    rotated with the arm into a giant bowl/umbrella whenever the arm left its bind direction.
    """
    pouch, cuff, side = aux[:, 0], aux[:, 1], float(aux[0, 2])
    sn = "r" if side < 0 else "l"
    ua, fa, hd = joint_pos[f"upper_arm_{sn}"], joint_pos[f"forearm_{sn}"], joint_pos[f"hand_{sn}"]
    uu = np.clip(uvs[:, 0], 0.0, 1.0)
    f1 = np.clip(uu / 0.55, 0.0, 1.0)[:, None]
    f2 = np.clip((uu - 0.55) / 0.45, 0.0, 1.0)[:, None]
    centre = np.where((uu < 0.55)[:, None], ua[None, :] * (1 - f1) + fa[None, :] * f1, fa[None, :] * (1 - f2) + hd[None, :] * f2)
    rv = posed - centre
    rl = np.maximum(np.linalg.norm(rv, axis=1, keepdims=True), 1e-5)
    down = np.array([0.0, -1.0, 0.0], np.float32)
    w = np.clip(np.sum(rv / rl * down[None, :], axis=1), 0.0, 1.0) ** 1.1
    arm_axis = hd - ua
    arm_axis = arm_axis / max(float(np.linalg.norm(arm_axis)), 1e-5)
    hang = float(np.clip(1.0 - abs(float(np.dot(arm_axis, down))) * 0.55, 0.45, 1.0))   # vertical arm: sleeve hangs along the arm
    pts = posed + down[None, :] * (pouch * w * hang + cuff * (0.55 + 0.45 * w))[:, None]
    # inertia: trailing drag of the hem when the fighter moves
    pts = pts + mv[None, :] * (0.07 * (uu ** 2.0) * w)[:, None]
    # keep the cloth outside torso / pelvis / thigh volumes (no sleeve-in-body clipping in guard / crouch)
    flex = np.clip(uu * 3.0, 0.0, 1.0).astype(np.float32)
    pel, sp, ch = joint_pos["pelvis"], joint_pos["spine_lower"], joint_pos["chest"]
    ch_fwd = skin_mats[skel.name_to_idx["chest"]][:3, :3] @ np.array([0.0, 0.0, 1.0], np.float32)
    caps = [
        (pel, sp, 0.150, 0.138), (sp, ch, 0.140, 0.134),
        (joint_pos["thigh_r"], joint_pos["shin_r"], 0.088, 0.062), (joint_pos["thigh_l"], joint_pos["shin_l"], 0.088, 0.062),
    ]
    for _ in range(2):
        for a, b, ra, rb in caps:
            pts = _push_out_tapered_capsule(pts, a, b, ra, rb, flex)
        if grid_shape is not None:
            pts = posed + _relax_cloth_grid(pts - posed, grid_shape, iters=2, alpha=0.30, wrap_c=True)
    pts[:, 1] = np.maximum(pts[:, 1], 0.012)
    return pts


def _solve_cloth_hair_collisions(
    posed: np.ndarray,
    uvs: np.ndarray,
    sim_role: str,
    sim_grid_shape: Optional[Tuple[int, int]],
    joint_pos: Dict[str, np.ndarray],
    skin_mats: List[np.ndarray],
    skel: "Skeleton",
    motion_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    sim_aux: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Production PBD Gravity-Drape + Velocity-Ripple + Anatomical Capsule Collision Solver
    for skirts, tattered satin trains, swallowtail coattails, silk ribbons, and anime hair.
    Guarantees organic gravity-respecting drapery and ZERO thigh/arm/chest clipping in all poses!
    """
    if not sim_role:
        return posed
    pts = posed.copy()
    ref_len_pts = posed.copy()
    mv = np.asarray(motion_vec, dtype=np.float32)
    mv_speed = float(np.linalg.norm(mv))

    def bone_dir(bname: str, local_v):
        idx = skel.name_to_idx.get(bname, 0)
        R = skin_mats[idx][:3, :3]
        v = R @ np.asarray(local_v, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else np.asarray(local_v, dtype=np.float32)

    if sim_role == "sleeve" and sim_aux is not None:
        return _solve_sleeve(posed, uvs, sim_grid_shape, joint_pos, skin_mats, skel, mv, sim_aux)

    if sim_role in ("skirt", "cloth_tail"):
        v_param = np.clip(uvs[:, 1], 0.0, 1.0)
        u_param = uvs[:, 0]
        flex = np.clip((v_param - 0.05) / 0.18, 0.0, 1.0)
        flex = flex * flex * (3.0 - 2.0 * flex)

        # 1. Natural world-gravity drape when pelvis pitches/tilts (prevents stiff cardboard tilting!)
        pel_up = bone_dir("pelvis", (0.0, 1.0, 0.0))
        grav_err = np.array([0.0, -1.0, 0.0], dtype=np.float32) + pel_up  # horizontal pull toward world down
        grav_amp = 0.085 if sim_role == "cloth_tail" else 0.036
        pts += grav_err[None, :] * (grav_amp * (v_param ** 1.55))[:, None]

        # 2. Velocity-driven aerodynamic drag + subtle silky hem flutter ripple
        if mv_speed > 1e-4:
            drag_amp = 0.095 if sim_role == "cloth_tail" else 0.038
            pts += mv[None, :] * (drag_amp * (v_param ** 1.55))[:, None]
            # Silk flutter wave perpendicular to motion along hem
            flutter_amp = min(0.014, mv_speed * 0.032) if sim_role == "cloth_tail" else min(0.006, mv_speed * 0.015)
            wave = np.sin(u_param * 12.566 + v_param * 5.2 + mv[0] * 14.0) * (v_param ** 1.7) * flutter_amp
            pel_fwd = bone_dir("pelvis", (0.0, 0.0, 1.0))
            pts += pel_fwd[None, :] * wave[:, None]

        # 3. Tightly fitted anatomical lower-body capsules + forearms
        pel = joint_pos["pelvis"]
        th_r, sh_r, ft_r = joint_pos["thigh_r"], joint_pos["shin_r"], joint_pos["foot_r"]
        th_l, sh_l, ft_l = joint_pos["thigh_l"], joint_pos["shin_l"], joint_pos["foot_l"]
        pel_fwd = bone_dir("pelvis", (0.0, 0.0, 1.0))
        pel_back = -pel_fwd
        margin = 0.020 if sim_role == "cloth_tail" else 0.017

        th_r_top = th_r * 0.92 + sh_r * 0.08
        th_l_top = th_l * 0.92 + sh_l * 0.08
        caps = [
            (pel + pel_back * 0.014, pel + pel_back * 0.014, 0.114 + margin, 0.114 + margin),
            (th_r_top, sh_r, 0.072 + margin, 0.052 + margin),
            (th_l_top, sh_l, 0.072 + margin, 0.052 + margin),
            (sh_r, ft_r, 0.050 + margin, 0.035 + margin),
            (sh_l, ft_l, 0.050 + margin, 0.035 + margin),
        ]
        # 2-stage PBD projection + cloth smoothing + rest-length preservation
        for it in range(2):
            for a, b, ra, rb in caps:
                pts = _push_out_tapered_capsule(
                    pts, a, b, ra, rb, flex,
                    bias_dir=pel_back if sim_role == "cloth_tail" else np.array([0.0, 0.25, 0.0], np.float32),
                    bias_weight=0.42 if sim_role == "cloth_tail" else 0.14,
                )
            if sim_grid_shape is not None:
                # Detail-preserving: only the SIMULATED displacement is smoothed, so authored pleats/folds/hem lips survive
                pts = ref_len_pts + _relax_cloth_grid(pts - ref_len_pts, sim_grid_shape, iters=2, alpha=0.26, wrap_c=(sim_role == "skirt"))
                pts = _enforce_pbd_vertical_lengths(pts, ref_len_pts, sim_grid_shape, stiffness=0.55)
        # Strict final non-penetration pass + ground clearance (never clips below y=0.012!)
        for a, b, ra, rb in caps:
            pts = _push_out_tapered_capsule(
                pts, a, b, ra, rb, flex,
                bias_dir=pel_back if sim_role == "cloth_tail" else None,
                bias_weight=0.38 if sim_role == "cloth_tail" else 0.0,
            )
        pts[:, 1] = np.maximum(pts[:, 1], 0.012)
        return pts

    if sim_role in ("hair_back", "hair_side", "hair_bang", "ribbon"):
        v_param = np.clip(uvs[:, 1], 0.0, 1.0)
        u_param = uvs[:, 0]
        if sim_role == "hair_bang":
            flex = np.clip((v_param - 0.10) / 0.30, 0.0, 1.0)
            hd0 = joint_pos["head"]
            hd1 = joint_pos["head_tail"]
            hd_c = hd0 * 0.50 + hd1 * 0.50
            hd_fwd = bone_dir("head", (0.0, 0.0, 1.0))
            if mv_speed > 1e-4:
                pts += mv[None, :] * (0.014 * (v_param ** 1.8))[:, None]
            pts = _push_out_tapered_capsule(pts, hd_c, hd_c, 0.094, 0.094, flex, bias_dir=hd_fwd, bias_weight=0.35)
            return pts

        flex = np.clip((v_param - 0.12) / 0.26, 0.0, 1.0)
        flex = flex * flex * (3.0 - 2.0 * flex)

        # World-gravity vertical hang for long hair/ribbons so strands stay silky & natural when head tilts!
        hd_up = bone_dir("head", (0.0, 1.0, 0.0))
        grav_pull = np.array([0.0, -1.0, 0.0], dtype=np.float32) + hd_up
        g_amp = 0.070 if sim_role == "hair_back" else (0.042 if sim_role == "ribbon" else 0.028)
        pts += grav_pull[None, :] * (g_amp * (v_param ** 1.65))[:, None]

        # Dynamic motion trail + graceful silky tip sweep
        if mv_speed > 1e-4:
            drag_amp = 0.115 if sim_role == "hair_back" else (0.062 if sim_role == "ribbon" else 0.036)
            pts += mv[None, :] * (drag_amp * (v_param ** 1.55))[:, None]
            ch_right = bone_dir("chest", (1.0, 0.0, 0.0))
            ripple = np.sin(v_param * 4.8 + u_param * 6.283 + mv[0] * 11.0) * min(0.012, mv_speed * 0.025) * (v_param ** 1.6)
            pts += ch_right[None, :] * ripple[:, None]

        hd0, hd1 = joint_pos["head"], joint_pos["head_tail"]
        nk = joint_pos["neck"]
        ch = joint_pos["chest"]
        sp = joint_pos["spine_lower"]
        pel = joint_pos["pelvis"]
        sh_r, ua_r, fa_r = joint_pos["shoulder_r"], joint_pos["upper_arm_r"], joint_pos["forearm_r"]
        sh_l, ua_l, fa_l = joint_pos["shoulder_l"], joint_pos["upper_arm_l"], joint_pos["forearm_l"]

        ch_fwd = bone_dir("chest", (0.0, 0.0, 1.0))
        ch_back = -ch_fwd
        hd_c = hd0 * 0.48 + hd1 * 0.52
        bust_c = (sp * 0.40 + ch * 0.60) + ch_fwd * 0.050

        if sim_role == "hair_back":
            caps = [
                (hd_c + ch_fwd * 0.015, hd_c + ch_fwd * 0.015, 0.102, 0.102),
                (nk, hd0, 0.054, 0.056),
                (pel, sp, 0.132, 0.126),
                (sp, ch, 0.128, 0.122),
                (bust_c, bust_c, 0.122, 0.122),
                (sh_r, ua_r, 0.066, 0.058),
                (sh_l, ua_l, 0.066, 0.058),
                (ua_r, fa_r, 0.052, 0.045),
                (ua_l, fa_l, 0.052, 0.045),
            ]
            for _ in range(3):
                for a, b, ra, rb in caps:
                    pts = _push_out_tapered_capsule(pts, a, b, ra, rb, flex, bias_dir=ch_back, bias_weight=0.46)
                if sim_grid_shape is not None:
                    pts = _enforce_pbd_vertical_lengths(pts, ref_len_pts, sim_grid_shape, stiffness=0.60)
        elif sim_role == "hair_side":
            caps = [
                (hd_c, hd_c, 0.094, 0.094),
                (nk, hd0, 0.046, 0.048),
                (bust_c, bust_c, 0.114, 0.114),
                (sp, ch, 0.114, 0.110),
                (sh_r, ua_r, 0.056, 0.050),
                (sh_l, ua_l, 0.056, 0.050),
            ]
            for _ in range(2):
                for a, b, ra, rb in caps:
                    pts = _push_out_tapered_capsule(pts, a, b, ra, rb, flex, bias_dir=ch_fwd, bias_weight=0.14)
        else:  # ribbon
            caps = [
                (sp, ch, 0.116, 0.110),
                (bust_c, bust_c, 0.114, 0.114),
            ]
            for a, b, ra, rb in caps:
                pts = _push_out_tapered_capsule(pts, a, b, ra, rb, flex, bias_dir=ch_fwd, bias_weight=0.28)
        pts[:, 1] = np.maximum(pts[:, 1], 0.02)
        return pts

    return posed


# ---------- Vectorized Dual-Quaternion Skinning (Zero Joint Pinching!) ----------

def _rotmat_to_quat_batch(R: np.ndarray) -> np.ndarray:
    """Convert (B, 3, 3) proper rotation matrices to unit quaternions (B, 4) as (w, x, y, z)."""
    B = R.shape[0]
    q = np.zeros((B, 4), dtype=np.float32)
    for i in range(B):
        m = R[i]
        tr = float(m[0, 0] + m[1, 1] + m[2, 2])
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            q[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1.0 + float(m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
            q[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1.0 + float(m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
            q[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + float(m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
            q[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        n = float(np.linalg.norm(q[i]))
        if n > 1e-8:
            q[i] /= n
    return q


def _mats_to_dual_quats(skin_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert (B, 4, 4) rigid skin matrices to real qr (B, 4) and dual qd (B, 4) quaternions."""
    qr = _rotmat_to_quat_batch(skin_arr[:, :3, :3])
    t = skin_arr[:, :3, 3]  # (B, 3)
    w, x, y, z = qr[:, 0], qr[:, 1], qr[:, 2], qr[:, 3]
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    qd = np.empty_like(qr)
    qd[:, 0] = -0.5 * (tx * x + ty * y + tz * z)
    qd[:, 1] =  0.5 * (tx * w + ty * z - tz * y)
    qd[:, 2] =  0.5 * (-tx * z + ty * w + tz * x)
    qd[:, 3] =  0.5 * (tx * y - ty * x + tz * w)
    return qr, qd


def _skin_positions_dqs(
    p0: np.ndarray,
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
    qr_all: np.ndarray,
    qd_all: np.ndarray,
    skin_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Volume-preserving Dual-Quaternion Skinning for (N, 3) vertices.
    Returns (posed_positions, blended_unit_quaternions) for exact custom-normal rotation too!
    """
    n_v = len(p0)
    # Fast exact path for rigid single-bone parts (weapons, rigid hairpins, etc.)
    if np.all(bone_weights[:, 1] <= 1e-6) and np.all(bone_weights[:, 2] <= 1e-6) and np.all(bone_weights[:, 3] <= 1e-6):
        b0 = bone_indices[:, 0]
        p_hom = np.concatenate([p0, np.ones((n_v, 1), dtype=np.float32)], axis=1)
        posed = np.einsum("nij,nj->ni", skin_arr[b0], p_hom)[:, :3].astype(np.float32)
        return posed, qr_all[b0]

    b0 = bone_indices[:, 0]
    q0 = qr_all[b0]  # reference hemisphere quaternion per vertex
    br = np.zeros((n_v, 4), dtype=np.float32)
    bd = np.zeros((n_v, 4), dtype=np.float32)
    for k in range(4):
        w = bone_weights[:, k]
        if np.max(w) <= 1e-6:
            continue
        bk = bone_indices[:, k]
        qk = qr_all[bk]
        dk = qd_all[bk]
        # Enforce antipodal sign consistency so quaternions take shortest arc!
        sign = np.where(np.sum(q0 * qk, axis=1) < 0.0, -1.0, 1.0).astype(np.float32)
        ws = (w * sign)[:, None]
        br += qk * ws
        bd += dk * ws

    norm = np.linalg.norm(br, axis=1, keepdims=True)
    inv_n = 1.0 / np.maximum(norm, 1e-7)
    qr = br * inv_n
    qd = bd * inv_n

    # Extract rotation + translation from normalized dual quaternion
    qw = qr[:, 0:1]
    qv = qr[:, 1:4]
    dw = qd[:, 0:1]
    dv = qd[:, 1:4]

    # Rotate p0: p' = p + 2 * cross(qv, cross(qv, p) + qw * p)
    c1 = np.cross(qv, p0) + qw * p0
    p_rot = p0 + 2.0 * np.cross(qv, c1)
    # Translation: t = 2 * (qw * dv - dw * qv + cross(qv, dv))
    trans = 2.0 * (qw * dv - dw * qv + np.cross(qv, dv))
    return (p_rot + trans).astype(np.float32), qr.astype(np.float32)


def _rotate_vecs_quat(vecs: np.ndarray, qr: np.ndarray) -> np.ndarray:
    qw = qr[:, 0:1]
    qv = qr[:, 1:4]
    c1 = np.cross(qv, vecs) + qw * vecs
    out = vecs + 2.0 * np.cross(qv, c1)
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(n, 1e-7)).astype(np.float32)


# ---------- Character / Scene Asset Container ----------

class RiggedCharacter3D:
    def __init__(self, char_id: str, display_name: str, skeleton: Skeleton):
        self.char_id = char_id
        self.display_name = display_name
        self.skeleton = skeleton
        self.materials: Dict[str, MaterialSpec] = {}
        self.parts: List[MeshPart] = []

    def add_material(self, mat: MaterialSpec):
        self.materials[mat.name] = mat

    def add_part(self, part: MeshPart):
        self.parts.append(part)

    def _apply_displacement(self, pos: np.ndarray, normals: np.ndarray, uvs: np.ndarray, mat: MaterialSpec, scale: float):
        if mat.disp_img is None or scale <= 1e-6:
            return pos
        arr = np.asarray(mat.disp_img.convert("L"), dtype=np.float32) / 255.0
        dh, dw = arr.shape
        u = np.mod(uvs[:, 0], 1.0) * (dw - 1)
        v = (1.0 - np.mod(uvs[:, 1], 1.0)) * (dh - 1)
        xi = np.clip(u.astype(np.int32), 0, dw - 1)
        yi = np.clip(v.astype(np.int32), 0, dh - 1)
        disp = (arr[yi, xi] - 0.5) * scale
        return pos + normals * disp[:, None]

    def build_posed_geometry(
        self,
        rotations: Dict[str, Tuple[float, float, float]],
        root_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        global_yaw_deg: float = 0.0,
        mat_overrides: Optional[Dict[str, MaterialSpec]] = None,
        motion_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        skin_mats, joint_pos = self.skeleton.compute_pose_matrices(
            rotations, root_offset=root_offset, global_yaw_deg=global_yaw_deg
        )
        skin_arr = np.stack(skin_mats, axis=0)  # (B, 4, 4)
        qr_all, qd_all = _mats_to_dual_quats(skin_arr)

        all_pos, all_norm, all_tang, all_uv, all_vcol, all_ao = [], [], [], [], [], []
        all_tris, all_tri_mats = [], []

        mat_names = list(self.materials.keys())
        mat_to_idx = {n: i for i, n in enumerate(mat_names)}
        v_offset = 0

        for part in self.parts:
            p0 = part.positions
            n_v = len(p0)

            # Volume-preserving Dual-Quaternion Skinning (ZERO shoulder/elbow/knee candy-wrapper collapse!)
            posed, v_quats = _skin_positions_dqs(
                p0, part.bone_indices, part.bone_weights, qr_all, qd_all, skin_arr
            )

            if part.sim_role:
                posed = _solve_cloth_hair_collisions(
                    posed, part.uvs, part.sim_role, part.sim_grid_shape,
                    joint_pos, skin_mats, self.skeleton, motion_vec=motion_vec, sim_aux=part.sim_aux,
                )

            normals, tangents = compute_normals_and_tangents(posed, part.uvs, part.tris)
            mat = (mat_overrides or {}).get(part.mat_name, self.materials[part.mat_name])
            if part.disp_scale > 0 and mat.disp_img is not None:
                posed = self._apply_displacement(posed, normals, part.uvs, mat, part.disp_scale)
                normals, tangents = compute_normals_and_tangents(posed, part.uvs, part.tris)
            if part.custom_normals is not None:
                normals = _rotate_vecs_quat(part.custom_normals, v_quats)

            vcol = part.vcolors if part.vcolors is not None else np.ones((n_v, 3), dtype=np.float32)
            ao = part.ao if part.ao is not None else np.ones((n_v,), dtype=np.float32)

            all_pos.append(posed)
            all_norm.append(normals)
            all_tang.append(tangents)
            all_uv.append(part.uvs)
            all_vcol.append(vcol)
            all_ao.append(ao)
            all_tris.append(part.tris + v_offset)
            all_tri_mats.append(np.full((len(part.tris),), mat_to_idx[part.mat_name], dtype=np.int32))
            v_offset += n_v

        return (
            np.concatenate(all_pos, axis=0),
            np.concatenate(all_norm, axis=0),
            np.concatenate(all_tang, axis=0),
            np.concatenate(all_uv, axis=0),
            np.concatenate(all_vcol, axis=0),
            np.concatenate(all_ao, axis=0),
            np.concatenate(all_tris, axis=0),
            np.concatenate(all_tri_mats, axis=0),
            mat_names,
            joint_pos,
        )

    def render(
        self,
        rotations: Dict[str, Tuple[float, float, float]],
        width: int = 320,
        height: int = 384,
        ssaa: int = 2,
        root_offset=(0.0, 0.0, 0.0),
        global_yaw_deg: float = 0.0,
        cam_pos=(0.0, 0.96, 3.6),
        cam_target=(0.0, 0.92, 0.0),
        fov_deg: float = 32.0,
        ortho_height: Optional[float] = None,
        key_dir=(0.45, 0.72, 0.65),
        key_color=(1.04, 0.95, 0.88),
        rim_dir=(-0.55, 0.45, -0.70),
        rim_color=(0.95, 0.72, 0.56),
        sky_fill=(0.34, 0.30, 0.44),
        ground_fill=(0.38, 0.22, 0.16),
        bg_rgba=(0.0, 0.0, 0.0, 0.0),
        outline_scale: float = 0.82,
        render_mode: int = 0,
        mat_overrides: Optional[Dict[str, MaterialSpec]] = None,
        motion_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Image.Image:
        ensure_renderer()
        pos, norm, tang, uv, vcol, ao, tris, tri_mats, mat_names, _ = self.build_posed_geometry(
            rotations, root_offset, global_yaw_deg, mat_overrides=mat_overrides, motion_vec=motion_vec
        )
        aspect = width / float(height)
        view = mat4_look_at(cam_pos, cam_target)
        if ortho_height is not None:
            hh = ortho_height * 0.5
            hw = hh * aspect
            proj = mat4_ortho(-hw, hw, -hh, hh, 0.1, 25.0)
        else:
            proj = mat4_perspective(fov_deg, aspect, 0.1, 25.0)
        vp = proj @ view

        # Collect unique textures
        textures: List[Tuple[int, int, int, bytes]] = []
        tex_cache: Dict[int, int] = {}

        def register_tex(img: Optional[Image.Image], rgba: bool = True) -> int:
            if img is None:
                return -1
            key = id(img)
            if key in tex_cache:
                return tex_cache[key]
            im = img.convert("RGBA" if rgba else "RGB")
            if TEX_MAX and max(im.size) > TEX_MAX:
                sc = TEX_MAX / float(max(im.size))
                im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.Resampling.BOX if max(im.size) % TEX_MAX == 0 else Image.Resampling.LANCZOS)
            idx = len(textures)
            textures.append((im.width, im.height, 4 if rgba else 3, im.tobytes()))
            tex_cache[key] = idx
            return idx

        mat_records = []
        for mname in mat_names:
            m = (mat_overrides or {}).get(mname, self.materials[mname])
            at = register_tex(m.albedo_img, rgba=True)
            nt = register_tex(m.normal_img, rgba=False)
            st = register_tex(m.spec_img, rgba=False)
            mat_records.append((m, at, nt, st))

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf_in:
            scene_path = tf_in.name
            tf_in.write(struct.pack("<I", 0x49425431))
            tf_in.write(struct.pack("<iiii", width, height, ssaa, render_mode))
            tf_in.write(vp.astype(np.float32).tobytes())
            for vec in (cam_pos, key_dir, key_color, rim_dir, rim_color, sky_fill, ground_fill):
                tf_in.write(struct.pack("<fff", float(vec[0]), float(vec[1]), float(vec[2])))
            tf_in.write(struct.pack("<fffff", *[float(x) for x in bg_rgba], float(outline_scale)))
            tf_in.write(struct.pack("<IIII", len(textures), len(mat_records), len(pos), len(tris)))

            for tw, th, tc, tbytes in textures:
                tf_in.write(struct.pack("<iii", tw, th, tc))
                tf_in.write(tbytes)

            for m, at, nt, st in mat_records:
                tf_in.write(struct.pack("<iiiiii", m.shader_type, m.translucent, m.double_sided, at, nt, st))
                tf_in.write(struct.pack("<ffff", *m.base_color))
                tf_in.write(struct.pack("<fff", *m.shadow_tint))
                tf_in.write(struct.pack("<fff", *m.spec_color))
                tf_in.write(struct.pack("<fff", *m.rim_color))
                tf_in.write(struct.pack("<fffff", m.roughness, m.metallic, m.rim_strength, m.normal_strength, m.outline_weight))
                tf_in.write(struct.pack("<fffi", *m.outline_color, m.mat_group))

            # Pack vertex buffer tightly: (N, 15) float32
            vbuf = np.concatenate([pos, norm, tang, uv, vcol, ao[:, None]], axis=1).astype(np.float32)
            tf_in.write(vbuf.tobytes())
            tbuf = np.concatenate([tris, tri_mats[:, None]], axis=1).astype(np.int32)
            tf_in.write(tbuf.tobytes())

        out_path = scene_path + ".rgba"
        try:
            subprocess.run([RENDERER_BIN, scene_path, out_path], check=True)
            with open(out_path, "rb") as rf:
                raw = rf.read()
            img = Image.frombytes("RGBA", (width, height), raw)
        finally:
            if os.path.exists(scene_path):
                os.remove(scene_path)
            if os.path.exists(out_path):
                os.remove(out_path)
        return img

    def export_3d_assets(self, out_dir: str):
        """
        Save complete development 3D assets:
        - <char_id>.glb (glTF 2.0 binary with textured PBR/anime materials)
        - <char_id>.obj + <char_id>.mtl
        - skeleton_rig.json
        - textures/ (albedo, normal, displacement, spec PNG maps)
        """
        os.makedirs(out_dir, exist_ok=True)
        tex_dir = os.path.join(out_dir, "textures")
        os.makedirs(tex_dir, exist_ok=True)

        # Save textures
        tex_paths = {}
        for mname, m in self.materials.items():
            safe = mname.replace(" ", "_")
            tex_paths[mname] = {}
            if m.albedo_img is not None:
                p = os.path.join(tex_dir, f"{safe}_albedo.png")
                m.albedo_img.save(p)
                tex_paths[mname]["albedo"] = f"textures/{safe}_albedo.png"
            if m.normal_img is not None:
                p = os.path.join(tex_dir, f"{safe}_normal.png")
                m.normal_img.save(p)
                tex_paths[mname]["normal"] = f"textures/{safe}_normal.png"
            if m.disp_img is not None:
                p = os.path.join(tex_dir, f"{safe}_displacement.png")
                m.disp_img.save(p)
                tex_paths[mname]["disp"] = f"textures/{safe}_displacement.png"
            if m.spec_img is not None:
                p = os.path.join(tex_dir, f"{safe}_roughspec.png")
                m.spec_img.save(p)
                tex_paths[mname]["spec"] = f"textures/{safe}_roughspec.png"

        # Save rig JSON
        with open(os.path.join(out_dir, "skeleton_rig.json"), "w") as f:
            json.dump(
                {
                    "character_id": self.char_id,
                    "display_name": self.display_name,
                    "rig": self.skeleton.to_dict(),
                    "materials": {
                        k: {
                            "shader_type": v.shader_type,
                            "roughness": v.roughness,
                            "metallic": v.metallic,
                            "base_color": list(v.base_color),
                            "textures": tex_paths.get(k, {}),
                        }
                        for k, v in self.materials.items()
                    },
                },
                f,
                indent=2,
            )

        # Export Wavefront OBJ + MTL + GLB via trimesh
        scene = trimesh.Scene()
        mtl_lines = [f"# Material Library for {self.display_name}"]
        for mname, m in self.materials.items():
            mtl_lines.append(f"\nnewmtl {mname}")
            mtl_lines.append(f"Kd {m.base_color[0]:.4f} {m.base_color[1]:.4f} {m.base_color[2]:.4f}")
            mtl_lines.append(f"Ks {m.spec_color[0]:.4f} {m.spec_color[1]:.4f} {m.spec_color[2]:.4f}")
            mtl_lines.append(f"d {m.base_color[3]:.4f}")
            if "albedo" in tex_paths[mname]:
                mtl_lines.append(f"map_Kd {tex_paths[mname]['albedo']}")
            if "normal" in tex_paths[mname]:
                mtl_lines.append(f"map_Bump {tex_paths[mname]['normal']}")
            if "disp" in tex_paths[mname]:
                mtl_lines.append(f"disp {tex_paths[mname]['disp']}")
        with open(os.path.join(out_dir, f"{self.char_id}.mtl"), "w") as mf:
            mf.write("\n".join(mtl_lines) + "\n")

        obj_lines = [f"# {self.display_name} — Hi-Poly Base 3D Mesh", f"mtllib {self.char_id}.mtl"]
        v_off = 1
        for part in self.parts:
            normals, _ = compute_normals_and_tangents(part.positions, part.uvs, part.tris)
            mat = self.materials[part.mat_name]
            pos = part.positions
            if part.disp_scale > 0 and mat.disp_img is not None:
                pos = self._apply_displacement(pos, normals, part.uvs, mat, part.disp_scale)
                normals, _ = compute_normals_and_tangents(pos, part.uvs, part.tris)

            obj_lines.append(f"\no {part.name}")
            obj_lines.append(f"usemtl {part.mat_name}")
            for p in pos:
                obj_lines.append(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}")
            for uv in part.uvs:
                obj_lines.append(f"vt {uv[0]:.5f} {uv[1]:.5f}")
            for n in normals:
                obj_lines.append(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}")
            for tri in part.tris:
                a, b, c = int(tri[0]) + v_off, int(tri[1]) + v_off, int(tri[2]) + v_off
                obj_lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
            v_off += len(pos)

            # Add to trimesh Scene for GLB export
            pbr = trimesh.visual.material.PBRMaterial(
                name=part.mat_name,
                baseColorFactor=[int(c * 255) for c in mat.base_color],
                baseColorTexture=mat.albedo_img.convert("RGBA") if mat.albedo_img is not None else None,
                normalTexture=mat.normal_img.convert("RGB") if mat.normal_img is not None else None,
                roughnessFactor=float(mat.roughness),
                metallicFactor=float(mat.metallic),
                doubleSided=bool(mat.double_sided),
                alphaMode="BLEND" if mat.translucent else "OPAQUE",
            )
            tm = trimesh.Trimesh(
                vertices=pos,
                faces=part.tris,
                vertex_normals=normals,
                visual=trimesh.visual.TextureVisuals(uv=part.uvs, material=pbr),
                process=False,
            )
            scene.add_geometry(tm, node_name=part.name, geom_name=part.name)

        with open(os.path.join(out_dir, f"{self.char_id}.obj"), "w") as of:
            of.write("\n".join(obj_lines) + "\n")

        glb_path = os.path.join(out_dir, f"{self.char_id}.glb")
        scene.export(glb_path)
        return glb_path


def render_static_meshes(
    meshes: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, Optional[np.ndarray], Optional[np.ndarray]]],
    materials: Dict[str, MaterialSpec],
    width: int = 1366,
    height: int = 768,
    ssaa: int = 2,
    cam_pos=(0.0, 2.5, 14.0),
    cam_target=(0.0, 2.5, 0.0),
    fov_deg: float = 42.0,
    ortho_height: Optional[float] = None,
    near: float = 0.2,
    far: float = 160.0,
    key_dir=(0.0, 0.72, 0.65),
    key_color=(1.15, 0.88, 0.60),
    rim_dir=(0.0, 0.60, -0.80),
    rim_color=(1.0, 0.62, 0.30),
    sky_fill=(0.24, 0.22, 0.36),
    ground_fill=(0.45, 0.24, 0.14),
    bg_rgba=(0.0, 0.0, 0.0, 0.0),
    outline_scale: float = 0.0,
) -> Image.Image:
    """Render static 3D scene (e.g. architectural stage layer) using the C++ OpenMP renderer."""
    ensure_renderer()
    mat_names = list(materials.keys())
    mat_to_idx = {n: i for i, n in enumerate(mat_names)}
    all_pos, all_norm, all_tang, all_uv, all_vcol, all_ao = [], [], [], [], [], []
    all_tris, all_tri_mats = [], []
    v_off = 0
    for pos, uvs, tris, mname, vcol, ao in meshes:
        if len(pos) == 0 or len(tris) == 0:
            continue
        pos = np.asarray(pos, dtype=np.float32)
        uvs = np.asarray(uvs, dtype=np.float32)
        tris = np.asarray(tris, dtype=np.int32)
        normals, tangents = compute_normals_and_tangents(pos, uvs, tris)
        n_v = len(pos)
        vc = np.ones((n_v, 3), dtype=np.float32) if vcol is None else np.asarray(vcol, dtype=np.float32)
        a = np.ones((n_v,), dtype=np.float32) if ao is None else np.asarray(ao, dtype=np.float32)
        all_pos.append(pos)
        all_norm.append(normals)
        all_tang.append(tangents)
        all_uv.append(uvs)
        all_vcol.append(vc)
        all_ao.append(a)
        all_tris.append(tris + v_off)
        all_tri_mats.append(np.full((len(tris),), mat_to_idx[mname], dtype=np.int32))
        v_off += n_v

    if v_off == 0:
        return Image.new("RGBA", (width, height), (0, 0, 0, 0))

    pos = np.concatenate(all_pos, axis=0)
    norm = np.concatenate(all_norm, axis=0)
    tang = np.concatenate(all_tang, axis=0)
    uv = np.concatenate(all_uv, axis=0)
    vcol = np.concatenate(all_vcol, axis=0)
    ao = np.concatenate(all_ao, axis=0)
    tris = np.concatenate(all_tris, axis=0)
    tri_mats = np.concatenate(all_tri_mats, axis=0)

    aspect = width / float(height)
    view = mat4_look_at(cam_pos, cam_target)
    if ortho_height is not None:
        hh = ortho_height * 0.5
        hw = hh * aspect
        proj = mat4_ortho(-hw, hw, -hh, hh, near, far)
    else:
        proj = mat4_perspective(fov_deg, aspect, near, far)
    vp = proj @ view

    textures: List[Tuple[int, int, int, bytes]] = []
    tex_cache: Dict[int, int] = {}

    def register_tex(img: Optional[Image.Image], rgba: bool = True) -> int:
        if img is None:
            return -1
        key = id(img)
        if key in tex_cache:
            return tex_cache[key]
        im = img.convert("RGBA" if rgba else "RGB")
        idx = len(textures)
        textures.append((im.width, im.height, 4 if rgba else 3, im.tobytes()))
        tex_cache[key] = idx
        return idx

    mat_records = []
    for mn in mat_names:
        m = materials[mn]
        mat_records.append((
            m,
            register_tex(m.albedo_img, rgba=True),
            register_tex(m.normal_img, rgba=False),
            register_tex(m.spec_img, rgba=False),
        ))

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as sf,          tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as of:
        scene_path, out_path = sf.name, of.name

    try:
        with open(scene_path, "wb") as f:
            f.write(struct.pack("<I", 0x49425431))
            f.write(struct.pack("<4i", width, height, ssaa, 0))
            f.write(vp.astype(np.float32).tobytes())
            f.write(struct.pack("<3f", *cam_pos))
            f.write(struct.pack("<3f", *key_dir))
            f.write(struct.pack("<3f", *key_color))
            f.write(struct.pack("<3f", *rim_dir))
            f.write(struct.pack("<3f", *rim_color))
            f.write(struct.pack("<3f", *sky_fill))
            f.write(struct.pack("<3f", *ground_fill))
            f.write(struct.pack("<4f", *bg_rgba))
            f.write(struct.pack("<f", outline_scale))
            f.write(struct.pack("<4I", len(textures), len(mat_records), len(pos), len(tris)))
            for tw, th, tc, tdata in textures:
                f.write(struct.pack("<3i", tw, th, tc))
                f.write(tdata)
            for m, at, nt, st in mat_records:
                f.write(struct.pack(
                    "<6i4f3f3f3f5f3fi",
                    m.shader_type, m.translucent, m.double_sided, at, nt, st,
                    *m.base_color, *m.shadow_tint, *m.spec_color, *m.rim_color,
                    m.roughness, m.metallic, m.rim_strength, m.normal_strength,
                    m.outline_weight, *m.outline_color, m.mat_group,
                ))
            vbuf = np.concatenate([pos, norm, tang, uv, vcol, ao[:, None]], axis=1).astype(np.float32)
            f.write(vbuf.tobytes())
            tbuf = np.concatenate([tris, tri_mats[:, None]], axis=1).astype(np.int32)
            f.write(tbuf.tobytes())

        subprocess.run([RENDERER_BIN, scene_path, out_path], check=True)
        with open(out_path, "rb") as rf:
            raw = rf.read()
        return Image.frombytes("RGBA", (width, height), raw)
    finally:
        for p in (scene_path, out_path):
            if os.path.exists(p):
                os.remove(p)
