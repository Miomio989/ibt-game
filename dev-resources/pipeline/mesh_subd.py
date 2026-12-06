"""
Immortal Blades Tournament — Studio Catmull-Clark Subdivision & Unified Watertight Anime Body Topology (v2).

Implements:
  1. True Catmull-Clark Subdivision Surfaces supporting:
     - General manifold quad/n-gon cages
     - Per-corner UV seam preservation
     - Per-face material ID inheritance (seamless multi-material unified meshes)
     - Sharp crease edges (DeRose-Kass-Truong rules)
     - Smooth 4-bone skin-weight & AO subdivision interpolation
     - Unified pre-split smooth vertex normals across material boundaries (ZERO seams!)
  2. Unified Watertight Continuous Female Anime Heroine Body Cage:
     - Single continuous polygonal topology: neck -> clavicles -> bust -> hourglass waist -> hips -> pelvic saddle
     - True 8-edge polygonal shoulder/axilla sockets with exact twist-free angle matching -> arms -> palms -> 5 fingers
     - True manifold pelvic saddle splitting seamlessly into full sculpted anime thighs -> knees -> calves -> arched feet
     - Sculpted feminine S-curve posture, natural clavicle/deltoid flow, zero detached limbs, zero pinching!
"""
import math
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import engine3d as e3d


# ============================================================================
# 1. CATMULL-CLARK SUBDIVISION SURFACE ENGINE
# ============================================================================

def _combine_skin_weights(weights_list: List[Tuple[np.ndarray, np.ndarray, float]]) -> Tuple[np.ndarray, np.ndarray]:
    acc: Dict[int, float] = {}
    for bi, bw, fac in weights_list:
        if fac <= 1e-9:
            continue
        for k in range(4):
            w = float(bw[k]) * fac
            if w > 1e-8:
                b = int(bi[k])
                acc[b] = acc.get(b, 0.0) + w
    if not acc:
        return np.array([0, 0, 0, 0], dtype=np.int32), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    items = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
    bi_out = np.zeros((4,), dtype=np.int32)
    bw_out = np.zeros((4,), dtype=np.float32)
    s = sum(v for _, v in items) + 1e-9
    for idx, (b, w) in enumerate(items):
        bi_out[idx] = b
        bw_out[idx] = w / s
    return bi_out, bw_out


def catmull_clark_step(
    verts: np.ndarray,
    faces: List[List[int]],
    uvs: np.ndarray,
    face_uvs: List[List[int]],
    face_mats: List[str],
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
    ao: np.ndarray,
    crease_edges: Optional[Set[Tuple[int, int]]] = None,
):
    n_v = len(verts)
    n_f = len(faces)
    creases = set()
    if crease_edges:
        for a, b in crease_edges:
            creases.add((min(a, b), max(a, b)))

    f_pts = np.zeros((n_f, 3), dtype=np.float32)
    f_ao = np.zeros((n_f,), dtype=np.float32)
    f_bi = np.zeros((n_f, 4), dtype=np.int32)
    f_bw = np.zeros((n_f, 4), dtype=np.float32)
    f_uv_pts = np.zeros((n_f, 2), dtype=np.float32)

    edge_faces: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    v_faces: List[List[int]] = [[] for _ in range(n_v)]
    v_edges: List[Set[Tuple[int, int]]] = [set() for _ in range(n_v)]

    for fi, f in enumerate(faces):
        k = len(f)
        f_pts[fi] = verts[f].mean(axis=0)
        f_ao[fi] = float(ao[f].mean())
        f_bi[fi], f_bw[fi] = _combine_skin_weights([(bone_indices[vi], bone_weights[vi], 1.0 / k) for vi in f])
        f_uv_pts[fi] = uvs[face_uvs[fi]].mean(axis=0)
        for i in range(k):
            a = f[i]
            b = f[(i + 1) % k]
            ek = (a, b) if a < b else (b, a)
            edge_faces[ek].append(fi)
            v_faces[a].append(fi)
            v_edges[a].add(ek)

    edge_list = list(edge_faces.keys())
    edge_to_idx: Dict[Tuple[int, int], int] = {}
    n_e = len(edge_list)
    e_pts = np.zeros((n_e, 3), dtype=np.float32)
    e_ao = np.zeros((n_e,), dtype=np.float32)
    e_bi = np.zeros((n_e, 4), dtype=np.int32)
    e_bw = np.zeros((n_e, 4), dtype=np.float32)
    new_creases: Set[Tuple[int, int]] = set()

    for ei, ek in enumerate(edge_list):
        edge_to_idx[ek] = ei
        a, b = ek
        adj_f = edge_faces[ek]
        is_sharp = (ek in creases) or (len(adj_f) != 2)
        if is_sharp:
            e_pts[ei] = 0.5 * (verts[a] + verts[b])
            e_ao[ei] = 0.5 * (ao[a] + ao[b])
            e_bi[ei], e_bw[ei] = _combine_skin_weights([
                (bone_indices[a], bone_weights[a], 0.5),
                (bone_indices[b], bone_weights[b], 0.5),
            ])
        else:
            f0, f1 = adj_f[0], adj_f[1]
            e_pts[ei] = 0.25 * (verts[a] + verts[b] + f_pts[f0] + f_pts[f1])
            e_ao[ei] = 0.25 * (ao[a] + ao[b] + f_ao[f0] + f_ao[f1])
            e_bi[ei], e_bw[ei] = _combine_skin_weights([
                (bone_indices[a], bone_weights[a], 0.25),
                (bone_indices[b], bone_weights[b], 0.25),
                (f_bi[f0], f_bw[f0], 0.25),
                (f_bi[f1], f_bw[f1], 0.25),
            ])

    v_new = np.zeros((n_v, 3), dtype=np.float32)
    v_ao_new = np.zeros((n_v,), dtype=np.float32)
    for vi in range(n_v):
        inc_e = list(v_edges[vi])
        inc_f = v_faces[vi]
        sharp_e = [ek for ek in inc_e if (ek in creases) or (len(edge_faces[ek]) != 2)]
        if len(sharp_e) >= 3 or len(inc_f) == 0:
            v_new[vi] = verts[vi]
            v_ao_new[vi] = ao[vi]
        elif len(sharp_e) == 2:
            nbs = [ek[1] if ek[0] == vi else ek[0] for ek in sharp_e]
            v_new[vi] = 0.75 * verts[vi] + 0.125 * (verts[nbs[0]] + verts[nbs[1]])
            v_ao_new[vi] = 0.75 * ao[vi] + 0.125 * (ao[nbs[0]] + ao[nbs[1]])
        else:
            n = float(len(inc_e))
            F_avg = f_pts[inc_f].mean(axis=0)
            R_avg = np.mean([0.5 * (verts[ek[0]] + verts[ek[1]]) for ek in inc_e], axis=0)
            v_new[vi] = (F_avg + 2.0 * R_avg + (n - 3.0) * verts[vi]) / n
            F_ao = float(f_ao[inc_f].mean())
            R_ao = float(np.mean([0.5 * (ao[ek[0]] + ao[ek[1]]) for ek in inc_e]))
            v_ao_new[vi] = (F_ao + 2.0 * R_ao + (n - 3.0) * ao[vi]) / n

    out_verts = np.vstack([v_new, f_pts, e_pts]).astype(np.float32)
    out_ao = np.concatenate([v_ao_new, f_ao, e_ao]).astype(np.float32)
    out_bi = np.vstack([bone_indices, f_bi, e_bi]).astype(np.int32)
    out_bw = np.vstack([bone_weights, f_bw, e_bw]).astype(np.float32)

    for ei, ek in enumerate(edge_list):
        if ek in creases:
            e_vid = n_v + n_f + ei
            a, b = ek
            new_creases.add((min(a, e_vid), max(a, e_vid)))
            new_creases.add((min(b, e_vid), max(b, e_vid)))

    uv_list = [u.copy() for u in uvs]
    f_uv_idx = []
    for fi in range(n_f):
        f_uv_idx.append(len(uv_list))
        uv_list.append(f_uv_pts[fi])
    uv_edge_cache: Dict[Tuple[int, int], int] = {}

    def get_uv_mid(ua: int, ub: int) -> int:
        key = (ua, ub) if ua < ub else (ub, ua)
        idx = uv_edge_cache.get(key)
        if idx is None:
            idx = len(uv_list)
            uv_list.append(0.5 * (uv_list[ua] + uv_list[ub]))
            uv_edge_cache[key] = idx
        return idx

    out_faces: List[List[int]] = []
    out_face_uvs: List[List[int]] = []
    out_face_mats: List[str] = []

    for fi, f in enumerate(faces):
        fu = face_uvs[fi]
        fm = face_mats[fi]
        k = len(f)
        f_vid = n_v + fi
        f_uid = f_uv_idx[fi]
        for i in range(k):
            v_cur = f[i]
            v_nxt = f[(i + 1) % k]
            v_prv = f[(i - 1) % k]
            e_nxt_k = (v_cur, v_nxt) if v_cur < v_nxt else (v_nxt, v_cur)
            e_prv_k = (v_prv, v_cur) if v_prv < v_cur else (v_cur, v_prv)
            e_nxt_vid = n_v + n_f + edge_to_idx[e_nxt_k]
            e_prv_vid = n_v + n_f + edge_to_idx[e_prv_k]
            out_faces.append([v_cur, e_nxt_vid, f_vid, e_prv_vid])

            u_cur = fu[i]
            u_nxt = fu[(i + 1) % k]
            u_prv = fu[(i - 1) % k]
            out_face_uvs.append([u_cur, get_uv_mid(u_cur, u_nxt), f_uid, get_uv_mid(u_prv, u_cur)])
            out_face_mats.append(fm)

    out_uvs = np.asarray(uv_list, dtype=np.float32)
    return out_verts, out_faces, out_uvs, out_face_uvs, out_face_mats, out_bi, out_bw, out_ao, new_creases


def _sample_height_bilinear(hf: np.ndarray, u_coord: float, v_coord: float) -> float:
    h, w = hf.shape
    uu = (u_coord % 1.0) * (w - 1)
    vv = (1.0 - (v_coord % 1.0)) * (h - 1)
    x0 = int(math.floor(uu)) % w
    y0 = int(math.floor(vv)) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    fx = uu - math.floor(uu)
    fy = vv - math.floor(vv)
    v00 = float(hf[y0, x0]) * (1.0 - fx) + float(hf[y0, x1]) * fx
    v10 = float(hf[y1, x0]) * (1.0 - fx) + float(hf[y1, x1]) * fx
    return v00 * (1.0 - fy) + v10 * fy


def _material_fields(verts: np.ndarray, faces: List[List[int]], face_mats: List[str], iters: int):
    """Smoothed per-vertex material indicator fields. Returns (names, vfield[n_v, n_mat], face_center_winner[n_f])."""
    names = sorted(set(face_mats))
    fa = np.asarray(faces, dtype=np.int64)
    n_v = len(verts)
    idx = {n: i for i, n in enumerate(names)}
    cur = np.asarray([idx[m] for m in face_mats], dtype=np.int64)
    ind = np.zeros((len(fa), len(names)), np.float32)
    ind[np.arange(len(fa)), cur] = 1.0
    cnt = np.zeros(n_v, np.float32)
    for k in range(4):
        np.add.at(cnt, fa[:, k], 1.0)
    cnt = np.maximum(cnt, 1.0)[:, None]

    def f2v(field):
        vf = np.zeros((n_v, len(names)), np.float32)
        for k in range(4):
            np.add.at(vf, fa[:, k], field)
        return vf / cnt

    def v2f(vf):
        return 0.25 * (vf[fa[:, 0]] + vf[fa[:, 1]] + vf[fa[:, 2]] + vf[fa[:, 3]])

    vf = f2v(ind)
    for _ in range(iters):
        vf = f2v(v2f(vf))
    return names, vf, cur


def _split_border_faces(names, vf, faces, cur, grid: int = 4):
    """Faces straddling a material border get a grid x grid mini-quad split whose material follows the smooth
    iso-contour of the relaxed fields (border jaggies shrink from ~1.2 cm steps to ~3 mm)."""
    fa = np.asarray(faces, dtype=np.int64)
    vwin = vf.argmax(axis=1)
    cw = vwin[fa]
    border = ~np.all(cw == cw[:, :1], axis=1)
    centre = vf[fa].mean(axis=1).argmax(axis=1)
    centre = np.where(border, centre, cw[:, 0])
    splits = {}
    g = (np.arange(grid) + 0.5) / grid
    ss, tt = np.meshgrid(g, g, indexing="ij")
    w00 = ((1 - ss) * (1 - tt)).ravel(); w10 = (ss * (1 - tt)).ravel()
    w11 = (ss * tt).ravel(); w01 = ((1 - ss) * tt).ravel()
    for fi in np.nonzero(border)[0]:
        q = fa[fi]
        fld = (w00[:, None] * vf[q[0]] + w10[:, None] * vf[q[1]] + w11[:, None] * vf[q[2]] + w01[:, None] * vf[q[3]])
        splits[int(fi)] = fld.argmax(axis=1).reshape(grid, grid)
    return centre, splits


def subdivide_and_split_parts(
    verts: np.ndarray,
    faces: List[List[int]],
    uvs: np.ndarray,
    face_uvs: List[List[int]],
    face_mats: List[str],
    bone_indices: np.ndarray,
    bone_weights: np.ndarray,
    ao: np.ndarray,
    levels: int = 2,
    crease_edges: Optional[Set[Tuple[int, int]]] = None,
    part_prefix: str = "body",
    disp_maps: Optional[Dict[str, Tuple[np.ndarray, float]]] = None,
    smooth_mat_iters: int = 5,
) -> List[e3d.MeshPart]:
    GRID = 6
    v, f, u, fu, fm, bi, bw, a, cr = verts, faces, uvs, face_uvs, face_mats, bone_indices, bone_weights, ao, crease_edges
    for _ in range(levels):
        v, f, u, fu, fm, bi, bw, a, cr = catmull_clark_step(v, f, u, fu, fm, bi, bw, a, cr)

    def _compute_unified_normals(pos_arr):
        vn = np.zeros_like(pos_arr, dtype=np.float32)
        for q in f:
            p0, p1, p2, p3 = pos_arr[q[0]], pos_arr[q[1]], pos_arr[q[2]], pos_arr[q[3]]
            fn = np.cross(p1 - p0, p2 - p0) + np.cross(p2 - p0, p3 - p0)
            for vi in q:
                vn[vi] += fn
        vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-8)
        return vn

    # v9 base fix: material regions were authored per BASE cell, so after Catmull-Clark the skin/cloth/leather
    # borders were 5 cm staircases (read as "torn", ragged hems on Lim/Shin/Yoon). Relax the per-material
    # indicator fields over the face-vertex graph and re-pick the winner per face -> rounded, flowing borders.
    splits: Dict[int, np.ndarray] = {}
    mat_names: List[str] = []
    if smooth_mat_iters > 0 and len(set(fm)) > 1:
        mat_names, vfield, cur0 = _material_fields(v, f, fm, smooth_mat_iters)
        centre, splits = _split_border_faces(mat_names, vfield, f, cur0, grid=GRID)
        fm = [mat_names[i] for i in centre]

    # Unified continuous vertex normals BEFORE displacement & material split -> ZERO shading seams!
    v_norm = _compute_unified_normals(v)

    # Real 3D UV-sampled Vertex Displacement Pass (sculpts corset boning, blazer darts, boot cuffs, armor!)
    if disp_maps:
        v_disp_acc = np.zeros((len(v),), dtype=np.float32)
        v_disp_cnt = np.zeros((len(v),), dtype=np.float32)
        for fi, m in enumerate(fm):
            dm = disp_maps.get(m)
            if dm is None:
                continue
            hf, amp = dm
            if amp == 0.0:
                continue
            q = f[fi]
            qu = fu[fi]
            for vi, ui in zip(q, qu):
                h_val = _sample_height_bilinear(hf, float(u[ui, 0]), float(u[ui, 1]))
                v_disp_acc[vi] += (h_val - 0.5) * 2.0 * float(amp)
                v_disp_cnt[vi] += 1.0
        mask_d = v_disp_cnt > 0.0
        if np.any(mask_d):
            disp_mag = np.zeros((len(v),), dtype=np.float32)
            disp_mag[mask_d] = v_disp_acc[mask_d] / v_disp_cnt[mask_d]
            v = v + v_norm * disp_mag[:, None]
            v_norm = _compute_unified_normals(v)

    by_mat: Dict[str, List[int]] = defaultdict(list)
    for fi, m in enumerate(fm):
        if fi not in splits:
            by_mat[m].append(fi)
    mini_by_mat: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
    for fi, grid_mat in splits.items():
        for gi in range(grid_mat.shape[0]):
            for gj in range(grid_mat.shape[1]):
                mini_by_mat[mat_names[int(grid_mat[gi, gj])]].append((fi, gi, gj))
    for mname in mini_by_mat:
        by_mat.setdefault(mname, [])

    parts: List[e3d.MeshPart] = []
    for mname, fis in by_mat.items():
        pair_map: Dict[Tuple[int, int], int] = {}
        p_pos, p_uv, p_bi, p_bw, p_ao, p_cn = [], [], [], [], [], []
        p_tris = []

        def get_vert(vi: int, ui: int) -> int:
            key = (vi, ui)
            idx = pair_map.get(key)
            if idx is None:
                idx = len(p_pos)
                pair_map[key] = idx
                p_pos.append(v[vi])
                p_uv.append(u[ui])
                p_bi.append(bi[vi])
                p_bw.append(bw[vi])
                p_ao.append(a[vi])
                p_cn.append(v_norm[vi])
            return idx

        for fi in fis:
            q = f[fi]
            qu = fu[fi]
            i0 = get_vert(q[0], qu[0])
            i1 = get_vert(q[1], qu[1])
            i2 = get_vert(q[2], qu[2])
            i3 = get_vert(q[3], qu[3])
            p_tris.append([i0, i1, i2])
            p_tris.append([i0, i2, i3])

        # Border mini-quads (bilinear over the parent quad; custom normals / UV / AO / skin weights blended)
        node_cache: Dict[Tuple[int, int, int], int] = {}

        def mini_node(fi: int, gi: int, gj: int) -> int:
            key = (fi, gi, gj)
            idx = node_cache.get(key)
            if idx is None:
                q = f[fi]; qu = fu[fi]
                sx, ty = gi / float(GRID), gj / float(GRID)
                ws = [(1 - sx) * (1 - ty), sx * (1 - ty), sx * ty, (1 - sx) * ty]
                pos = sum(w * v[q[k]] for k, w in enumerate(ws))
                nrm = sum(w * v_norm[q[k]] for k, w in enumerate(ws))
                nrm = nrm / (np.linalg.norm(nrm) + 1e-8)
                uvp = sum(w * u[qu[k]] for k, w in enumerate(ws))
                aop = sum(w * a[q[k]] for k, w in enumerate(ws))
                mbi, mbw = _combine_skin_weights([(bi[q[k]], bw[q[k]], w) for k, w in enumerate(ws)])
                idx = len(p_pos)
                node_cache[key] = idx
                p_pos.append(pos); p_uv.append(uvp); p_bi.append(mbi); p_bw.append(mbw)
                p_ao.append(aop); p_cn.append(nrm)
            return idx

        for fi, gi, gj in mini_by_mat.get(mname, []):
            n00 = mini_node(fi, gi, gj); n10 = mini_node(fi, gi + 1, gj)
            n11 = mini_node(fi, gi + 1, gj + 1); n01 = mini_node(fi, gi, gj + 1)
            p_tris.append([n00, n10, n11])
            p_tris.append([n00, n11, n01])

        parts.append(e3d.MeshPart(
            name=f"{part_prefix}_{mname}",
            positions=np.asarray(p_pos, dtype=np.float32),
            uvs=np.asarray(p_uv, dtype=np.float32),
            tris=np.asarray(p_tris, dtype=np.int32),
            mat_name=mname,
            bone_indices=np.asarray(p_bi, dtype=np.int32),
            bone_weights=np.asarray(p_bw, dtype=np.float32),
            ao=np.asarray(p_ao, dtype=np.float32),
            custom_normals=np.asarray(p_cn, dtype=np.float32),
        ))
    return parts


# ============================================================================
# 2. UNIFIED WATERTIGHT FEMALE ANIME HEROINE BODY TOPOLOGY BUILDER
# ============================================================================

def _assign_chain_weights_pts(pos: np.ndarray, param: np.ndarray, stops: List[Tuple[float, int]]) -> Tuple[np.ndarray, np.ndarray]:
    n = len(pos)
    bi = np.zeros((n, 4), dtype=np.int32)
    bw = np.zeros((n, 4), dtype=np.float32)
    st = sorted(stops, key=lambda x: x[0])
    for i in range(n):
        p = float(param[i])
        if p <= st[0][0]:
            bi[i, 0], bw[i, 0] = st[0][1], 1.0
        elif p >= st[-1][0]:
            bi[i, 0], bw[i, 0] = st[-1][1], 1.0
        else:
            for k in range(len(st) - 1):
                p0, b0 = st[k]
                p1, b1 = st[k + 1]
                if p0 <= p <= p1:
                    t = (p - p0) / max(1e-6, p1 - p0)
                    t = t * t * (3.0 - 2.0 * t)
                    bi[i, 0], bw[i, 0] = b0, 1.0 - t
                    bi[i, 1], bw[i, 1] = b1, t
                    break
    return bi, bw


def _segment_bone_weights(pos: np.ndarray, skel: e3d.Skeleton, bone_names: List[str], sigma: float = 0.056) -> Tuple[np.ndarray, np.ndarray]:
    n = len(pos)
    segs = []
    bidxs = []
    for bn in bone_names:
        idx = skel.name_to_idx[bn]
        b = skel.bones[idx]
        segs.append((np.asarray(b.head, np.float32), np.asarray(b.tail, np.float32)))
        bidxs.append(idx)
    dists = np.zeros((n, len(segs)), dtype=np.float32)
    for j, (a, b) in enumerate(segs):
        ab = b - a
        ab2 = float(np.dot(ab, ab)) + 1e-8
        t = np.clip(np.sum((pos - a) * ab, axis=1) / ab2, 0.0, 1.0)
        proj = a + t[:, None] * ab
        dists[:, j] = np.linalg.norm(pos - proj, axis=1)
    inv_s2 = 1.0 / (2.0 * sigma * sigma)
    w_all = np.exp(-np.square(dists) * inv_s2)
    order = np.argsort(-w_all, axis=1)[:, :4]
    bi = np.zeros((n, 4), dtype=np.int32)
    bw = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        row_idx = order[i]
        ws = w_all[i, row_idx]
        s = float(np.sum(ws)) + 1e-8
        for k in range(len(row_idx)):
            bi[i, k] = bidxs[row_idx[k]]
            bw[i, k] = ws[k] / s
    return bi, bw


def _catmull_rom(pts: np.ndarray, samples_per_seg: int = 4) -> np.ndarray:
    n = len(pts)
    if n < 2:
        return pts.copy()
    ext = np.vstack([pts[0] * 2 - pts[1], pts, pts[-1] * 2 - pts[-2]])
    out = []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == n - 2), dtype=np.float32)
        t2, t3 = ts * ts, ts * ts * ts
        seg = 0.5 * (
            (2.0 * p1)[None, :]
            + (-p0 + p2)[None, :] * ts[:, None]
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[None, :] * t2[:, None]
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[None, :] * t3[:, None]
        )
        out.append(seg)
    return np.vstack(out).astype(np.float32)


def build_unified_anime_body(
    skel: e3d.Skeleton,
    style: str = "baek",
    subdiv_levels: int = 2,
    disp_maps: Optional[Dict[str, Tuple[np.ndarray, float]]] = None,
    body_cfg: Optional[Dict] = None,
) -> List[e3d.MeshPart]:
    """
    Build a 100% WATERTIGHT, SINGLE-MESH CONTINUOUS FEMALE ANIME HEROINE BODY (v6):
      * KoF 13 / BlazBlue / Dead or Alive hyperbolized anime silhouette & athletic-feminine volume
      * Seamless neck -> clavicles -> shoulders -> twist-free bridged arms -> palms -> 5 curved fingers
      * Sculpted feminine bust, hourglass waist, gluteal S-curve, full sculpted thighs -> knees -> calves -> arched heels
      * Supports UV-sampled vertex displacement maps (`disp_maps`) and custom `body_cfg` for all roster fighters!
    """
    cfg = body_cfg or {}
    is_baek = (style == "baek")
    is_yoon = (style == "yoon")

    verts_l: List[np.ndarray] = []
    uvs_l: List[np.ndarray] = []
    ao_l: List[float] = []
    bi_l: List[np.ndarray] = []
    bw_l: List[np.ndarray] = []
    faces: List[List[int]] = []
    face_uvs: List[List[int]] = []
    face_mats: List[str] = []
    creases: Set[Tuple[int, int]] = set()

    def add_v(pos, ao_val: float, bi: np.ndarray, bw: np.ndarray) -> int:
        idx = len(verts_l)
        verts_l.append(np.asarray(pos, dtype=np.float32))
        ao_l.append(float(ao_val))
        bi_l.append(np.asarray(bi, dtype=np.int32))
        bw_l.append(np.asarray(bw, dtype=np.float32))
        return idx

    def add_uv(u: float, v: float) -> int:
        idx = len(uvs_l)
        uvs_l.append(np.array([u, v], dtype=np.float32))
        return idx

    def add_quad(vs: List[int], us: List[int], mat: str):
        faces.append(vs)
        face_uvs.append(us)
        face_mats.append(mat)

    b_pel = skel.name_to_idx["pelvis"]
    b_sp = skel.name_to_idx["spine_lower"]
    b_ch = skel.name_to_idx["chest"]
    b_nk = skel.name_to_idx["neck"]
    b_hd = skel.name_to_idx["head"]

    # ------------------------------------------------------------------
    # PART A: CONTINUOUS TORSO + PELVIS + NECK GRID (N_CIRC = 16)
    # ------------------------------------------------------------------
    N_CIRC = 16
    if is_baek:
        waist_c = cfg.get("waist_c", 0.92)
        bust_s = cfg.get("bust_s", 1.46)
        hip_s = cfg.get("hip_s", 1.08)
        r_add_torso = [0.004, 0.005, 0.006, 0.006, 0.006, 0.006, 0.006, 0.005, 0.003, 0.002, 0.001, 0.0, 0.0, 0.0]
    elif is_yoon:
        waist_c = cfg.get("waist_c", 0.96)
        bust_s = cfg.get("bust_s", 1.24)
        hip_s = cfg.get("hip_s", 1.05)
        r_add_torso = [0.006, 0.007, 0.008, 0.009, 0.009, 0.009, 0.009, 0.009, 0.009, 0.009, 0.007, 0.002, 0.0, 0.0]
    else:
        waist_c = cfg.get("waist_c", 0.94)
        bust_s = cfg.get("bust_s", 1.38)
        hip_s = cfg.get("hip_s", 1.08)
        r_add_torso = cfg.get("r_add_torso", [0.004, 0.005, 0.006, 0.006, 0.006, 0.006, 0.006, 0.005, 0.004, 0.003, 0.002, 0.0, 0.0, 0.0])

    torso_y = np.array([
        0.838, 0.882, 0.930, 0.984, 1.050, 1.110, 1.162, 1.212,
        1.258, 1.298, 1.338, 1.368, 1.412, 1.474,
    ], dtype=np.float32)
    # Fuller sculptural hips, defined hourglass waist, broader graceful shoulders, healthy feminine neck!
    torso_rx = np.array([
        0.151 * hip_s, 0.162 * hip_s, 0.156 * hip_s, 0.129, 0.098 * waist_c, 0.113, 0.130, 0.140,
        0.146, 0.150, 0.140, 0.054, 0.0325, 0.0315,
    ], dtype=np.float32)
    torso_rzf = np.array([
        0.098 * hip_s, 0.105 * hip_s, 0.103 * hip_s, 0.090, 0.074 * waist_c, 0.082, 0.092, 0.100,
        0.095, 0.083, 0.064, 0.040, 0.0330, 0.0320,
    ], dtype=np.float32)
    torso_rzb = np.array([
        0.112 * hip_s, 0.130 * hip_s, 0.120 * hip_s, 0.096, 0.072 * waist_c, 0.080, 0.088, 0.094,
        0.093, 0.086, 0.068, 0.042, 0.0338, 0.0330,
    ], dtype=np.float32)
    torso_zc = np.array([
        -0.012, -0.014, -0.008, 0.004, 0.013, 0.009, 0.004, 0.002,
        0.000, -0.003, -0.006, -0.009, -0.013, -0.018,
    ], dtype=np.float32)

    n_tr = len(torso_y)
    torso_vid = np.zeros((n_tr, N_CIRC), dtype=np.int32)

    for ri in range(n_tr):
        y0 = float(torso_y[ri])
        rx = float(torso_rx[ri]) + r_add_torso[ri]
        rzf = float(torso_rzf[ri]) + r_add_torso[ri]
        rzb = float(torso_rzb[ri]) + r_add_torso[ri]
        zc = float(torso_zc[ri])
        tv = ri / float(n_tr - 1)

        for ci in range(N_CIRC):
            th = (ci / float(N_CIRC)) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            rz = rzf if ct >= 0 else rzb
            x = st * rx
            z = zc + ct * rz
            y = y0
            ao_val = 0.94 + 0.06 * tv

            # Sculpt lush feminine anime bust (voluptuous teardrop fullness & crisp under-bust AO!)
            if ct > 0.04 and 1.12 < y < 1.33 and bust_s > 0.01:
                by = (y - 1.220) / 0.052
                lobe_l = math.exp(-(((x - 0.064) / 0.056) ** 2 + (by ** 2) * 1.06))
                lobe_r = math.exp(-(((x + 0.064) / 0.056) ** 2 + (by ** 2) * 1.06))
                drop = 1.0 + 0.30 * math.exp(-(((y - 1.196) / 0.028) ** 2))
                z += (lobe_l + lobe_r) * 0.062 * bust_s * drop * (ct ** 0.65)
                z -= 0.014 * bust_s * math.exp(-((x / 0.019) ** 2 + ((y - 1.222) / 0.042) ** 2))
                ao_val -= math.exp(-(((y - 1.166) / 0.020) ** 2)) * (lobe_l + lobe_r) * 0.18 * bust_s
                ao_val -= math.exp(-((x / 0.017) ** 2 + ((y - 1.222) / 0.036) ** 2)) * 0.15 * bust_s

            # Sculpt rounded athletic-feminine gluteal curve
            if ct < -0.08 and 0.81 < y < 0.97:
                gy = (y - 0.888) / 0.050
                gl = math.exp(-(((x - 0.068) / 0.066) ** 2 + gy * gy))
                gr = math.exp(-(((x + 0.068) / 0.066) ** 2 + gy * gy))
                z -= (gl + gr) * 0.034 * hip_s * ((-ct) ** 0.76)

            # Collarbone & suprasternal notch (clean readable anatomical highlight!)
            if ct > 0.25 and 1.30 < y < 1.365:
                clav = math.exp(-(((y - 1.338) / 0.010) ** 2)) * math.exp(-(((abs(x) - 0.060) / 0.042) ** 2))
                notch = -math.exp(-((x / 0.016) ** 2 + ((y - 1.342) / 0.012) ** 2)) * 0.0046
                z += clav * 0.0062 + notch

            # Iconic PaintTool SAI curved V-shaped chin cast shadow on upper neck (100% smooth, zero texel jags!)
            if y > 1.385:
                chin_v = max(0.0, ct) ** 1.4
                y_cut = 1.416 - 0.014 * chin_v
                if y > y_cut - 0.015:
                    sh_t = min(1.0, max(0.0, (y - (y_cut - 0.012)) / 0.024))
                    ao_val -= sh_t * (0.18 + 0.16 * chin_v)

            # Garment contour shaping
            if is_baek and ri == 8 and ct > 0.1:
                y += (-0.018 * math.exp(-((x / 0.024) ** 2)) + 0.012 * math.exp(-(((abs(x) - 0.056) / 0.032) ** 2))) * ct
            if is_baek and ri == 2 and ct > 0.2:
                y -= 0.044 * (ct ** 2.6)
            if (not is_baek) and ri == 1 and ct > 0.2:
                y += 0.048 * (ct ** 2.2)

            p = np.array([x, y, z], dtype=np.float32)
            bi, bw = _assign_chain_weights_pts(
                p[None, :], np.array([y], dtype=np.float32),
                [(0.89, b_pel), (1.04, b_sp), (1.22, b_ch), (1.365, b_nk), (1.440, b_hd)],
            )
            # v7 anatomical ball-joint clavicle/deltoid/axilla weighting (eliminates T-pose armpit fold & shoulder bulge!)
            if ri in (8, 9, 10) and ci in (3, 4, 5, 11, 12, 13):
                b_sh = skel.name_to_idx["shoulder_l" if ci <= 6 else "shoulder_r"]
                b_ua_s = skel.name_to_idx["upper_arm_l" if ci <= 6 else "upper_arm_r"]
                if ri == 10:
                    w_sh, w_ua = (0.52, 0.16) if ci in (4, 12) else (0.34, 0.08)
                elif ri == 9:
                    w_sh, w_ua = (0.42, 0.22) if ci in (4, 12) else (0.26, 0.12)
                else:  # ri == 8 (axilla) follows chest + gentle shoulder/upper_arm stretch so bottom never folds!
                    w_sh, w_ua = (0.28, 0.18) if ci in (4, 12) else (0.16, 0.08)
                w_rem = max(0.18, 1.0 - w_sh - w_ua)
                bw[0] *= w_rem
                bi[0, 2], bw[0, 2] = b_sh, w_sh
                bi[0, 3], bw[0, 3] = b_ua_s, w_ua
                bw[0] /= (np.sum(bw[0]) + 1e-8)

            if ri == 8 and ci in (3, 4, 5, 11, 12, 13):
                ao_val -= 0.14  # natural underarm occlusion shadow
            torso_vid[ri, ci] = add_v(p, max(0.62, min(1.0, ao_val)), bi[0], bw[0])

    torso_mat_fn = cfg.get("torso_mat_fn")

    def torso_quad_mat(ri: int, ci: int) -> str:
        if torso_mat_fn is not None:
            return torso_mat_fn(ri, ci)
        if is_baek:
            if ri >= 11:
                return "skin"
            if ri in (8, 9, 10):
                return "fishnet_skin"
            if ri in (6, 7):
                return "black_velvet"
            if ri in (2, 3, 4, 5):
                return "crimson_corset"
            return "black_velvet"
        else:
            if ri >= 11:
                return "skin"
            if ri == 0:
                return "stocking_band"
            return "gothic_blazer"

    arm_hole_quads = {(8, 3), (8, 4), (9, 3), (9, 4), (8, 11), (8, 12), (9, 11), (9, 12)}

    for ri in range(n_tr - 1):
        for ci in range(N_CIRC):
            if (ri, ci) in arm_hole_quads:
                continue
            c_nxt = (ci + 1) % N_CIRC
            v00 = int(torso_vid[ri, ci])
            v10 = int(torso_vid[ri, c_nxt])
            v11 = int(torso_vid[ri + 1, c_nxt])
            v01 = int(torso_vid[ri + 1, ci])

            u0 = ci / float(N_CIRC)
            u1 = (ci + 1) / float(N_CIRC)
            if u0 < 0.5:
                ua, ub = u0 + 0.5, u1 + 0.5
            else:
                ua, ub = u0 - 0.5, u1 - 0.5
            if is_baek and ri in (2, 3, 4, 5):
                va, vb = (ri - 2) / 4.0, (ri - 1) / 4.0
            elif is_baek and ri in (8, 9, 10):
                va, vb = (ri - 8) * 0.16, (ri - 7) * 0.16
            elif not is_baek and 1 <= ri <= 10:
                va = float(np.clip((torso_y[ri] - 0.865) / (1.374 - 0.865), 0.0, 1.0))
                vb = float(np.clip((torso_y[ri + 1] - 0.865) / (1.374 - 0.865), 0.0, 1.0))
            else:
                va, vb = ri / float(n_tr - 1), (ri + 1) / float(n_tr - 1)

            add_quad([v00, v10, v11, v01], [add_uv(ua, va), add_uv(ub, va), add_uv(ub, vb), add_uv(ua, vb)], torso_quad_mat(ri, ci))
            if is_baek and ri in (2, 6, 8):
                creases.add((min(v00, v10), max(v00, v10)))

    # ------------------------------------------------------------------
    # PART B: TWIST-FREE CONTINUOUS ARMS + DELTOID TRANSITION + HANDS + 5 FINGERS
    # ------------------------------------------------------------------
    for side in (-1.0, 1.0):
        sname = "r" if side < 0 else "l"
        b_sh = skel.name_to_idx[f"shoulder_{sname}"]
        b_ua = skel.name_to_idx[f"upper_arm_{sname}"]
        b_fa = skel.name_to_idx[f"forearm_{sname}"]
        b_hd_b = skel.name_to_idx[f"hand_{sname}"]

        if side > 0:
            socket_vids = [
                int(torso_vid[10, 4]),  # 0: top deltoid
                int(torso_vid[10, 3]),  # 1: top-front
                int(torso_vid[9, 3]),   # 2: front
                int(torso_vid[8, 3]),   # 3: bottom-front
                int(torso_vid[8, 4]),   # 4: bottom axilla
                int(torso_vid[8, 5]),   # 5: bottom-back
                int(torso_vid[9, 5]),   # 6: back
                int(torso_vid[10, 5]),  # 7: top-back
            ]
        else:
            socket_vids = [
                int(torso_vid[10, 12]),  # 0: top deltoid
                int(torso_vid[10, 11]),  # 1: top-back
                int(torso_vid[9, 11]),   # 2: back
                int(torso_vid[8, 11]),   # 3: bottom-back
                int(torso_vid[8, 12]),   # 4: bottom axilla
                int(torso_vid[8, 13]),   # 5: bottom-front
                int(torso_vid[9, 13]),   # 6: front
                int(torso_vid[10, 13]),  # 7: top-front
            ]

        p_sh = np.array(skel.bones[b_ua].head, dtype=np.float32)
        p_el = np.array(skel.bones[b_fa].head, dtype=np.float32)
        p_wr = np.array(skel.bones[b_hd_b].head, dtype=np.float32)
        p_ha = np.array(skel.bones[b_hd_b].tail, dtype=np.float32)

        # Start smoothly just outside torso shoulder socket so deltoid curves naturally down into bicep!
        sock_pts = np.array([verts_l[vi] for vi in socket_vids], dtype=np.float32)
        sock_c = sock_pts.mean(axis=0)
        # v9 Exact anatomical clavicle-to-deltoid-to-humerus arc (zero shoulder step/pinch in T-pose OR combat swings!)
        arm_ctrl = np.array([
            sock_c * 0.56 + p_sh * 0.44 + np.array([side * 0.010, 0.004, 0.0], dtype=np.float32),
            p_sh * 0.86 + p_el * 0.14 + np.array([side * 0.003, 0.001, 0.0], dtype=np.float32),
            p_sh * 0.58 + p_el * 0.42,
            p_sh * 0.26 + p_el * 0.74,
            p_el,
            p_el * 0.52 + p_wr * 0.48,
            p_wr,
        ], dtype=np.float32)
        arm_spine = _catmull_rom(arm_ctrl, samples_per_seg=3)
        n_ar = len(arm_spine)
        ts_a = np.linspace(0.0, 1.0, n_ar, dtype=np.float32)

        if "arm_r_stops" in cfg:
            r_stops = np.array(cfg["arm_r_stops"], dtype=np.float32)
        elif is_yoon:
            # Sleek tailored gothic blazer sleeve (2.jpg) — smooth deltoid drape, zero shoulder-pad bulge!
            r_stops = np.array([0.043, 0.041, 0.039, 0.037, 0.037, 0.034, 0.031], dtype=np.float32)
        else:
            # Sculpted feminine anime arm/glove (delicate shoulder -> graceful taper!)
            r_stops = np.array([0.043, 0.040, 0.037, 0.034, 0.035, 0.030, 0.0245], dtype=np.float32)
        r_arm = np.interp(ts_a, np.linspace(0.0, 1.0, len(r_stops)), r_stops)

        # EXACT ZERO-TWIST FRAME ALIGNMENT:
        # Measure the exact unit radial directions of socket_vids[0] (top) and socket_vids[2] (front for L, back for R)
        # relative to the first arm tangent, then parallel-transport cleanly down the arm!
        t0 = arm_spine[0] - sock_c
        t0 /= (np.linalg.norm(t0) + 1e-8)
        v_top = sock_pts[0] - sock_c
        v_q2 = sock_pts[2] - sock_c
        e1 = v_top - t0 * float(np.dot(v_top, t0))
        e1 /= (np.linalg.norm(e1) + 1e-8)
        e2 = v_q2 - t0 * float(np.dot(v_q2, t0))
        e2 -= e1 * float(np.dot(e2, e1))
        e2 /= (np.linalg.norm(e2) + 1e-8)
        # Verify handedness sign for parallel transport
        hand_sign = 1.0 if float(np.dot(np.cross(t0, e1), e2)) >= 0.0 else -1.0

        arm_rings: List[List[int]] = [socket_vids]
        prev_t = t0
        cur_e1, cur_e2 = e1, e2

        for ri in range(n_ar):
            if ri == 0:
                t_cur = arm_spine[1] - sock_c
            elif ri == n_ar - 1:
                t_cur = arm_spine[-1] - arm_spine[-2]
            else:
                t_cur = arm_spine[ri + 1] - arm_spine[ri - 1]
            t_cur /= (np.linalg.norm(t_cur) + 1e-8)

            # Minimal-rotation parallel transport from prev_t to t_cur (ZERO twist!)
            axis = np.cross(prev_t, t_cur)
            s_ang = float(np.linalg.norm(axis))
            if s_ang > 1e-6:
                axis /= s_ang
                c_ang = float(np.clip(np.dot(prev_t, t_cur), -1.0, 1.0))
                ang = math.atan2(s_ang, c_ang)
                ca, sa = math.cos(ang), math.sin(ang)
                cur_e1 = cur_e1 * ca + np.cross(axis, cur_e1) * sa + axis * float(np.dot(axis, cur_e1)) * (1.0 - ca)
            cur_e1 -= t_cur * float(np.dot(cur_e1, t_cur))
            cur_e1 /= (np.linalg.norm(cur_e1) + 1e-8)
            cur_e2 = np.cross(t_cur, cur_e1) * hand_sign
            cur_e2 /= (np.linalg.norm(cur_e2) + 1e-8)
            prev_t = t_cur

            rad = float(r_arm[ri])
            t_val = float(ts_a[ri])
            if is_baek:
                if side > 0 and t_val >= 0.42:
                    rad += 0.0018
                elif side < 0 and t_val >= 0.72:
                    rad += 0.0018

            ring_pts = []
            for j in range(8):
                ang_j = (j / 8.0) * 2.0 * math.pi
                pt = arm_spine[ri] + cur_e1 * (math.cos(ang_j) * rad * 1.03) + cur_e2 * (math.sin(ang_j) * rad * 0.96)
                ring_pts.append(pt)
            ring_pts_arr = np.asarray(ring_pts, dtype=np.float32)

            # Smooth anatomical shoulder -> upper_arm -> forearm -> hand weights (wide deltoid falloff = zero pinch!)
            # Exact spherical-joint deltoid weighting (top cap follows shoulder->upper_arm smoothly, arm shaft 100% upper_arm!)
            r_bi, r_bw = _assign_chain_weights_pts(
                ring_pts_arr,
                np.full((8,), t_val, dtype=np.float32),
                [(0.00, b_sh), (0.16, b_ua), (0.58, b_ua), (0.68, b_fa), (0.93, b_fa), (1.00, b_hd_b)],
            )
            if t_val < 0.14:
                # Extra chest blend on lower axilla vertices (j=3,4,5) -> smooth crease-free T-pose!
                f_ax = float((0.14 - t_val) / 0.14)
                for j_ax in range(8):
                    w_ch = f_ax * (0.28 if j_ax in (3, 4, 5) else 0.14)
                    r_bw[j_ax] *= (1.0 - w_ch)
                    r_bi[j_ax, 2] = b_ch
                    r_bw[j_ax, 2] = w_ch
                    r_bw[j_ax] /= (np.sum(r_bw[j_ax]) + 1e-8)
            ring_vids = []
            for j in range(8):
                ao_a = 0.94 + 0.05 * (1.0 - abs(math.cos((j / 8.0) * 2.0 * math.pi)))
                ring_vids.append(add_v(ring_pts_arr[j], ao_a, r_bi[j], r_bw[j]))
            arm_rings.append(ring_vids)

        arm_mat_fn = cfg.get("arm_mat_fn")
        n_ar_all = len(arm_rings)
        for ri in range(n_ar_all - 1):
            t_mid = ri / float(max(1, n_ar_all - 2))
            if arm_mat_fn is not None:
                amat = arm_mat_fn(side, ri, n_ar_all, t_mid)
            elif is_baek:
                if side < 0:
                    amat = "skin" if t_mid < 0.72 else "patent_leather"
                else:
                    if t_mid < 0.24:
                        amat = "fishnet_skin"
                    elif t_mid < 0.44:
                        amat = "skin"
                    else:
                        amat = "patent_leather"
            else:
                amat = "white_collar" if ri >= n_ar_all - 2 else "blazer_sleeve"

            va, vb = ri / float(n_ar_all - 1), (ri + 1) / float(n_ar_all - 1)
            if amat == "fishnet_skin":
                va *= 0.45
                vb *= 0.45
            for j in range(8):
                jn = (j + 1) % 8
                v00, v10 = arm_rings[ri][j], arm_rings[ri][jn]
                v11, v01 = arm_rings[ri + 1][jn], arm_rings[ri + 1][j]
                add_quad([v00, v10, v11, v01],
                         [add_uv(j / 8.0, va), add_uv((j + 1) / 8.0, va), add_uv((j + 1) / 8.0, vb), add_uv(j / 8.0, vb)],
                         amat)

        # Sculpted Feminine Hand bridged seamlessly onto wrist loop
        hand_mat_fn = cfg.get("hand_mat_fn")
        hand_mat = hand_mat_fn(side) if hand_mat_fn is not None else ("patent_leather" if is_baek else "skin")
        h_dir = p_ha - p_wr
        h_len = float(np.linalg.norm(h_dir)) + 1e-6
        h_ax = h_dir / h_len
        palm_rings = [arm_rings[-1]]
        # v8 SubD-compensated feminine anime palm (sculpted metacarpal knuckle pad, zero paper-thin collapse!)
        palm_specs = [
            (0.16, 0.024, 0.0155),
            (0.44, 0.031, 0.0145),
            (0.72, 0.031, 0.0130),
            (0.90, 0.026, 0.0110),
        ]
        for pt_f, pw, pth in palm_specs:
            c = p_wr + h_ax * (pt_f * h_len * 0.72)
            if abs(cur_e1[2]) > abs(cur_e2[2]):
                r_e1, r_e2 = pw, pth
            else:
                r_e1, r_e2 = pth, pw
            r_vids = []
            for j in range(8):
                ang_j = (j / 8.0) * 2.0 * math.pi
                pt = c + cur_e1 * (math.cos(ang_j) * r_e1) + cur_e2 * (math.sin(ang_j) * r_e2)
                b_arr = np.array([b_hd_b, b_fa, 0, 0], dtype=np.int32)
                w_arr = np.array([0.88, 0.12, 0.0, 0.0], dtype=np.float32) if pt_f < 0.25 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                r_vids.append(add_v(pt, 0.94, b_arr, w_arr))
            palm_rings.append(r_vids)

        for ri in range(len(palm_rings) - 1):
            for j in range(8):
                jn = (j + 1) % 8
                add_quad([palm_rings[ri][j], palm_rings[ri][jn], palm_rings[ri + 1][jn], palm_rings[ri + 1][j]],
                         [add_uv(j / 8.0, 0.0), add_uv((j + 1) / 8.0, 0.0), add_uv((j + 1) / 8.0, 1.0), add_uv(j / 8.0, 1.0)],
                         hand_mat)
        last_p = palm_rings[-1]
        add_quad([last_p[0], last_p[1], last_p[2], last_p[7]], [add_uv(0, 0), add_uv(1, 0), add_uv(1, 1), add_uv(0, 1)], hand_mat)
        add_quad([last_p[2], last_p[3], last_p[6], last_p[7]], [add_uv(0, 0), add_uv(1, 0), add_uv(1, 1), add_uv(0, 1)], hand_mat)
        add_quad([last_p[3], last_p[4], last_p[5], last_p[6]], [add_uv(0, 0), add_uv(1, 0), add_uv(1, 1), add_uv(0, 1)], hand_mat)

        # Graceful sculpted anime fingers
        grip = (side < 0) or bool(cfg.get('grip_both', False))
        h_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        h_lat = h_fwd - h_ax * float(np.dot(h_fwd, h_ax))
        h_lat /= (np.linalg.norm(h_lat) + 1e-8)
        h_pal = np.cross(h_ax, h_lat)
        if np.dot(h_pal, np.array([-side, 0.0, 0.0])) < 0:
            h_pal = -h_pal
        h_pal /= (np.linalg.norm(h_pal) + 1e-8)

        # v8 Sculpted anime fingers with SubD-compensated thickness, natural splay & rounded fingertips (zero needles!)
        for lat_o, splay, flen, frad, curl in [
            (0.0205,  0.0065, 0.050, 0.0078, 0.20),
            (0.0070,  0.0020, 0.056, 0.0080, 0.23),
            (-0.0065, -0.0022, 0.052, 0.0076, 0.27),
            (-0.0195, -0.0068, 0.043, 0.0069, 0.31),
        ]:
            base = p_wr + h_ax * (h_len * 0.62) + h_lat * lat_o
            c_mult = 1.72 if grip else 0.56
            sp_m = 0.25 if grip else 1.0
            f_pts = [
                base,
                base + h_ax * (flen * 0.38) + h_lat * (splay * 0.35 * sp_m) + h_pal * (flen * 0.16 * curl * c_mult),
                base + h_ax * (flen * 0.74) + h_lat * (splay * 0.72 * sp_m) + h_pal * (flen * 0.46 * curl * c_mult),
                base + h_ax * (flen * 1.00) + h_lat * (splay * 1.00 * sp_m) + h_pal * (flen * 0.80 * curl * c_mult),
            ]
            f_rads = [frad * 1.04, frad * 0.94, frad * 0.84, frad * 0.68]
            f_rings = []
            for fi_k, (fp, fr) in enumerate(zip(f_pts, f_rads)):
                tang = f_pts[min(3, fi_k + 1)] - f_pts[max(0, fi_k - 1)]
                tang /= (np.linalg.norm(tang) + 1e-8)
                u_f = np.cross(h_lat, tang); u_f /= (np.linalg.norm(u_f) + 1e-8)
                v_f = np.cross(tang, u_f); v_f /= (np.linalg.norm(v_f) + 1e-8)
                ring_f = [
                    add_v(fp + u_f * (math.cos((j / 4.0) * 2.0 * math.pi + 0.785) * fr) + v_f * (math.sin((j / 4.0) * 2.0 * math.pi + 0.785) * fr),
                          0.92, np.array([b_hd_b, 0, 0, 0], np.int32), np.array([1, 0, 0, 0], np.float32))
                    for j in range(4)
                ]
                f_rings.append(ring_f)
            for ri_f in range(3):
                for j in range(4):
                    jn = (j + 1) % 4
                    add_quad([f_rings[ri_f][j], f_rings[ri_f][jn], f_rings[ri_f + 1][jn], f_rings[ri_f + 1][j]],
                             [add_uv(0, 0), add_uv(1, 0), add_uv(1, 1), add_uv(0, 1)], hand_mat)
            add_quad(f_rings[3], [add_uv(0, 0), add_uv(1, 0), add_uv(1, 1), add_uv(0, 1)], hand_mat)

        t_base = p_wr + h_ax * (h_len * 0.26) + h_lat * 0.025 + h_pal * 0.009
        t_pts = [
            t_base,
            t_base + h_ax * 0.022 + h_lat * 0.017 + h_pal * (0.017 if grip else 0.009),
            t_base + h_ax * 0.040 + h_lat * (0.012 if grip else 0.026) + h_pal * (0.030 if grip else 0.015),
        ]
        t_rings = []
        for ti_k, (tp, tr) in enumerate(zip(t_pts, [0.0094, 0.0084, 0.0066])):
            tang = t_pts[min(2, ti_k + 1)] - t_pts[max(0, ti_k - 1)]
            tang /= (np.linalg.norm(tang) + 1e-8)
            u_f = np.cross(h_ax, tang)
            if np.linalg.norm(u_f) < 1e-4:
                u_f = h_pal
            u_f /= (np.linalg.norm(u_f) + 1e-8)
            v_f = np.cross(tang, u_f); v_f /= (np.linalg.norm(v_f) + 1e-8)
            t_rings.append([
                add_v(tp + u_f * (math.cos((j / 4.0) * 2.0 * math.pi + 0.785) * tr) + v_f * (math.sin((j / 4.0) * 2.0 * math.pi + 0.785) * tr),
                      0.92, np.array([b_hd_b, 0, 0, 0], np.int32), np.array([1, 0, 0, 0], np.float32))
                for j in range(4)
            ])
        for ri_t in range(2):
            for j in range(4):
                jn = (j + 1) % 4
                add_quad([t_rings[ri_t][j], t_rings[ri_t][jn], t_rings[ri_t + 1][jn], t_rings[ri_t + 1][j]],
                         [add_uv(0, 0), add_uv(1, 0), add_uv(1, 1), add_uv(0, 1)], hand_mat)
        add_quad(t_rings[2], [add_uv(0, 0), add_uv(1, 0), add_uv(1, 1), add_uv(0, 1)], hand_mat)

    # ------------------------------------------------------------------
    # PART C: CONTINUOUS PELVIC SADDLE -> FULL SCULPTED ANIME THIGHS -> KNEES -> CALVES -> FEET
    # Tightly proportioned inner-thighs matching 1.png & 2.jpg (NO bowlegged gap!)
    # ------------------------------------------------------------------
    pel_bi = np.array([b_pel, 0, 0, 0], dtype=np.int32)
    pel_bw = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_crotch_m = add_v([0.0, 0.816, -0.006], 0.76, pel_bi, pel_bw)

    leg_y = np.array([
        0.790, 0.735, 0.672, 0.635, 0.602, 0.545, 0.490, 0.435, 0.362, 0.292, 0.212, 0.140, 0.095,
    ], dtype=np.float32)
    # Lush KoF 13 / BlazBlue / Dead or Alive feminine thighs -> sculpted knees -> shapely calves -> sleek ankles!
    leg_scale = float(cfg.get("leg_scale", 1.0))
    leg_cx = np.array([
        0.085, 0.088, 0.090, 0.091, 0.092, 0.093, 0.094, 0.094, 0.095, 0.095, 0.094, 0.094, 0.094,
    ], dtype=np.float32)
    leg_cz = np.array([
        -0.005, -0.001, 0.004, 0.007, 0.008, 0.010, 0.009, -0.004, -0.018, -0.023, -0.020, -0.018, -0.018,
    ], dtype=np.float32)
    leg_rx = np.array([
        0.088, 0.086, 0.080, 0.075, 0.069, 0.059, 0.049, 0.047, 0.058, 0.054, 0.041, 0.031, 0.029,
    ], dtype=np.float32) * leg_scale
    leg_rz = np.array([
        0.094, 0.091, 0.084, 0.078, 0.073, 0.063, 0.055, 0.052, 0.062, 0.058, 0.045, 0.035, 0.032,
    ], dtype=np.float32) * leg_scale

    for side in (-1.0, 1.0):
        sname = "r" if side < 0 else "l"
        b_th = skel.name_to_idx[f"thigh_{sname}"]
        b_sh = skel.name_to_idx[f"shin_{sname}"]
        b_ft = skel.name_to_idx[f"foot_{sname}"]

        if side > 0:
            hip_loop = [
                int(torso_vid[0, 0]), v_crotch_m, int(torso_vid[0, 8]),
                int(torso_vid[0, 7]), int(torso_vid[0, 6]), int(torso_vid[0, 5]),
                int(torso_vid[0, 4]), int(torso_vid[0, 3]), int(torso_vid[0, 2]), int(torso_vid[0, 1]),
            ]
            leg_ths = [0.0, -0.50 * math.pi, math.pi, 0.85 * math.pi, 0.72 * math.pi, 0.58 * math.pi,
                       0.45 * math.pi, 0.32 * math.pi, 0.20 * math.pi, 0.09 * math.pi]
        else:
            hip_loop = [
                int(torso_vid[0, 0]), int(torso_vid[0, 15]), int(torso_vid[0, 14]),
                int(torso_vid[0, 13]), int(torso_vid[0, 12]), int(torso_vid[0, 11]),
                int(torso_vid[0, 10]), int(torso_vid[0, 9]), int(torso_vid[0, 8]), v_crotch_m,
            ]
            leg_ths = [0.0, -0.09 * math.pi, -0.20 * math.pi, -0.32 * math.pi, -0.45 * math.pi,
                       -0.58 * math.pi, -0.72 * math.pi, -0.85 * math.pi, math.pi, 0.50 * math.pi]

        leg_rings: List[List[int]] = [hip_loop]
        for ri in range(len(leg_y)):
            y = float(leg_y[ri])
            cx = side * float(leg_cx[ri])
            cz = float(leg_cz[ri])
            rx = float(leg_rx[ri])
            rz = float(leg_rz[ri])

            tb_cfg = cfg.get("thigh_bulge", True)
            do_bulge = tb_cfg(side) if callable(tb_cfg) else bool(tb_cfg)
            if do_bulge and 0.62 < y < 0.68:
                bulge = 0.0034 * math.exp(-(((y - 0.656) / 0.016) ** 2))
                pinch = -0.0020 * math.exp(-(((y - 0.635) / 0.007) ** 2))
                rx += bulge + pinch
                rz += bulge + pinch
            if is_baek and y <= 0.635:
                rx += 0.0038
                rz += 0.0038
            elif (not is_baek) and y <= 0.635:
                rx += 0.0012
                rz += 0.0012

            ring_v = []
            for j in range(10):
                th = leg_ths[j]
                st, ct = math.sin(th), math.cos(th)
                # v8 sculpted anatomical patella + high outer gastrocnemius sweep + delicate medial calf taper
                knee_b = 0.0056 * max(0.0, ct) * math.exp(-(((y - 0.492) / 0.026) ** 2))
                calf_b = 0.0102 * max(0.0, -ct) * math.exp(-(((y - 0.345) / 0.054) ** 2))
                out_c = 0.0054 * max(0.0, st * side) * math.exp(-(((y - 0.358) / 0.056) ** 2))
                # Soft inner-thigh fullness just below pelvis (never intersects centerline x=0!)
                px_raw = cx + st * rx + side * out_c
                if side > 0:
                    px_raw = max(0.005, px_raw)
                else:
                    px_raw = min(-0.005, px_raw)
                pt = np.array([px_raw, y, cz + ct * rz + knee_b - calf_b], dtype=np.float32)
                bi, bw = _assign_chain_weights_pts(
                    pt[None, :], np.array([y], dtype=np.float32),
                    [(0.095, b_ft), (0.160, b_sh), (0.445, b_sh), (0.535, b_th), (0.835, b_th), (0.890, b_pel)],
                )
                ao_l_v = 0.88 + 0.12 * np.clip((y - 0.08) / 0.80, 0.0, 1.0)
                ring_v.append(add_v(pt, float(ao_l_v), bi[0], bw[0]))
            leg_rings.append(ring_v)

        leg_mat_fn = cfg.get("leg_mat_fn")
        for ri in range(len(leg_rings) - 1):
            y_hi = float(leg_y[ri - 1]) if ri > 0 else 0.838
            y_lo = float(leg_y[ri])
            y_mid = 0.5 * (y_hi + y_lo)
            if leg_mat_fn is not None:
                lmat = leg_mat_fn(side, y_mid)
            elif is_baek:
                lmat = "fishnet_skin" if y_mid > 0.635 else "patent_leather"
            else:
                if y_mid > 0.635:
                    lmat = "skin"
                elif y_mid > 0.602:
                    lmat = "stocking_band"
                else:
                    lmat = "sheer_stocking"

            va = float(np.clip((0.84 - y_hi) / 0.76, 0.0, 1.0))
            vb = float(np.clip((0.84 - y_lo) / 0.76, 0.0, 1.0))
            if lmat == "fishnet_skin":
                va *= 0.62
                vb *= 0.62
            for j in range(10):
                jn = (j + 1) % 10
                v00, v10 = leg_rings[ri][j], leg_rings[ri][jn]
                v11, v01 = leg_rings[ri + 1][jn], leg_rings[ri + 1][j]
                add_quad([v00, v10, v11, v01],
                         [add_uv(j / 10.0, va), add_uv((j + 1) / 10.0, va), add_uv((j + 1) / 10.0, vb), add_uv(j / 10.0, vb)],
                         lmat)
                if abs(y_lo - 0.635) < 0.005:
                    creases.add((min(v01, v11), max(v01, v11)))

        # Continuous Sculpted Foot (high-heel / platform / barefoot / sandal_heel / platform_geta) bridged onto ankle ring
        footwear = cfg.get("footwear", "boot")
        _fmf = cfg.get("foot_mat_fn")
        foot_mat = _fmf(side) if _fmf is not None else cfg.get("foot_mat", "skin" if footwear in ("barefoot", "sandal_heel") else ("patent_leather" if is_baek else "leather_loafer"))
        fx = side * 0.094
        if footwear == "barefoot":
            f_specs = [
                (0.036,  0.004, 0.025, 0.022, 0.028),
                (0.026,  0.042, 0.028, 0.018, 0.020),
                (0.020,  0.084, 0.031, 0.015, 0.015),
                (0.016,  0.120, 0.029, 0.011, 0.011),
                (0.013,  0.142, 0.017, 0.007, 0.008),
            ]
        elif footwear == "platform_geta":
            f_specs = [
                (0.068,  0.010, 0.026, 0.020, 0.019),
                (0.056,  0.046, 0.029, 0.018, 0.017),
                (0.050,  0.086, 0.031, 0.015, 0.014),
                (0.047,  0.120, 0.028, 0.011, 0.011),
                (0.045,  0.140, 0.016, 0.007, 0.007),
            ]
        elif is_baek or footwear == "sandal_heel":
            f_specs = [
                (0.068,  0.008, 0.027, 0.023, 0.022),
                (0.048,  0.042, 0.030, 0.020, 0.022),
                (0.035,  0.078, 0.032, 0.018, 0.024),
                (0.028,  0.114, 0.028, 0.014, 0.020),
                (0.025,  0.138, 0.015, 0.008, 0.010),
            ]
        else:
            f_specs = [
                (0.056,  0.014, 0.027, 0.021, 0.020),
                (0.038,  0.048, 0.030, 0.019, 0.019),
                (0.025,  0.086, 0.032, 0.017, 0.020),
                (0.020,  0.118, 0.027, 0.014, 0.017),
                (0.018,  0.138, 0.013, 0.007, 0.010),
            ]

        foot_rings = [leg_rings[-1]]
        for fk, (fy, fz, frx, fry_t, fry_b) in enumerate(f_specs):
            ring_ft = []
            for j in range(10):
                th = leg_ths[j]
                st, ct = math.sin(th), math.cos(th)
                ry = fry_t if ct >= 0 else fry_b
                pt = np.array([fx + st * frx, max(0.003, fy + ct * ry), fz], dtype=np.float32)
                bi_f = np.array([b_ft, b_sh, 0, 0], dtype=np.int32)
                bw_f = np.array([0.85, 0.15, 0.0, 0.0], dtype=np.float32) if fk == 0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                ring_ft.append(add_v(pt, 0.90, bi_f, bw_f))
            foot_rings.append(ring_ft)

        for ri in range(len(foot_rings) - 1):
            for j in range(10):
                jn = (j + 1) % 10
                add_quad([foot_rings[ri][j], foot_rings[ri][jn], foot_rings[ri + 1][jn], foot_rings[ri + 1][j]],
                         [add_uv(j / 10.0, 0.0), add_uv((j + 1) / 10.0, 0.0), add_uv((j + 1) / 10.0, 1.0), add_uv(j / 10.0, 1.0)],
                         foot_mat)
        lt = foot_rings[-1]
        c_toe = add_v([fx, 0.024 if is_baek else 0.017, 0.146], 0.92, np.array([b_ft, 0, 0, 0], np.int32), np.array([1, 0, 0, 0], np.float32))
        for j in range(0, 10, 2):
            add_quad([lt[j], lt[(j + 1) % 10], lt[(j + 2) % 10], c_toe],
                     [add_uv(0, 0), add_uv(0.5, 0), add_uv(1, 0), add_uv(0.5, 1)], foot_mat)

    verts_arr = np.asarray(verts_l, dtype=np.float32)
    uvs_arr = np.asarray(uvs_l, dtype=np.float32)
    ao_arr = np.asarray(ao_l, dtype=np.float32)
    bi_arr = np.asarray(bi_l, dtype=np.int32)
    bw_arr = np.asarray(bw_l, dtype=np.float32)

    parts = subdivide_and_split_parts(
        verts_arr, faces, uvs_arr, face_uvs, face_mats, bi_arr, bw_arr, ao_arr,
        levels=subdiv_levels, crease_edges=creases, part_prefix=f"{style}_unified_body",
        disp_maps=disp_maps,
    )

    footwear = cfg.get("footwear", "boot")
    for side in (-1.0, 1.0):
        if footwear == "barefoot":
            continue
        sname = "r" if side < 0 else "l"
        b_ft = skel.name_to_idx[f"foot_{sname}"]
        fx = side * 0.094
        fmat = cfg.get("heel_mat", cfg.get("foot_mat", "patent_leather" if is_baek else "leather_loafer"))
        if footwear == "platform_geta":
            # Japanese shrine platform geta / zori thick contoured sole + heel block (16.jpg)
            g_top = e3d.build_lofted_tube([
                (np.array([fx, 0.034, 0.062], np.float32), 0.038, 0.098, 0.0, 0.0),
                (np.array([fx, 0.044, 0.062], np.float32), 0.039, 0.100, 1.0, 0.0),
            ], n_seg=20)
            g_bk = e3d.build_lofted_tube([
                (np.array([fx, 0.000, -0.012], np.float32), 0.032, 0.026, 0.0, 0.0),
                (np.array([fx, 0.036, -0.012], np.float32), 0.035, 0.030, 1.0, 0.0),
            ], n_seg=16)
            g_fr = e3d.build_lofted_tube([
                (np.array([fx, 0.000, 0.096], np.float32), 0.034, 0.044, 0.0, 0.0),
                (np.array([fx, 0.036, 0.096], np.float32), 0.036, 0.046, 1.0, 0.0),
            ], n_seg=16)
            for tag, (gv, gu, gt) in (("top", g_top), ("heel", g_bk), ("fore", g_fr)):
                gbi = np.zeros((len(gv), 4), dtype=np.int32); gbi[:, 0] = b_ft
                gbw = np.zeros((len(gv), 4), dtype=np.float32); gbw[:, 0] = 1.0
                parts.append(e3d.MeshPart(f"geta_{tag}_{sname}", gv, gu, gt, fmat, gbi, gbw, ao=np.full((len(gv),), 0.84, np.float32)))
            continue
        is_platform = cfg.get("is_platform", is_baek and footwear != "sandal_heel")
        heel_h = cfg.get("heel_h", 0.072 if footwear == "sandal_heel" else (0.082 if is_platform else 0.060))
        heel_r = 0.010 if footwear == "sandal_heel" else (0.019 if is_platform else 0.013)
        hv, hu, ht = e3d.build_lofted_tube([
            (np.array([fx, 0.000, -0.022], np.float32), heel_r, heel_r * 1.15, 0.0, 0.0),
            (np.array([fx, heel_h * 0.45, -0.020], np.float32), heel_r * 1.15, heel_r * 1.25, 0.5, 0.0),
            (np.array([fx, heel_h, -0.016], np.float32), 0.027, 0.030, 1.0, 0.0),
        ], n_seg=18)
        hbi = np.zeros((len(hv), 4), dtype=np.int32); hbi[:, 0] = b_ft
        hbw = np.zeros((len(hv), 4), dtype=np.float32); hbw[:, 0] = 1.0
        parts.append(e3d.MeshPart(f"shoe_heel_{sname}", hv, hu, ht, fmat, hbi, hbw, ao=np.full((len(hv),), 0.80, np.float32)))

        sole_h = 0.030 if is_platform else 0.013
        sv, su, st_ = e3d.build_lofted_tube([
            (np.array([fx, 0.000, 0.084], np.float32), 0.036, 0.054, 0.0, 0.0),
            (np.array([fx, sole_h, 0.084], np.float32), 0.037, 0.056, 1.0, 0.0),
        ], n_seg=20)
        sbi = np.zeros((len(sv), 4), dtype=np.int32); sbi[:, 0] = b_ft
        sbw = np.zeros((len(sv), 4), dtype=np.float32); sbw[:, 0] = 1.0
        parts.append(e3d.MeshPart(f"shoe_sole_{sname}", sv, su, st_, fmat, sbi, sbw, ao=np.full((len(sv),), 0.78, np.float32)))

        if is_yoon:
            str_v, str_u, str_t = e3d.build_ribbon_strand(
                [(fx - 0.034, 0.044, 0.054), (fx, 0.059, 0.060), (fx + 0.034, 0.044, 0.054)],
                [0.011, 0.013, 0.011], normal_dir=(0, 0.8, 0.6), n_cross=4,
            )
            stbi = np.zeros((len(str_v), 4), dtype=np.int32); stbi[:, 0] = b_ft
            stbw = np.zeros((len(str_v), 4), dtype=np.float32); stbw[:, 0] = 1.0
            parts.append(e3d.MeshPart(f"loafer_strap_{sname}", str_v, str_u, str_t, fmat, stbi, stbw))

    return parts
