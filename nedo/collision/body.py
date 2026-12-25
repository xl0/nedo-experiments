# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

import numpy as np
import torch
import warp as wp
from trimesh.geometry import faces_to_edges
from trimesh.graph import connected_component_labels

from ..state import BodyContact, ContactPlanes
from ..warp_utils import KernelLauncher, device_from_torch, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    normal = wp.cross(ab, ac)
    area_sq = wp.length_sq(normal)
    if area_sq > 0.0:
        v = wp.dot(wp.cross(p - a, ac), normal) / area_sq
        w = wp.dot(wp.cross(ab, p - a), normal) / area_sq
        u = 1.0 - v - w
        if wp.min(wp.vec3(u, v, w)) >= 0.0:
            return a + v * ab + w * ac, wp.vec3(u, v, w)

    vertices = wp.matrix_from_rows(a, b, c)
    closest = a
    bary = wp.vec3(1.0, 0.0, 0.0)
    best = wp.length_sq(p - a)
    for i in range(3):
        j = (i + 1) % 3
        edge = vertices[j] - vertices[i]
        length_sq = wp.length_sq(edge)
        if length_sq > 0.0:
            t = wp.clamp(wp.dot(p - vertices[i], edge) / length_sq, 0.0, 1.0)
            point = vertices[i] + t * edge
            distance = wp.length_sq(p - point)
            if distance < best:
                best = distance
                closest = point
                bary = wp.vec3(0.0)
                bary[i] = 1.0 - t
                bary[j] = t
    return closest, bary


def _is_closed_component(faces: torch.Tensor) -> bool:
    """True iff every undirected edge has even incidence (no open boundary loops)."""
    if not len(faces):
        return True
    f = faces.detach().cpu().numpy().astype(np.int64, copy=False)
    e0 = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    e1 = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    u = np.minimum(e0, e1)
    v = np.maximum(e0, e1)
    stride = int(v.max()) + 1
    keys = np.sort(u * stride + v)
    first = np.empty(len(keys), dtype=bool)
    first[0] = True
    first[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(keys)))
    return bool(np.all((counts & 1) == 0))


def _components(faces):
    triangles = faces.detach().cpu().numpy()
    vertex_labels = connected_component_labels(faces_to_edges(triangles))
    groups = {}
    for index, label in enumerate(vertex_labels[triangles[:, 0]]):
        groups.setdefault(label, []).append(index)
    if len(groups) == 1:
        return [faces]
    return [torch.as_tensor(triangles[indices], device=faces.device) for indices in groups.values()]


@wp.struct
class BodyShape:
    mesh: wp.uint64
    faces: wp.array2d[wp.int32]


@wp.func
def _outside_bounds(point: wp.vec3, lo: wp.array2d[float], hi: wp.array2d[float],
                    comp: int, radius: float) -> bool:
    if radius <= 0.0 or lo.shape[0] == 0:
        return False
    return (point[0] < lo[comp, 0] - radius or point[0] > hi[comp, 0] + radius
            or point[1] < lo[comp, 1] - radius or point[1] > hi[comp, 1] + radius
            or point[2] < lo[comp, 2] - radius or point[2] > hi[comp, 2] + radius)


@wp.kernel
def _reset_bounds(lo: wp.array2d[float], hi: wp.array2d[float], comp_disp: wp.array[float]):
    c = wp.tid()
    for axis in range(3):
        lo[c, axis] = 1.0e30
        hi[c, axis] = -1.0e30
    comp_disp[c] = 0.0


@wp.kernel
def _add_body_accum(body_accum: wp.array[float], comp_disp: wp.array[float]):
    c = wp.tid()
    body_accum[c] = body_accum[c] + comp_disp[c]


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int c = -1;
    float px = 0.0f, py = 0.0f, pz = 0.0f, disp = 0.0f;
    if (i < n) {
        c = comp_ids.data[i];
        int v = vert_ids.data[i];
        wp::vec3 p = body.data[v];
        px = p[0]; py = p[1]; pz = p[2];
        if (track_disp) {
            wp::vec3 q = prev_body.data[v];
            float dx = px - q[0], dy = py - q[1], dz = pz - q[2];
            disp = sqrtf(dx * dx + dy * dy + dz * dz);
        }
    }
    int c0 = __shfl_sync(0xFFFFFFFFu, c, 0);
    bool same = (__all_sync(0xFFFFFFFFu, c == c0) != 0) && (c0 >= 0);
    if (same) {
        float lox = px, loy = py, loz = pz;
        float hix = px, hiy = py, hiz = pz;
        float md = disp;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lox = fminf(lox, __shfl_xor_sync(0xFFFFFFFFu, lox, off));
            loy = fminf(loy, __shfl_xor_sync(0xFFFFFFFFu, loy, off));
            loz = fminf(loz, __shfl_xor_sync(0xFFFFFFFFu, loz, off));
            hix = fmaxf(hix, __shfl_xor_sync(0xFFFFFFFFu, hix, off));
            hiy = fmaxf(hiy, __shfl_xor_sync(0xFFFFFFFFu, hiy, off));
            hiz = fmaxf(hiz, __shfl_xor_sync(0xFFFFFFFFu, hiz, off));
            md = fmaxf(md, __shfl_xor_sync(0xFFFFFFFFu, md, off));
        }
        if ((threadIdx.x & 31) == 0) {
            wp::atomic_min(lo, c0, 0, lox);
            wp::atomic_min(lo, c0, 1, loy);
            wp::atomic_min(lo, c0, 2, loz);
            wp::atomic_max(hi, c0, 0, hix);
            wp::atomic_max(hi, c0, 1, hiy);
            wp::atomic_max(hi, c0, 2, hiz);
            if (track_disp && md > 0.0f) wp::atomic_max(comp_disp, c0, md);
        }
    } else if (c >= 0) {
        wp::atomic_min(lo, c, 0, px);
        wp::atomic_min(lo, c, 1, py);
        wp::atomic_min(lo, c, 2, pz);
        wp::atomic_max(hi, c, 0, px);
        wp::atomic_max(hi, c, 1, py);
        wp::atomic_max(hi, c, 2, pz);
        if (track_disp && disp > 0.0f) wp::atomic_max(comp_disp, c, disp);
    }
#else
    if (i < n) {
        int c = comp_ids.data[i];
        int v = vert_ids.data[i];
        wp::vec3 p = body.data[v];
        wp::atomic_min(lo, c, 0, p[0]);
        wp::atomic_min(lo, c, 1, p[1]);
        wp::atomic_min(lo, c, 2, p[2]);
        wp::atomic_max(hi, c, 0, p[0]);
        wp::atomic_max(hi, c, 1, p[1]);
        wp::atomic_max(hi, c, 2, p[2]);
        if (track_disp) {
            wp::vec3 q = prev_body.data[v];
            float dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
            float disp = sqrtf(dx * dx + dy * dy + dz * dz);
            if (disp > 0.0f) wp::atomic_max(comp_disp, c, disp);
        }
    }
#endif
""")
def _accumulate_bounds_impl(i: wp.int32, n: wp.int32, track_disp: wp.int32,
                            body: wp.array[wp.vec3], prev_body: wp.array[wp.vec3],
                            vert_ids: wp.array[wp.int32], comp_ids: wp.array[wp.int32],
                            lo: wp.array2d[float], hi: wp.array2d[float],
                            comp_disp: wp.array[float]): ...


@wp.kernel(grid_stride=False)
def _accumulate_bounds(body: wp.array[wp.vec3], prev_body: wp.array[wp.vec3],
                       vert_ids: wp.array[wp.int32], comp_ids: wp.array[wp.int32],
                       lo: wp.array2d[float], hi: wp.array2d[float],
                       comp_disp: wp.array[float], track_disp: int, n: int):
    _accumulate_bounds_impl(wp.tid(), n, track_disp, body, prev_body, vert_ids, comp_ids, lo, hi, comp_disp)


PARITY_RAYS = 3  # rays that confirm an "inside", see `_query_inside_parity`


@wp.func_native(f"""
    float side = wp::mesh_query_inside_parity(mesh, point, wp::vec3(1.0f, 1.0f, 1.0f), 1, 0.1f);
    if (side > 0.0f) return side;
    return wp::mesh_query_inside_parity(mesh, point, wp::vec3(1.0f, 1.0f, 1.0f), {PARITY_RAYS}, 0.1f);
""")
def _query_inside_parity(mesh: wp.uint64, point: wp.vec3) -> float:
    """< 0 if `point` is inside the closed mesh: a ray from it crosses the surface an odd number of times, and so
    does the majority of `PARITY_RAYS` rays. One ray is not enough to say inside: where it passes through the
    edge two triangles share (within float rounding, a slab ~50 nm thick per collider edge) Warp counts both,
    and a vertex 24 cm below `crumple`'s lid was inside it for a step: its plane upside down, the barrier and
    the penalty pulling it there. (An outside is not checked: vertices inside a collider are rare, and three
    rays for every vertex cost the dancers 21 % of a step.)"""
    ...


@wp.func_native(r"""
    wp::Mesh m = wp::mesh_get(mesh_ids.data[c]);
    sizes.data[c * 3 + 0] = m.num_tris;
    sizes.data[c * 3 + 1] = m.bvh.max_nodes;
    sizes.data[c * 3 + 2] = m.bvh.num_leaf_nodes;
""")
def _read_bvh_sizes_impl(c: wp.int32, mesh_ids: wp.array[wp.uint64], sizes: wp.array[wp.int32]): ...


@wp.kernel
def _read_bvh_sizes(mesh_ids: wp.array[wp.uint64], sizes: wp.array[wp.int32]):
    _read_bvh_sizes_impl(wp.tid(), mesh_ids, sizes)


@wp.func_native(r"""
    int total_tris = tri_off.data[n_meshes];
    if (tid < total_tris) {
        int lo = 0, hi = n_meshes - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (tid < tri_off.data[mid + 1]) hi = mid;
            else lo = mid + 1;
        }
        int t = tid - tri_off.data[lo];
        wp::Mesh m = wp::mesh_get(mesh_ids.data[lo]);
        int i = m.indices.data[t * 3 + 0];
        int j = m.indices.data[t * 3 + 1];
        int k = m.indices.data[t * 3 + 2];
        wp::vec3 p = m.points.data[i];
        wp::vec3 q = m.points.data[j];
        wp::vec3 r = m.points.data[k];
        m.lowers[t] = wp::min(wp::min(p, q), r);
        m.uppers[t] = wp::max(wp::max(p, q), r);
    }
    int total_nodes = node_off.data[n_meshes];
    if (tid < total_nodes) {
        int lo = 0, hi = n_meshes - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (tid < node_off.data[mid + 1]) hi = mid;
            else lo = mid + 1;
        }
        int k = tid - node_off.data[lo];
        wp::Mesh m = wp::mesh_get(mesh_ids.data[lo]);
        if (m.bvh.node_counts) m.bvh.node_counts[k] = 0;
    }
""")
def _refit_prep_all_impl(tid: wp.int32, n_meshes: wp.int32,
                         mesh_ids: wp.array[wp.uint64],
                         tri_off: wp.array[wp.int32], node_off: wp.array[wp.int32]): ...


@wp.kernel
def _refit_prep_all(mesh_ids: wp.array[wp.uint64],
                    tri_off: wp.array[wp.int32], node_off: wp.array[wp.int32],
                    n_meshes: int):
    _refit_prep_all_impl(wp.tid(), n_meshes, mesh_ids, tri_off, node_off)


@wp.func_native(r"""
#if defined(__CUDA_ARCH__)
    int total_leaves = leaf_off.data[n_meshes];
    if (tid >= total_leaves) return;
    int lo = 0, hi = n_meshes - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tid < leaf_off.data[mid + 1]) hi = mid;
        else lo = mid + 1;
    }
    int index = tid - leaf_off.data[lo];
    wp::Mesh m = wp::mesh_get(mesh_ids.data[lo]);
    wp::BVH bvh = m.bvh;
    if (!bvh.node_lowers || !bvh.node_uppers || !bvh.node_parents || !bvh.node_counts
        || !bvh.primitive_indices || index >= bvh.num_leaf_nodes) {
        return;
    }
    const int* parents = bvh.node_parents;
    int* child_count = bvh.node_counts;
    const int* primitive_indices = bvh.primitive_indices;
    wp::BVHPackedNodeHalf* node_lowers = bvh.node_lowers;
    wp::BVHPackedNodeHalf* node_uppers = bvh.node_uppers;
    const wp::vec3* item_lowers = bvh.item_lowers;
    const wp::vec3* item_uppers = bvh.item_uppers;

    bool leaf = node_lowers[index].b;
    int parent = parents[index];
    if (leaf) {
        wp::BVHPackedNodeHalf& lower = node_lowers[index];
        wp::BVHPackedNodeHalf& upper = node_uppers[index];
        if (parent == -1 || !node_lowers[parent].b) {
            const int start = lower.i;
            const int end = upper.i;
            wp::bounds3 bound;
            for (int pc = start; pc < end; ++pc) {
                const int prim = primitive_indices[pc];
                bound.add_bounds(item_lowers[prim], item_uppers[prim]);
            }
            (wp::vec3&)lower = bound.lower;
            (wp::vec3&)upper = bound.upper;
        }
    } else {
        return;
    }

    for (;;) {
        parent = parents[index];
        if (parent == -1) return;
        __threadfence();
        int finished = atomicAdd(&child_count[parent], 1);
        if (finished == 1) {
            wp::BVHPackedNodeHalf& parent_lower = node_lowers[parent];
            wp::BVHPackedNodeHalf& parent_upper = node_uppers[parent];
            if (parent_lower.b) {
                int pp = parents[parent];
                if (pp == -1 || !node_lowers[pp].b) {
                    const int start = parent_lower.i;
                    const int end = parent_upper.i;
                    wp::bounds3 bound;
                    for (int pc = start; pc < end; ++pc) {
                        const int prim = primitive_indices[pc];
                        bound.add_bounds(item_lowers[prim], item_uppers[prim]);
                    }
                    (wp::vec3&)parent_lower = bound.lower;
                    (wp::vec3&)parent_upper = bound.upper;
                }
            } else {
                const int lc = parent_lower.i;
                const int rc = parent_upper.i;
                wp::vec3 ll = (wp::vec3&)(node_lowers[lc]);
                wp::vec3 lu = (wp::vec3&)(node_uppers[lc]);
                wp::vec3 rl = (wp::vec3&)(node_lowers[rc]);
                wp::vec3 ru = (wp::vec3&)(node_uppers[rc]);
                (wp::vec3&)parent_lower = wp::min(ll, rl);
                (wp::vec3&)parent_upper = wp::max(lu, ru);
            }
            index = parent;
        } else {
            return;
        }
    }
#endif
""")
def _refit_bvh_all_impl(tid: wp.int32, n_meshes: wp.int32,
                        mesh_ids: wp.array[wp.uint64], leaf_off: wp.array[wp.int32]): ...


@wp.kernel
def _refit_bvh_all(mesh_ids: wp.array[wp.uint64], leaf_off: wp.array[wp.int32], n_meshes: int):
    _refit_bvh_all_impl(wp.tid(), n_meshes, mesh_ids, leaf_off)


@wp.func
def contact_point(point: wp.vec3, current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                  faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float):
    result = wp.mesh_query_point_no_sign(mesh, point, max_dist)
    if not result.result:
        up = wp.vec3(0.0, 1.0, 0.0)
        return point - 1.0e8 * up, wp.vec3(0.0), wp.int64(-1), wp.vec3(0.0), up, max_dist
    face = result.face
    a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
    pa, pb, pc = next[a], next[b], next[c]
    u, v = result.u, result.v
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    relative = point - closest
    length = wp.length(relative)
    sign = _query_inside_parity(mesh, point)
    if length > 1.0e-7:
        normal = sign * (relative / length)
    else:
        normal = wp.normalize(wp.cross(pb - pa, pc - pa))
    motion = (pa - current[a]) * u + (pb - current[b]) * v + (pc - current[c]) * w
    return closest, motion, wp.int64(face), wp.vec3(u, v, w), normal, sign * length


@wp.func
def swept_plane(point: wp.vec3, closest: wp.vec3, motion: wp.vec3, normal: wp.vec3,
                current: wp.array[wp.vec3], next: wp.array[wp.vec3], faces: wp.array2d[wp.int32], mesh: wp.uint64):
    """The contact plane of a vertex at `point` at the start of a step, corrected for the collider's own motion.

    (`closest`, `motion`, `normal`) is the plane of the nearest surface at the collider's end pose (`mesh`, `next`).
    That is the wrong side of a thin collider that moved more than half its thickness into the vertex, or right
    over it. Carried back by the collider's motion the plane then lies in front of the vertex at the start of the
    step, which a vertex that was outside rules out. In that case the plane is the first face the vertex meets on
    its way relative to the collider, from `point + motion` (where it was, seen from the end pose) to `point`,
    facing where it came from. Left alone if it started inside the collider: there is no side to keep."""
    travel = wp.length(motion)
    if travel == 0.0 or wp.dot(point - closest + motion, normal) >= 0.0:
        return closest, motion, normal
    start = point + motion
    if _query_inside_parity(mesh, start) < 0.0:
        return closest, motion, normal
    hit = wp.mesh_query_ray(mesh, start, -motion / travel, travel)
    if not hit.result:
        return closest, motion, normal
    a, b, c = faces[hit.face, 0], faces[hit.face, 1], faces[hit.face, 2]
    pa, pb, pc = next[a], next[b], next[c]
    u, v = hit.u, hit.v
    w = 1.0 - u - v
    face_normal = wp.normalize(wp.cross(pb - pa, pc - pa))
    if wp.dot(face_normal, motion) < 0.0:
        face_normal = -face_normal
    face_point = u * pa + v * pb + w * pc
    face_motion = (pa - current[a]) * u + (pb - current[b]) * v + (pc - current[c]) * w
    # Another part of a collider that does not move as one (a limb in between) has not passed over the vertex
    # unless its own motion says so.
    if wp.dot(point + face_motion - face_point, face_normal) <= 0.0:
        return closest, motion, normal
    return face_point, face_motion, face_normal


@wp.func
def _tighten_radius(point: wp.vec3, next: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                    prev_face: wp.int32, max_dist: float):
    if prev_face >= 0 and prev_face < faces.shape[0]:
        pa = next[faces[prev_face, 0]]
        pb = next[faces[prev_face, 1]]
        pc = next[faces[prev_face, 2]]
        cl, _ = triangle_closest_point(pa, pb, pc, point)
        d_hint = wp.length(point - cl)
        return wp.min(max_dist, d_hint * 1.001 + 1.0e-4)
    return max_dist


@wp.func
def _cached_plane_query(
    idx: int,
    pt: wp.vec3,
    current: wp.array[wp.vec3],
    next: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    mesh: wp.uint64,
    comp: int,
    max_dist: float,
    probe_margin: float,
    bounds_lo: wp.array2d[float],
    bounds_hi: wp.array2d[float],
    cull_radius: float,
    body_accum: wp.array[float],
    comp_closed: wp.array[wp.int32],
    prev_faces: wp.array[wp.int32],
    cache_pos: wp.array[wp.vec3],
    cache_bacc: wp.array[float],
    cache_val: wp.array[float],
    points: wp.array[wp.vec3],
    motion: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    swept: int,
):
    """`swept` != 0: `pt` is the vertex at the start of the step that takes the collider from `current` to `next`,
    and the plane is put on the side the vertex is on (`swept_plane`)."""
    up = wp.vec3(0.0, 1.0, 0.0)
    pf = prev_faces[idx]
    if _outside_bounds(pt, bounds_lo, bounds_hi, comp, cull_radius):
        if pf != -2:
            points[idx] = pt - 1.0e8 * up
            motion[idx] = wp.vec3(0.0)
            normals[idx] = up
            prev_faces[idx] = wp.int32(-2)
        cache_val[idx] = 0.0
        return

    bacc = body_accum[comp]
    is_closed = comp_closed[comp] != 0
    sign_valid = False
    cached_sign = 1.0
    if pf != -1:
        cv = cache_val[idx]
        if cv != 0.0:
            bdiff = bacc - cache_bacc[idx]
            if bdiff >= 0.0:
                if bdiff > 0.0:
                    bdiff = bdiff * 1.0001 + 1.0e-5
                move = wp.length(pt - cache_pos[idx]) + bdiff
                if pf == -2:
                    if move < cv:
                        return
                elif is_closed:
                    if move < wp.abs(cv) * 0.995:
                        sign_valid = True
                        cached_sign = 1.0 if cv > 0.0 else -1.0

    if pf >= 0:
        search_r = _tighten_radius(pt, next, faces, pf, max_dist)
    else:
        search_r = max_dist + probe_margin
    res = wp.mesh_query_point_no_sign(mesh, pt, search_r)
    if not res.result:
        if pf != -2:
            points[idx] = pt - 1.0e8 * up
            motion[idx] = wp.vec3(0.0)
            normals[idx] = up
            prev_faces[idx] = wp.int32(-2)
        if pf < 0 and probe_margin > 0.0:
            cache_pos[idx] = pt
            cache_bacc[idx] = bacc
            cache_val[idx] = probe_margin * 0.995
        else:
            cache_val[idx] = 0.0
        return

    face = res.face
    a, b, d = faces[face, 0], faces[face, 1], faces[face, 2]
    pa, pb, pc = next[a], next[b], next[d]
    u, v = res.u, res.v
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    rel = pt - closest
    length = wp.length(rel)
    if length >= max_dist:
        if pf != -2:
            points[idx] = pt - 1.0e8 * up
            motion[idx] = wp.vec3(0.0)
            normals[idx] = up
            prev_faces[idx] = wp.int32(-2)
        cache_pos[idx] = pt
        cache_bacc[idx] = bacc
        cache_val[idx] = (length - max_dist) * 0.995
        return

    prev_faces[idx] = wp.int32(face)
    moved = (pa - current[a]) * u + (pb - current[b]) * v + (pc - current[d]) * w
    normal = wp.normalize(wp.cross(pb - pa, pc - pa))
    if length > 1.0e-7:
        if sign_valid:
            sign = cached_sign
        else:
            sign = _query_inside_parity(mesh, pt)
        normal = sign * (rel / length)
        cache_pos[idx] = pt
        cache_bacc[idx] = bacc
        cache_val[idx] = sign * length
    else:
        cache_val[idx] = 0.0
    if swept != 0:
        closest, moved, normal = swept_plane(pt, closest, moved, normal, current, next, faces, mesh)
    points[idx] = closest
    motion[idx] = moved
    normals[idx] = normal


@wp.kernel
def _closest_planes_cached(
    candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float, probe_margin: float,
    bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
    body_accum: wp.array[float], comp_closed: wp.array[wp.int32],
    prev_faces: wp.array[wp.int32], cache_pos: wp.array[wp.vec3],
    cache_bacc: wp.array[float], cache_val: wp.array[float],
    points: wp.array[wp.vec3], motion: wp.array[wp.vec3], normals: wp.array[wp.vec3], swept: int,
):
    i = wp.tid()
    _cached_plane_query(
        i, candidate[i], current, next, faces, mesh, 0, max_dist, probe_margin,
        bounds_lo, bounds_hi, cull_radius, body_accum, comp_closed,
        prev_faces, cache_pos, cache_bacc, cache_val, points, motion, normals, swept,
    )


@wp.kernel
def _component_contacts_cached(
    candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
    shapes: wp.array[BodyShape], n_comp: int, max_dist: float, probe_margin: float,
    bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
    body_accum: wp.array[float], comp_closed: wp.array[wp.int32],
    prev_faces: wp.array[wp.int32], cache_pos: wp.array[wp.vec3],
    cache_bacc: wp.array[float], cache_val: wp.array[float],
    points: wp.array[wp.vec3], motion: wp.array[wp.vec3], normals: wp.array[wp.vec3], swept: int,
):
    i, c = wp.tid()
    idx = i * n_comp + c
    shape = shapes[c]
    _cached_plane_query(
        idx, candidate[i], current, next, shape.faces, shape.mesh, c, max_dist, probe_margin,
        bounds_lo, bounds_hi, cull_radius, body_accum, comp_closed,
        prev_faces, cache_pos, cache_bacc, cache_val, points, motion, normals, swept,
    )


@wp.kernel
def _closest_planes(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                    faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float,
                    bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
                    prev_faces: wp.array[wp.int32],
                    points: wp.array[wp.vec3], motion: wp.array[wp.vec3], normals: wp.array[wp.vec3]):
    i = wp.tid()
    pt = candidate[i]
    if _outside_bounds(pt, bounds_lo, bounds_hi, 0, cull_radius):
        up = wp.vec3(0.0, 1.0, 0.0)
        points[i] = pt - 1.0e8 * up
        motion[i] = wp.vec3(0.0)
        normals[i] = up
        return
    search_r = max_dist
    has_cache = prev_faces.shape[0] > 0
    if has_cache:
        search_r = _tighten_radius(pt, next, faces, prev_faces[i], max_dist)
    p, d, face, _weights, n, _gap = contact_point(pt, current, next, faces, mesh, search_r)
    if has_cache:
        prev_faces[i] = wp.int32(face)
    points[i] = p
    motion[i] = d
    normals[i] = n


@wp.kernel
def _closest(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
             faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float, swept: int,
             points: wp.array[wp.vec3], motion: wp.array[wp.vec3], ids: wp.array[wp.int64],
             bary: wp.array[wp.vec3], normals: wp.array[wp.vec3], clearance: wp.array[float]):
    i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[i], current, next, faces, mesh, max_dist)
    if swept != 0 and face >= wp.int64(0):
        p, d, n = swept_plane(candidate[i], p, d, n, current, next, faces, mesh)
    points[i] = p
    motion[i] = d
    ids[i] = face
    bary[i] = weights
    normals[i] = n
    clearance[i] = gap


@wp.kernel
def _component_contacts(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3],
                        next: wp.array2d[wp.vec3], shapes: wp.array[BodyShape], shape_count: int, max_dist: float,
                        bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
                        prev_faces: wp.array3d[wp.int32],
                        points: wp.array3d[wp.vec3], motion: wp.array3d[wp.vec3],
                        normals: wp.array3d[wp.vec3], swept: int):
    row, i, component = wp.tid()
    pt = candidate[row, i]
    if _outside_bounds(pt, bounds_lo, bounds_hi, component, cull_radius):
        up = wp.vec3(0.0, 1.0, 0.0)
        points[row, i, component] = pt - 1.0e8 * up
        motion[row, i, component] = wp.vec3(0.0)
        normals[row, i, component] = up
        return
    shape = shapes[row * shape_count + component]
    search_r = max_dist
    has_cache = prev_faces.shape[0] > 0
    if has_cache:
        search_r = _tighten_radius(pt, next[row], shape.faces, prev_faces[row, i, component], max_dist)
    p, d, face, _weights, n, _gap = contact_point(pt, current[row], next[row],
                                                  shape.faces, shape.mesh, search_r)
    if swept != 0 and face >= wp.int64(0):
        p, d, n = swept_plane(pt, p, d, n, current[row], next[row], shape.faces, shape.mesh)
    if has_cache:
        prev_faces[row, i, component] = wp.int32(face)
    points[row, i, component] = p
    motion[row, i, component] = d
    normals[row, i, component] = n


BARRIER_GAP = 0.1  # how close the barrier lets a vertex come to a contact plane, in contact radii
BARRIER_YIELD = 2.0  # edge length over rest length beyond which the barrier lets the edge's vertices go


@wp.kernel
def mark_let_go(positions: wp.array[wp.vec3], edges: wp.array2d[wp.int64], rest_length: wp.array[float],
                cloth: wp.array[wp.uint8], limit: float,
                points: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], through: int,
                exempt: wp.array[wp.uint8]):
    """exempt[v] = 1 for both vertices of every cloth edge that is longer than `limit` rest lengths or, with
    `through` != 0, that a collider has got through: the barrier lets them go for the step.
    The barrier is per vertex, so a collider feature thinner than the cloth's cells gets between vertices (fingers
    through a skirt). Held on both sides of it the cloth stays caught and is stretched (ballet: 1 run in 16 ended
    with 680 edges beyond 2 rest lengths; two layers on a dancer: one edge 125 times). Let go, the penalty alone
    lets them back through, as it always did.
    "Got through": the two ends have contact planes of one collider component that face away from each other
    (normals more than 120 degrees apart: not the two faces at a box's edge, where cloth lies around a corner),
    and each end is behind the other's plane, so that part of the collider lies between them. With the pairs of
    `edge_planes` (`solver.barrier_pairs`) such edges are held off the part instead, and `through` is 0.
    The stretch rule stays with them: a hand that moves 10 mm per step into a skirt is followed by the vertices it
    pushes but, at 5 iterations, not by the cloth around them; held regardless, 4-13 thousand of `ballet`'s edges
    were beyond 2 rest lengths at once in 8 of 8 runs.
    `cloth[v]` != 0: v is a vertex of the cloth. Solids are not let go: nothing gets through them, and a corner
    hitting a soft ball stretches its surface beyond the limit."""
    e = wp.tid()
    a, b = int(edges[e, 0]), int(edges[e, 1])
    if cloth[a] == wp.uint8(0) or cloth[b] == wp.uint8(0):
        return
    xa, xb = positions[a], positions[b]
    go = int(wp.length(xb - xa) > limit * rest_length[e])
    if through != 0:
        for shape in range(points.shape[1]):
            na, nb = normals[a, shape], normals[b, shape]
            if (wp.dot(na, nb) < -0.5 and wp.dot(xb - points[a, shape], na) < 0.0
                    and wp.dot(xa - points[b, shape], nb) < 0.0):
                go = 1
    if go != 0:
        exempt[a] = wp.uint8(1)
        exempt[b] = wp.uint8(1)


PAIR_SLOTS = 8  # edge and corner pairs a vertex can be held by (`edge_planes`)
PAIR_MARGIN = 0.5  # how far beside a collider edge or corner an edge or face still counts as on it, in contact radii
# An edge or corner pair is listed for a step from this distance, in contact radii. A trade: cloth that the solve
# moves farther than this past its start guess in one step is cut for that step and put back at the next (0.2 kg
# plate dropped on a sheet: 12 crossings for a few frames in 1 run of 4). Listed from one edge length instead
# (2-5 radii) that plate never cut, but fast thin parts hooked cloth they otherwise pass (`ballet`: 4 runs of 8
# ended caught instead of 1; `franka`: edges left beyond 2 rest lengths in the grasp in 4 runs of 6, one torn).
PAIR_REACH = 1.0
# Which collider edges and corners count (`collider_frames`): edges whose faces meet at more than 20 degrees (the
# cosine of the angle between their normals), corners whose faces fall away from the outward direction by more than
# 15 degrees. A cloth edge of length L, its ends held off the faces, dips at most L / 2 sin(10 degrees) = 0.09 L
# into a blunter edge, a face at most L / sqrt(3) tan(15 degrees) = 0.15 L onto a blunter corner; and a part all
# of whose edges are blunter has 18 sides or more around, so that it is thinner than a cloth cell only if its own
# edges are shorter than 0.17 of the cell's. Smooth meshes stay as they were.
PAIR_SHARP = 0.94
PAIR_POINTED = 0.966
_SHARP_FOR_SEARCH, _POINTED_FOR_SEARCH = 0.985, 0.991  # 10 and 7.5 degrees (`BodyContactQuery.features`)
_PAIR_VECTORS = ("points", "axis", "first", "second", "normals", "displacement")


@wp.struct
class PairPlanes:
    """The collider barrier at the collider's convex edges and corners, where one plane per vertex and collider
    component, laid once per step, is not enough: per vertex up to `points.shape[1]` pairs (`edge_planes` lists
    them for a step). For slot < count[i], three kinds:
    - one of the vertex's edges with a collider edge (partner >= 0, other = -1), one of its faces with a collider
      corner (partner, other >= 0): the barrier keeps them apart (`hold_outside_planes`). partner, other: the
      other vertices of the edge or face, counted from base[i] (the first vertex of i's mesh where several are
      held back to back; empty = 0);
    - the vertex itself at a collider edge (partner = -1): its plane for that collider component is laid anew for
      every position, as the plane of the edge's face it is farther in front of (`rim_planes`), so that it can
      go around the edge within a step.
    Fields:
    - points: a point of the collider edge, or the corner, at the end of the step; `displacement`: its motion over
      the step; `component`: its collider component;
    - edge: axis (unit) and extent [m] from `points`, and the outward normals `first`, `second` of the collider's
      two faces there. Corner: `axis` = the collider's outward direction at it;
    - normals: an edge or corner pair's plane at the last hold, through `points` (zero: the pair did not ask for
      one). Vertex i was held the barrier's gap in front of it; `load` [N]: what it carried at the last
      `release_held`.
    Empty arrays = none."""
    count: wp.array[wp.int32]
    base: wp.array[wp.int32]
    partner: wp.array2d[wp.int32]
    other: wp.array2d[wp.int32]
    points: wp.array2d[wp.vec3]
    axis: wp.array2d[wp.vec3]
    extent: wp.array2d[float]
    first: wp.array2d[wp.vec3]
    second: wp.array2d[wp.vec3]
    normals: wp.array2d[wp.vec3]
    displacement: wp.array2d[wp.vec3]
    component: wp.array2d[wp.int32]
    load: wp.array2d[float]


def allocate_pair_planes(vertices: int, device, slots: int = PAIR_SLOTS):
    """`PairPlanes` for `vertices` vertices of one mesh (0 = none) and the tensors it is made of, by field name."""
    tensors = {name: torch.zeros((vertices, slots, 3), device=device) for name in _PAIR_VECTORS}
    tensors.update({name: torch.zeros((vertices, slots), dtype=torch.int32, device=device)
                    for name in ("partner", "other", "component")})
    tensors.update(count=torch.zeros(vertices, dtype=torch.int32, device=device),
                   base=torch.zeros(0, dtype=torch.int32, device=device),
                   extent=torch.zeros((vertices, slots), device=device),
                   load=torch.zeros((vertices, slots), device=device))
    return pair_plane_struct(tensors), tensors


def pair_plane_struct(tensors) -> PairPlanes:
    planes = PairPlanes()
    for name, tensor in tensors.items():
        setattr(planes, name, from_torch(tensor, dtype=wp.vec3 if name in _PAIR_VECTORS else None))
    return planes


@wp.struct
class ColliderFeatures:
    """The edges and corners of a collider mesh that a cloth edge or face can rest on (`collider_features`)."""
    # (edges, 4): the ends c, d and the third vertices o1, o2 of its two faces (c, d, o1) and (d, c, o2), wound
    # outwards
    edges: wp.array2d[wp.int32]
    edge_component: wp.array[wp.int32]
    # (faces, 3): the edges / vertices this face answers for in a query that finds faces (-1: another face does,
    # or it is none: an edge with other than two faces, a vertex whose faces do not close a ring around it)
    face_edges: wp.array2d[wp.int32]
    face_corners: wp.array2d[wp.int32]
    # the neighbours of vertex p in order around it, counterclockwise from outside: ring[ring_start[p]:ring_start[p + 1]]
    ring_start: wp.array[wp.int32]
    ring: wp.array[wp.int32]
    vertex_component: wp.array[wp.int32]
    # Per step (`collider_frames`), at the collider's pose at the end of the step. A sharp convex edge: its length
    # `extent` from its first end along the unit `axis`, and the outward normals `first`, `second` of its faces;
    # extent 0: flat, blunt or a valley. A pointed convex corner: the collider's outward direction there (unit);
    # zero: not one.
    extent: wp.array[float]
    axis: wp.array[wp.vec3]
    first: wp.array[wp.vec3]
    second: wp.array[wp.vec3]
    outward: wp.array[wp.vec3]


@wp.kernel
def collider_frames(next: wp.array[wp.vec3], collider: ColliderFeatures, sharp: float, pointed_limit: float):
    """Once per step, for collider edge k and collider vertex k: whether a cloth edge or face can be held by it
    (`sharp`, `pointed_limit`: the cosines `PAIR_SHARP`, `PAIR_POINTED`), and its frame at the collider's pose `next`
    (`ColliderFeatures`). Edges and corners inside another component count like any other (a gripper finger made
    of overlapping boxes has a third of its edges inside the next box; leaving those out changed nothing in
    `franka`)."""
    k = wp.tid()
    if k < collider.edges.shape[0]:
        c1 = next[collider.edges[k, 0]]
        axis = next[collider.edges[k, 1]] - c1
        length = wp.length(axis)
        extent = float(0.0)
        if length > 0.0:
            axis = axis / length
            side = next[collider.edges[k, 3]] - c1
            first = wp.normalize(wp.cross(axis, next[collider.edges[k, 2]] - c1))
            second = wp.normalize(wp.cross(side, axis))
            if wp.dot(first, second) < sharp and wp.dot(first, side) < 0.0:  # sharp, and no valley
                extent = length
                collider.axis[k] = axis
                collider.first[k] = first
                collider.second[k] = second
        collider.extent[k] = extent
    if k < collider.outward.shape[0]:
        start, stop = collider.ring_start[k], collider.ring_start[k + 1]
        p1 = next[k]
        outward = wp.vec3(0.0)
        for m in range(start, stop):
            following = m + 1
            if following == stop:
                following = start
            outward += wp.cross(next[collider.ring[m]] - p1, next[collider.ring[following]] - p1)
        result = wp.vec3(0.0)
        if wp.length_sq(outward) > 0.0:
            outward = wp.normalize(outward)
            # pointed: every face at it falls away from `outward`, one of them by more than the limit; convex: all
            # its edges lead behind the plane through it
            pointed = float(1.0)
            behind = int(1)
            for m in range(start, stop):
                following = m + 1
                if following == stop:
                    following = start
                spoke = next[collider.ring[m]] - p1
                face = wp.cross(spoke, next[collider.ring[following]] - p1)
                if wp.length_sq(face) > 0.0:
                    pointed = wp.min(pointed, wp.dot(wp.normalize(face), outward))
                if wp.dot(spoke, outward) > 0.0:
                    behind = 0
            if behind == 1 and pointed < pointed_limit:
                result = outward
        collider.outward[k] = result


def collider_features(faces: torch.Tensor, body: torch.Tensor, vertex_component: torch.Tensor):
    """`ColliderFeatures` of the collider mesh `faces` (F, 3) over vertices at `body` (only to tell which way each
    component is wound: its signed volume), and the tensors it holds."""
    device = faces.device
    triangles = faces.cpu().numpy().astype(np.int64)
    component = vertex_component.cpu().numpy().astype(np.int64)
    points = body.double().cpu().numpy()
    points = points - points.mean(0)
    count, vertices = len(triangles), len(points)
    corners = points[triangles]
    volume = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2]))
    face_component = component[triangles[:, 0]]
    outward = np.bincount(face_component, weights=volume, minlength=int(component.max()) + 1) > 0
    triangles = np.where(outward[face_component][:, None], triangles, triangles[:, ::-1])

    # half-edges tail -> head with the face's third vertex, slot by slot
    tail = triangles.T.reshape(-1)
    head = triangles[:, [1, 2, 0]].T.reshape(-1)
    third = triangles[:, [2, 0, 1]].T.reshape(-1)
    face = np.tile(np.arange(count), 3)
    slot = np.repeat(np.arange(3), count)
    key = tail * vertices + head
    order = np.argsort(key, kind="stable")
    ordered = key[order]
    repeated = ordered[1:] == ordered[:-1]
    single = ~(np.concatenate(([False], repeated)) | np.concatenate((repeated, [False])))

    def find(keys):
        """Row of the half-edge with each key, -1 if there is none or more than one."""
        at = np.minimum(np.searchsorted(ordered, keys), len(ordered) - 1)
        return np.where((ordered[at] == keys) & single[at], order[at], -1)

    twin = find(head * vertices + tail)
    own = np.flatnonzero((tail < head) & (twin >= 0) & (find(key) >= 0))
    edges = np.stack((tail[own], head[own], third[own], third[twin[own]]), 1)
    face_edges = np.full((count, 3), -1, dtype=np.int64)
    face_edges[face[own], slot[own]] = np.arange(len(own))

    # the ring around each vertex: face (i, j, k) leads from neighbour j to neighbour k
    following = find(tail * vertices + third)
    first = np.full(vertices, -1, dtype=np.int64)
    first[tail[::-1]] = np.arange(len(tail))[::-1]
    degree = np.bincount(tail, minlength=vertices)
    ring = np.full((vertices, max(int(degree.max()), 1)), -1, dtype=np.int64)
    rows = first.copy()
    closed = (first >= 0) & (degree >= 3)
    for step in range(ring.shape[1]):
        active = closed & (step < degree)
        ring[active, step] = head[rows[active]]
        rows[active] = following[rows[active]]
        closed &= rows >= 0
    closed &= rows == first
    kept = closed[:, None] & (np.arange(ring.shape[1])[None] < degree[:, None])
    ring_start = np.concatenate(([0], np.cumsum(np.where(closed, degree, 0))))
    seen, where = np.unique(triangles.reshape(-1), return_index=True)
    face_corners = np.full((count, 3), -1, dtype=np.int64)
    face_corners[where[closed[seen]] // 3, where[closed[seen]] % 3] = seen[closed[seen]]

    tensors = {name: torch.as_tensor(np.ascontiguousarray(values), dtype=torch.int32, device=device)
               for name, values in (("edges", edges), ("edge_component", component[edges[:, 0]]),
                                    ("face_edges", face_edges), ("face_corners", face_corners),
                                    ("ring_start", ring_start), ("ring", ring[kept]),
                                    ("vertex_component", component))}
    features = ColliderFeatures()
    for name, tensor in tensors.items():
        setattr(features, name, from_torch(tensor))
    tensors["extent"] = torch.zeros(len(edges), device=device)
    features.extent = from_torch(tensors["extent"])
    for name, count in (("axis", len(edges)), ("first", len(edges)), ("second", len(edges)), ("outward", vertices)):
        tensors[name] = torch.zeros((count, 3), device=device)
        setattr(features, name, from_torch(tensors[name], dtype=wp.vec3))
    return features, tensors


@wp.struct
class SurfaceRings:
    """The edges and faces at each vertex of the deformable surface (`surface_rings`): vertex i has the edges
    edge_ids[edge_start[i]:edge_start[i + 1]] of `edges` and the faces face_ids[face_start[i]:...] of `faces`."""
    edges: wp.array2d[wp.int32]
    faces: wp.array2d[wp.int32]
    edge_start: wp.array[wp.int32]
    edge_ids: wp.array[wp.int32]
    face_start: wp.array[wp.int32]
    face_ids: wp.array[wp.int32]


def surface_rings(faces: torch.Tensor, vertices: int):
    """`SurfaceRings` of the triangles `faces` (F, 3) over `vertices` vertices, and the tensors it holds."""
    triangles = faces.cpu().numpy().astype(np.int64)
    edges = np.unique(np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])),
                              axis=1), axis=0)

    def incident(primitives):
        ends = primitives.reshape(-1)
        ids = np.repeat(np.arange(len(primitives)), primitives.shape[1])
        return (np.concatenate(([0], np.cumsum(np.bincount(ends, minlength=vertices)))),
                ids[np.argsort(ends, kind="stable")])

    edge_start, edge_ids = incident(edges)
    face_start, face_ids = incident(triangles)
    tensors = {name: torch.as_tensor(np.ascontiguousarray(values), dtype=torch.int32, device=faces.device)
               for name, values in (("edges", edges), ("faces", triangles), ("edge_start", edge_start),
                                    ("edge_ids", edge_ids), ("face_start", face_start), ("face_ids", face_ids))}
    rings = SurfaceRings()
    for name, tensor in tensors.items():
        setattr(rings, name, from_torch(tensor))
    return rings, tensors


@wp.func
def rim_plane(i: int, component: int, x: wp.vec3, pairs: PairPlanes):
    """For vertex i at x, if it is at convex edges of collider component `component` (`PairPlanes`, partner = -1):
    of the planes of those edges' faces, the one x is farthest in front of, as (True, a point of it, its normal,
    the motion of that point over the step); (False, ...) if it is at none. At one edge that is the face x is
    over; at a corner, where several edges meet, likewise. Where the collider is convex this is its nearest face,
    measured as the distance to the face's plane (beyond a 90 degree edge that is up to 1 / sqrt(2) of the
    distance to the edge)."""
    at = int(-1)
    second = int(0)
    clear = float(-1.0e30)
    if pairs.count.shape[0] > 0:
        for slot in range(pairs.count[i]):
            if pairs.partner[i, slot] < 0 and pairs.component[i, slot] == component:
                offset = x - pairs.points[i, slot]
                if wp.dot(offset, pairs.first[i, slot]) > clear:
                    clear = wp.dot(offset, pairs.first[i, slot])
                    at = slot
                    second = 0
                if wp.dot(offset, pairs.second[i, slot]) > clear:
                    clear = wp.dot(offset, pairs.second[i, slot])
                    at = slot
                    second = 1
    if at < 0:
        return False, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
    normal = wp.where(second == 1, pairs.second[i, at], pairs.first[i, at])
    return True, pairs.points[i, at], normal, pairs.displacement[i, at]


@wp.func
def rim_planes(i: int, x: wp.vec3, pairs: PairPlanes,
               points: wp.array2d[wp.vec3], displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3]):
    """Lays vertex i's plane per collider component anew for its position x where it is at a convex collider edge
    (`rim_plane`); the others stay as the step's body query left them. Called where the planes are first read in
    an iteration (the energy gradient), by the vertex's own thread only."""
    if pairs.count.shape[0] == 0 or pairs.count[i] == 0:
        return
    for shape in range(points.shape[1]):
        found, point, normal, motion = rim_plane(i, shape, x, pairs)
        if found:
            points[i, shape] = point
            normals[i, shape] = normal
            displacement[i, shape] = motion


_SlotSlack = wp.types.vector(length=PAIR_SLOTS, dtype=float)


@wp.func
def _add_pair(i: int, partner: int, other: int, point: wp.vec3, axis: wp.vec3, extent: float,
              first: wp.vec3, second: wp.vec3, motion: wp.vec3, component: int, slack: float,
              slacks: _SlotSlack, pairs: PairPlanes):
    """One more pair for vertex i (fields as in `PairPlanes`); `slack`: how far it is from binding. When the slots
    are full, the pairs farthest from binding go. Returns the slots' slacks."""
    kept = slacks
    used = pairs.count[i]
    slot = int(used)
    if used == pairs.points.shape[1]:
        slot = int(0)
        for filled in range(1, used):
            if kept[filled] > kept[slot]:
                slot = filled
        if slack >= kept[slot]:
            return kept
    else:
        pairs.count[i] = used + 1
    kept[slot] = slack
    pairs.partner[i, slot] = partner
    pairs.other[i, slot] = other
    pairs.points[i, slot] = point
    pairs.axis[i, slot] = axis
    pairs.extent[i, slot] = extent
    pairs.first[i, slot] = first
    pairs.second[i, slot] = second
    pairs.normals[i, slot] = wp.vec3(0.0)
    pairs.displacement[i, slot] = motion
    pairs.component[i, slot] = component
    pairs.load[i, slot] = 0.0
    return kept


@wp.func
def _across(a: wp.vec3, b: wp.vec3, c: wp.vec3, axis: wp.vec3, length: float, pad: float):
    """Whether edge a b lies across the edge from c along the unit `axis` over `length`, seen along the direction
    normal to both: the feet of their common normal are on both edges, to within `pad`."""
    edge = b - a
    offset = a - c
    edge_sq = wp.dot(edge, edge)
    cosine = wp.dot(edge, axis)
    sine_sq = edge_sq - cosine * cosine
    if sine_sq <= 4.0e-4 * edge_sq:  # parallel to within a degree
        return False
    s = (cosine * wp.dot(axis, offset) - wp.dot(edge, offset)) / sine_sq
    t = (edge_sq * wp.dot(axis, offset) - cosine * wp.dot(edge, offset)) / sine_sq
    margin = pad / wp.sqrt(edge_sq)
    return s >= -margin and s <= 1.0 + margin and t >= -pad and t <= length + pad


@wp.func
def _crosses(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Whether the segment p q passes through the triangle a b c."""
    along = q - p
    ab = b - a
    ac = c - a
    h = wp.cross(along, ac)
    det = wp.dot(ab, h)
    if det == 0.0:
        return False
    offset = p - a
    u = wp.dot(offset, h) / det
    if u < 0.0 or u > 1.0:
        return False
    g = wp.cross(offset, ab)
    v = wp.dot(along, g) / det
    if v < 0.0 or u + v > 1.0:
        return False
    t = wp.dot(ac, g) / det
    return t >= 0.0 and t <= 1.0


@wp.func
def _edge_pair_normal(a: wp.vec3, b: wp.vec3, point: wp.vec3, axis: wp.vec3, extent: float,
                      first: wp.vec3, second: wp.vec3, margin: float):
    """Normal of the plane that keeps edge a b off the collider edge from `point` along the unit `axis` over
    `extent`, whose two faces have the outward normals `first` and `second`: of the planes through the collider
    edge that have the collider behind them, the one a b is farthest in front of (or least behind). Three can be
    it: the planes of the two faces, and the plane parallel to a b if the faces are behind it (both ends of a b
    are then equally far from it: the edge is moved out as a whole, along the two edges' common normal).
    An edge in front of any of them is clear of the collider's edge, so cloth that lies on one face is not pushed
    for being behind the plane of the other.
    Zero if a b does not lie across the collider edge (`_across`: over the faces the ends' own planes do, beside
    the edge's ends its neighbours and the corners)."""
    if not _across(a, b, point, axis, extent, margin):
        return wp.vec3(0.0)
    best = first
    clear = _edge_clear(first, a, b, point)
    if _edge_clear(second, a, b, point) > clear:
        best = second
        clear = _edge_clear(second, a, b, point)
    normal = wp.cross(axis, b - a)
    size = wp.length(normal)
    if size >= 1.0e-9:
        normal = normal / size
        if wp.dot(normal, first + second) < 0.0:
            normal = -normal
        # the faces leave the edge along first x axis and axis x second
        if (wp.dot(normal, wp.cross(first, axis)) <= 0.0 and wp.dot(normal, wp.cross(axis, second)) <= 0.0
                and wp.dot(normal, a - point) > clear):
            best = normal
    return best


@wp.func
def _edge_clear(normal: wp.vec3, a: wp.vec3, b: wp.vec3, point: wp.vec3):
    return wp.min(wp.dot(normal, a - point), wp.dot(normal, b - point))


@wp.func
def _edge_distance(a: wp.vec3, b: wp.vec3, point: wp.vec3, axis: wp.vec3):
    """Distance between the line of a b and the line through `point` along the unit `axis`."""
    normal = wp.cross(axis, b - a)
    size = wp.length(normal)
    if size < 1.0e-9:
        return wp.length(wp.cross(axis, a - point))
    return wp.abs(wp.dot(normal, a - point)) / size


@wp.func
def _corner_pair_normal(a: wp.vec3, b: wp.vec3, c: wp.vec3, corner: wp.vec3, outward: wp.vec3, margin: float):
    """Normal of the plane that keeps face a b c off a collider corner: the plane through the corner and parallel to
    the face, facing the collider's `outward` direction there (unit). The three vertices are equally far in front
    of it. Zero if the corner is not over the face to within `margin` (beside it the face's edges take over), or
    if the face is edge-on to that direction."""
    normal = wp.cross(b - a, c - a)
    size = wp.length(normal)
    if size == 0.0:
        return wp.vec3(0.0)
    normal = normal / size
    facing = wp.dot(normal, outward)
    if wp.abs(facing) < 0.2:
        return wp.vec3(0.0)
    if facing < 0.0:
        normal = -normal
    closest, _ = triangle_closest_point(a, b, c, corner)
    offset = corner - closest
    if wp.length(offset - wp.dot(offset, normal) * normal) > margin:
        return wp.vec3(0.0)
    return normal


@wp.func
def _edge_pairs(
    i: int, k: int, positions: wp.array[wp.vec3], target: wp.array[wp.vec3],
    current: wp.array[wp.vec3], next: wp.array[wp.vec3], collider: ColliderFeatures, rings: SurfaceRings,
    points: wp.array2d[wp.vec3], lo: wp.vec3, hi: wp.vec3, pad: float, carried: wp.vec3,
    gap: float, margin: float, reach: float, slacks: _SlotSlack, pairs: PairPlanes,
):
    """Pairs for vertex i with collider edge k: of the edges at i, and of i itself (see `edge_planes`; `points`:
    the planes per component; `lo`, `hi`: the box around the edges at i, which reaches `pad` beyond them and
    along `carried`)."""
    kept = slacks
    length = collider.extent[k]
    if length == 0.0:  # no sharp edge (`collider_frames`)
        return kept
    c = collider.edges[k, 0]
    c1 = next[c]
    axis = collider.axis[k]
    d1 = c1 + length * axis
    if wp.max(wp.max(wp.min(c1, d1) - hi, lo - wp.max(c1, d1))) > 0.0:
        return kept
    first, second = collider.first[k], collider.second[k]
    c0 = current[c]
    # The vertex itself is at this edge if its nearest point of the collider is on it: its plane then follows it
    # around the edge (`rim_planes`). Never left out for want of slots.
    nearest = points[i, collider.edge_component[k]] - c1
    beside = nearest - wp.clamp(wp.dot(nearest, axis), 0.0, length) * axis
    if wp.length(beside) < 1.0e-5 + 1.0e-4 * length:
        kept = _add_pair(i, -1, -1, c1, axis, length, first, second, c1 - c0, collider.edge_component[k],
                         -1.0e30, kept, pairs)
    reach_lo = wp.min(c1, d1) - wp.vec3(pad) - wp.max(carried, wp.vec3(0.0))
    reach_hi = wp.max(c1, d1) + wp.vec3(pad) - wp.min(carried, wp.vec3(0.0))
    for q in range(rings.edge_start[i], rings.edge_start[i + 1]):
        e = rings.edge_ids[q]
        a, b = rings.edges[e, 0], rings.edges[e, 1]
        a_s, b_s, a_t, b_t = positions[a], positions[b], target[a], target[b]
        if wp.max(wp.max(wp.min(wp.min(a_s, b_s), wp.min(a_t, b_t)) - reach_hi,
                         reach_lo - wp.max(wp.max(a_s, b_s), wp.max(a_t, b_t)))) > 0.0:
            continue
        # the collider edge at the start of the step
        d0 = current[collider.edges[k, 1]]
        third0, fourth0 = current[collider.edges[k, 2]], current[collider.edges[k, 3]]
        axis0 = d0 - c0
        length0 = wp.length(axis0)
        if length0 == 0.0:
            continue
        axis0 = axis0 / length0
        before = _edge_pair_normal(a_s, b_s, c0, axis0, length0, wp.normalize(wp.cross(axis0, third0 - c0)),
                                   wp.normalize(wp.cross(fourth0 - c0, axis0)), margin)
        if wp.length_sq(before) == 0.0 or _edge_clear(before, a_s, b_s, c0) < 0.0:
            # not in front of the collider edge at the start: cut by its faces there, or beyond the collider
            if not (_crosses(a_s, b_s, c0, d0, third0) or _crosses(a_s, b_s, d0, c0, fourth0)):
                continue
        # Listed if held or behind already against the collider at the end of the step (it has moved into the
        # edge), or within reach of it.
        moved = _edge_pair_normal(a_s, b_s, c1, axis, length, first, second, margin)
        guess = _edge_pair_normal(a_t, b_t, c1, axis, length, first, second, margin)
        slack = float(1.0e30)
        if wp.length_sq(moved) > 0.0:
            slack = wp.min(_edge_clear(moved, a_s, b_s, c1), _edge_distance(a_s, b_s, c1, axis) - reach)
        if wp.length_sq(guess) > 0.0:
            slack = wp.min(slack, wp.min(_edge_clear(guess, a_t, b_t, c1), _edge_distance(a_t, b_t, c1, axis) - reach))
        if slack < gap:
            kept = _add_pair(i, a + b - i, -1, c1, axis, length, first, second, c1 - c0,
                             collider.edge_component[k], slack, kept, pairs)
    return kept


@wp.func
def _corner_pairs(
    i: int, p: int, positions: wp.array[wp.vec3], target: wp.array[wp.vec3],
    current: wp.array[wp.vec3], next: wp.array[wp.vec3], collider: ColliderFeatures, rings: SurfaceRings,
    lo: wp.vec3, hi: wp.vec3, pad: float, carried: wp.vec3,
    gap: float, margin: float, reach: float, slacks: _SlotSlack, pairs: PairPlanes,
):
    """Pairs for vertex i of the faces at i with collider vertex p (see `edge_planes`; `lo`, `hi`: the box around
    them, which reaches `pad` beyond them and along `carried`)."""
    kept = slacks
    outward = collider.outward[p]
    if wp.length_sq(outward) == 0.0:  # no pointed corner (`collider_frames`)
        return kept
    p0, p1 = current[p], next[p]
    if wp.max(wp.max(p1 - hi, lo - p1)) > 0.0:
        return kept
    reach_lo = p1 - wp.vec3(pad) - wp.max(carried, wp.vec3(0.0))
    reach_hi = p1 + wp.vec3(pad) - wp.min(carried, wp.vec3(0.0))
    first, last = collider.ring_start[p], collider.ring_start[p + 1]
    for q in range(rings.face_start[i], rings.face_start[i + 1]):
        f = rings.face_ids[q]
        a, b, c = rings.faces[f, 0], rings.faces[f, 1], rings.faces[f, 2]
        a_s, b_s, c_s = positions[a], positions[b], positions[c]
        a_t, b_t, c_t = target[a], target[b], target[c]
        if wp.max(wp.max(wp.min(wp.min(a_s, wp.min(b_s, c_s)), wp.min(a_t, wp.min(b_t, c_t))) - reach_hi,
                         reach_lo - wp.max(wp.max(a_s, wp.max(b_s, c_s)), wp.max(a_t, wp.max(b_t, c_t))))) > 0.0:
            continue
        before = _corner_pair_normal(a_s, b_s, c_s, p0, outward, margin)
        if wp.length_sq(before) == 0.0 or wp.dot(before, a_s - p0) < 0.0:
            # not in front of the corner at the start: pierced by the collider's edges there, or beyond the collider
            pierced = int(0)
            for m in range(first, last):
                if _crosses(p0, current[collider.ring[m]], a_s, b_s, c_s):
                    pierced += 1
            if pierced == 0:
                continue
        moved = _corner_pair_normal(a_s, b_s, c_s, p1, outward, margin)
        guess = _corner_pair_normal(a_t, b_t, c_t, p1, outward, margin)
        slack = float(1.0e30)
        if wp.length_sq(moved) > 0.0:
            slack = wp.dot(moved, a_s - p1)
        if wp.length_sq(guess) > 0.0:
            slack = wp.min(slack, wp.dot(guess, a_t - p1))
        if slack - gap < reach:
            partner = int(b)
            other = int(c)
            if i == b:
                partner = int(c)
                other = int(a)
            elif i == c:
                partner = int(a)
                other = int(b)
            kept = _add_pair(i, partner, other, p1, outward, 0.0, wp.vec3(0.0), wp.vec3(0.0), p1 - p0,
                             collider.vertex_component[p], slack, kept, pairs)
    return kept


@wp.kernel
def edge_planes(
    positions: wp.array[wp.vec3], target: wp.array[wp.vec3], exempt: wp.array[wp.uint8],
    current: wp.array[wp.vec3], next: wp.array[wp.vec3], mesh: wp.uint64,
    collider: ColliderFeatures, rings: SurfaceRings,
    points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    gap: float, margin: float, reach: float, pairs: PairPlanes,
):
    """The pairs the collider barrier holds apart during a step, beyond vertex and face: for vertex i, into `pairs`.

    The plane per collider component (`points`, `normals`, with its `motion`) keeps vertices in front of faces.
    That leaves an edge free to cut a collider edge it lies across, and a face to be pierced by a collider corner:
    features thinner than the cloth's cells get between its vertices. So the barrier also keeps
    - every edge at i off every convex collider edge it lies across (`_edge_pair_normal`),
    - every face at i off every collider corner over it (`_corner_pair_normal`),
    each by a plane through the collider's edge or corner, which `hold_outside_planes` lays anew for every position
    it holds: the edge may turn about the collider's edge and slide along and across it, as a straight edge on an
    edge does, and is pushed out along the two edges' common normal. (One plane per pair and step, laid for the
    start or for the start guess, was tried first: an edge held at the gap cannot turn within the step, and the
    solve ends too far from the guess for the guess's plane to be the right one.)
    Third, vertex i itself where its nearest point of the collider is on a convex edge: its plane per component,
    laid once per step through that point, is the right one only while the vertex stays where it is, and keeps it
    from going around the edge. Beside a thin plate that moves 7 mm per step that plane is at the plate's upper
    rim while the edge pairs at its lower rim push the vertex down past it; cloth around the rim was then pressed
    between the two, and a 0.2 kg plate dropped on a sheet came back up to 6 % above its drop height (25-45 %
    without friction; the reported wrench was half the force the cloth took). Such a vertex is listed with the
    edge and gets its plane laid for every position (`rim_planes`).
    Which pairs of edges and faces are listed here, once per step:
    - those in front of the collider's edge or corner at the start of the step (`positions` against the collider
      at `current`): a collider that moves into the cloth then pushes it ahead whatever its speed, and cloth on the
      other side of a thin collider is not taken for cloth on this side;
    - those the collider's faces at the edge, or its edges at the corner, cut at the start: they are put back;
    - and of both only those where the start, or the start guess `target` (as the planes per component leave it),
      is held or behind already against the collider at `next`, or within `reach` of it (`PAIR_REACH`). Should
      the solve end farther from the guess than that (cloth let go by a rising plate moved 12 mm in a step), the
      pair is cut for a step and listed, as cut, at the next.
    Only sharp collider edges and pointed corners count (`collider_frames`): on a dancer's body that is hands,
    feet and face, and the search skips the rest at one read each.
    `margin`: how far beside a collider edge or corner an edge or face still counts as across or over it.
    `mesh` holds the collider's faces with such edges and corners, at `next`; `exempt` vertices get no pairs."""
    i = wp.tid()
    pairs.count[i] = 0
    if exempt[i] != wp.uint8(0):
        return
    x_i = positions[i]
    nearest = float(1.0e30)
    carried = wp.vec3(0.0)
    for shape in range(points.shape[1]):
        distance = wp.abs(wp.dot(x_i - points[i, shape], normals[i, shape]))
        if distance < nearest:
            nearest = distance
            carried = motion[i, shape]
    lo = wp.min(x_i, target[i])
    hi = wp.max(x_i, target[i])
    span = float(0.0)
    for q in range(rings.edge_start[i], rings.edge_start[i + 1]):
        e = rings.edge_ids[q]
        span = wp.max(span, wp.length(positions[rings.edges[e, 1]] - positions[rings.edges[e, 0]]))
        for end in range(2):
            j = rings.edges[e, end]
            lo = wp.min(lo, wp.min(positions[j], target[j]))
            hi = wp.max(hi, wp.max(positions[j], target[j]))
    # the collider's parts near the edges and faces at the vertex, also where they come from; none if the vertex
    # is farther from the collider than they can be
    pad = gap + margin + reach
    if nearest > span + pad + wp.length(target[i] - x_i) + wp.length(carried):
        return
    lo = wp.min(lo, lo + carried) - wp.vec3(pad)
    hi = wp.max(hi, hi + carried) + wp.vec3(pad)
    slacks = _SlotSlack()
    query = wp.mesh_query_aabb(mesh, lo, hi)
    face = int(0)
    while wp.mesh_query_aabb_next(query, face):
        for side in range(3):
            k = collider.face_edges[face, side]
            if k >= 0:
                slacks = _edge_pairs(i, k, positions, target, current, next, collider, rings,
                                     points, lo, hi, pad, carried, gap, margin, reach, slacks, pairs)
            p = collider.face_corners[face, side]
            if p >= 0:
                slacks = _corner_pairs(i, p, positions, target, current, next, collider, rings,
                                       lo, hi, pad, carried, gap, margin, reach, slacks, pairs)


@wp.func
def _pair_count(pairs: PairPlanes, i: int):
    if pairs.count.shape[0] == 0:
        return 0
    return pairs.count[i]


@wp.func
def _in_front(j: int, source: wp.array[wp.vec3], exempt: wp.array[wp.uint8],
              points: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], gap: float, pairs: PairPlanes):
    """source[j] moved out to `gap` in front of vertex j's plane per collider component: the step's (`points`,
    `normals`), or where j is at a collider edge the one laid for source[j] (`rim_plane`). Two sweeps over several
    planes: a later plane can push a vertex back behind an earlier one."""
    x = source[j]
    if exempt[j] != wp.uint8(0):
        return x
    shapes = points.shape[1]
    for _sweep in range(wp.min(shapes, 2)):
        for shape in range(shapes):
            found, point, normal, _motion = rim_plane(j, shape, x, pairs)
            if not found:
                point = points[j, shape]
                normal = normals[j, shape]
            depth = gap - wp.dot(x - point, normal)
            if depth > 0.0:
                x += depth * normal
    return x


@wp.kernel
def hold_outside_planes(source: wp.array[wp.vec3], exempt: wp.array[wp.uint8],
                        points: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], gap: float, margin: float,
                        pairs: PairPlanes, positions: wp.array[wp.vec3]):
    """The collider barrier: `positions` = `source` held outside the collider. A vertex (not `exempt`: pinned, or
    let go by `mark_let_go`) closer than `gap` to one of its planes, or behind it, is moved out to that gap along
    the plane's normal.
    Its planes:
    - one per collider component (`points`, `normals`), for the step: the half-space is convex and DAT only
      shortens the move from a position that was in it, so a step ends in front of every such plane;
    - one per pair of `pairs` (its edges on collider edges, its faces on collider corners: `edge_planes`), laid
      here for `source` as the planes per component leave it (`_edge_pair_normal`, `_corner_pair_normal`; `margin`
      as in `edge_planes`) and written to `pairs.normals`. Every vertex of the pair lays the same plane, so the
      edge or face is moved out as a whole. This set is not convex: where DAT shortens the move of one end only,
      the pair can end short of the gap, and is put right at the next hold.
    A pair's plane moves a vertex only as far as its planes of the other components that face the other way leave
    room: cloth pressed between two parts (a gripper's finger and the table, its two pads) cannot satisfy both, and
    pushed by the pair into the other part's gap and back out by that part's plane it went sideways by the pair's
    tilt at every hold, the pair's plane turning with it (`franka`: a vertex 7 mm in a step, edges at 3-9 rest
    lengths; planes per component are parallel there and do not do this).
    Applied to what the solver proposes, before DAT."""
    i = wp.tid()
    if exempt[i] != wp.uint8(0):
        positions[i] = source[i]
        return
    slots = _pair_count(pairs, i)
    x = _in_front(i, source, exempt, points, normals, gap, pairs)
    if slots > 0:
        base = int(0)
        if pairs.base.shape[0] > 0:
            base = pairs.base[i]
        for slot in range(slots):
            normal = wp.vec3(0.0)
            if pairs.partner[i, slot] >= 0:
                partner = _in_front(base + pairs.partner[i, slot], source, exempt, points, normals, gap, pairs)
                if pairs.other[i, slot] < 0:
                    normal = _edge_pair_normal(x, partner, pairs.points[i, slot], pairs.axis[i, slot],
                                               pairs.extent[i, slot], pairs.first[i, slot], pairs.second[i, slot],
                                               margin)
                else:
                    other = _in_front(base + pairs.other[i, slot], source, exempt, points, normals, gap, pairs)
                    normal = _corner_pair_normal(x, partner, other, pairs.points[i, slot], pairs.axis[i, slot],
                                                 margin)
            pairs.normals[i, slot] = normal
        held = x
        shapes = points.shape[1]
        for _sweep in range(2):
            for slot in range(slots):
                normal = pairs.normals[i, slot]
                depth = gap - wp.dot(held - pairs.points[i, slot], normal)
                if depth > 0.0:
                    # no farther than the planes of the other components that face this one leave room (see above)
                    for shape in range(shapes):
                        if shape != pairs.component[i, slot]:
                            found, point, facing, _motion = rim_plane(i, shape, held, pairs)
                            if not found:
                                point = points[i, shape]
                                facing = normals[i, shape]
                            against = -wp.dot(normal, facing)
                            if against > 0.0:
                                depth = wp.min(depth, wp.max(wp.dot(held - point, facing) - gap, 0.0) / against)
                    held += depth * normal
            for shape in range(shapes):
                found, point, normal, _motion = rim_plane(i, shape, held, pairs)
                if not found:
                    point = points[i, shape]
                    normal = normals[i, shape]
                depth = gap - wp.dot(held - point, normal)
                if depth > 0.0:
                    held += depth * normal
        x = held
    positions[i] = x


@wp.kernel
def release_held(positions: wp.array[wp.vec3], exempt: wp.array[wp.uint8],
                 points: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], gap: float,
                 gradient: wp.array[wp.vec3], load: wp.array2d[float], pairs: PairPlanes):
    """The energy gradient at `positions` as the optimizer may see it under the collider barrier: where a vertex is
    held at a plane (within `gap` of it), the part of the gradient that pushes it into the plane is taken out, as
    the plane takes that load. What is left is zero at the constrained minimum; with it left in, the loads the
    barrier carries would dominate the network's gradient normalisation and it would stop solving the rest.
    load[i, shape] [N] = what was taken out: the barrier's reaction on vertex i along the normal; for the planes
    of `pairs`, `pairs.load`."""
    i = wp.tid()
    taken = wp.vec3(0.0)
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        push = float(0.0)
        if exempt[i] == wp.uint8(0) and wp.dot(positions[i] - points[i, shape], normal) <= gap:
            push = wp.max(wp.dot(gradient[i] - taken, normal), 0.0)
            taken += push * normal
        load[i, shape] = push
    for slot in range(_pair_count(pairs, i)):
        normal = pairs.normals[i, slot]
        push = float(0.0)
        if exempt[i] == wp.uint8(0) and wp.dot(positions[i] - pairs.points[i, slot], normal) <= gap:
            push = wp.max(wp.dot(gradient[i] - taken, normal), 0.0)
            taken += push * normal
        pairs.load[i, slot] = push
    if taken[0] != 0.0 or taken[1] != 0.0 or taken[2] != 0.0:
        gradient[i] = gradient[i] - taken


@wp.kernel
def held_backward(positions: wp.array[wp.vec3], exempt: wp.array[wp.uint8],
                  points: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], gap: float,
                  gradient: wp.array[wp.vec3], pairs: PairPlanes):
    """Training: backpropagation through `hold_outside_planes`. Where it put a vertex (`positions`, its output) at
    a plane (within `gap`, as `release_held` tells held vertices), moving the input along the normal does not move
    the output: the gradient with respect to the output loses its normal component (Jacobian I - n n^T; at a
    vertex held by two planes both, which is exact for orthogonal ones)."""
    i = wp.tid()
    if exempt[i] != wp.uint8(0):
        return
    g = gradient[i]
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        if wp.dot(positions[i] - points[i, shape], normal) <= gap:
            g = g - wp.dot(g, normal) * normal
    for slot in range(_pair_count(pairs, i)):
        normal = pairs.normals[i, slot]
        if wp.dot(positions[i] - pairs.points[i, slot], normal) <= gap:
            g = g - wp.dot(g, normal) * normal
    gradient[i] = g


def allocate_contact_outputs(candidate):
    points = torch.empty_like(candidate)
    motion = torch.empty_like(candidate)
    bary = torch.empty_like(candidate)
    normals = torch.empty_like(candidate)
    ids = torch.empty(candidate.shape[:-1], dtype=torch.int64, device=candidate.device)
    clearance = candidate.new_empty(candidate.shape[:-1])
    tensors = (points, motion, ids, bary, normals, clearance)
    arrays = [
        from_torch(points, dtype=wp.vec3),
        from_torch(motion, dtype=wp.vec3),
        from_torch(ids),
        from_torch(bary, dtype=wp.vec3),
        from_torch(normals, dtype=wp.vec3),
        from_torch(clearance),
    ]
    return tensors, arrays


def query_components(candidate, body_next, body_current, shapes, shape_count, max_dist=1.0e8, *,
                     outputs=None, prev_faces=None, bounds=None, cull_radius=0.0, launcher=None, swept=False):
    if outputs is None:
        outputs = [candidate.new_empty((*candidate.shape[:2], shape_count, 3)) for _ in range(3)]
    if prev_faces is None:
        prev_faces = candidate.new_empty((0, 0, 0), dtype=torch.int32)
    elif prev_faces.ndim == 2:
        prev_faces = prev_faces[None]
    if bounds is None:
        empty_bounds = candidate.new_empty((0, 3))
        lo_wp = from_torch(empty_bounds)
        hi_wp = lo_wp
    else:
        lo_wp, hi_wp = bounds
    dim = (*candidate.shape[:2], shape_count)
    dev = device_from_torch(candidate.device)
    if launcher is None:
        args = [
            from_torch(candidate, dtype=wp.vec3),
            from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3),
            shapes,
            shape_count,
            float(max_dist),
            lo_wp,
            hi_wp,
            float(cull_radius),
            from_torch(prev_faces),
            from_torch(outputs[0], dtype=wp.vec3),
            from_torch(outputs[1], dtype=wp.vec3),
            from_torch(outputs[2], dtype=wp.vec3),
            int(swept),
        ]
        wp.launch(_component_contacts, dim, inputs=args, device=dev)
    else:
        args = [
            (candidate, wp.vec3),
            (body_current, wp.vec3),
            (body_next, wp.vec3),
            shapes,
            shape_count,
            float(max_dist),
            lo_wp,
            hi_wp,
            float(cull_radius),
            prev_faces,
            (outputs[0], wp.vec3),
            (outputs[1], wp.vec3),
            (outputs[2], wp.vec3),
            int(swept),
        ]
        launcher.launch(_component_contacts, dim, inputs=args, device=dev)
    return outputs


class BodyContactQuery:
    """Closest-point signed-distance queries against a (possibly multi-component) collider mesh."""

    def __init__(self, faces):
        wp.init()
        device = faces.device
        self.faces = faces.to(dtype=torch.int32).contiguous().clone()
        self._faces_wp = from_torch(self.faces)
        self.launcher = KernelLauncher()
        self.indices = self.faces.flatten().contiguous()
        self.components = _components(self.faces)
        self.component_indices = [part.flatten().contiguous() for part in self.components]
        self.component_meshes = []
        self.shapes = []
        self.shape_array = None
        self.mesh = None
        self.points = None
        self._empty_prev_faces = faces.new_empty(0, dtype=torch.int32)
        self._empty_prev_faces_3d = faces.new_empty((0, 0, 0), dtype=torch.int32)

        comp_verts = []
        comp_ids = []
        for idx, part in enumerate(self.components):
            verts = part.unique().to(torch.int32)
            comp_verts.append(verts)
            comp_ids.append(torch.full_like(verts, idx))
        self._comp_verts = torch.cat(comp_verts).contiguous()
        self._comp_ids = torch.cat(comp_ids).contiguous()
        self._bounds_lo = torch.empty((len(self.components), 3), dtype=torch.float32, device=device)
        self._bounds_hi = torch.empty((len(self.components), 3), dtype=torch.float32, device=device)
        self._comp_disp = torch.zeros(len(self.components), dtype=torch.float32, device=device)
        self._body_accum = torch.zeros(len(self.components), dtype=torch.float32, device=device)
        closed_flags = [1 if _is_closed_component(part) else 0 for part in self.components]
        self.all_closed = all(closed_flags)
        self._comp_closed = torch.tensor(closed_flags, dtype=torch.int32, device=device)
        self._comp_verts_wp = from_torch(self._comp_verts)
        self._comp_ids_wp = from_torch(self._comp_ids)
        self._bounds_lo_wp = from_torch(self._bounds_lo)
        self._bounds_hi_wp = from_torch(self._bounds_hi)
        self._comp_disp_wp = from_torch(self._comp_disp)
        self._body_accum_wp = from_torch(self._body_accum)
        self._comp_closed_wp = from_torch(self._comp_closed)
        self._cache_total = 0
        self._cache_target_ptr = None
        self._cache_max_dist = None
        self._cache_pos = None
        self._cache_bacc = None
        self._cache_val = None
        self._refit_plan_key = None
        self._refit_plan = None
        self._features = None
        self.feature_mesh = None

    def _get_refit_plan(self, meshes, device):
        key = tuple(m.id for m in meshes)
        if key == self._refit_plan_key:
            return self._refit_plan
        n = len(meshes)
        ids_wp = wp.array([m.id for m in meshes], dtype=wp.uint64, device=device)
        sizes_wp = wp.zeros(n * 3, dtype=wp.int32, device=device)
        wp.launch(_read_bvh_sizes, n, inputs=[ids_wp, sizes_wp], device=device)
        sizes = sizes_wp.numpy().reshape(n, 3)
        tri_off = [0]
        node_off = [0]
        leaf_off = [0]
        for t, nd, lf in sizes:
            tri_off.append(tri_off[-1] + int(t))
            node_off.append(node_off[-1] + int(nd))
            leaf_off.append(leaf_off[-1] + int(lf))
        plan = (
            ids_wp,
            wp.array(tri_off, dtype=wp.int32, device=device),
            wp.array(node_off, dtype=wp.int32, device=device),
            wp.array(leaf_off, dtype=wp.int32, device=device),
            n,
            max(tri_off[-1], node_off[-1]),
            leaf_off[-1],
        )
        self._refit_plan_key = key
        self._refit_plan = plan
        return plan

    def _refit_meshes_fast(self, meshes, dev):
        if not meshes:
            return
        if not dev.is_cuda:
            for mesh in meshes:
                mesh.refit()
            return
        ids_wp, tri_off_wp, node_off_wp, leaf_off_wp, n, prep_n, leaf_n = self._get_refit_plan(meshes, dev)
        if prep_n > 0:
            self.launcher.launch(_refit_prep_all, prep_n,
                                 inputs=[ids_wp, tri_off_wp, node_off_wp, n], device=dev)
        if leaf_n > 0:
            self.launcher.launch(_refit_bvh_all, leaf_n,
                                 inputs=[ids_wp, leaf_off_wp, n], device=dev)

    def features(self, body):
        """For `edge_planes`: the mesh's edges and corners (`ColliderFeatures`), how many there are at most of either
        (the launch size of `collider_frames`), and the mesh to search them in, None if there are none.
        Built at the first call, after a `refit` (`body`: the vertices then). The search mesh is made of the faces
        with an edge or a corner that counts at that pose, by half the angles of `PAIR_SHARP`, `PAIR_POINTED` (a body's
        edges change as it moves): cloth elsewhere finds nothing in it, at the cost of a few boxes. `refit` keeps
        it at the current pose."""
        if self._features is None:
            component = torch.zeros(len(body), dtype=torch.int32, device=body.device)
            component[self._comp_verts.long()] = self._comp_ids
            features, tensors = collider_features(self.faces, body, component)
            count = max(len(tensors["edges"]), len(body))
            with wp.ScopedStream(warp_stream(body.device), sync_enter=False, sync_exit=False):
                wp.launch(collider_frames, count, inputs=[from_torch(body.contiguous(), dtype=wp.vec3), features,
                                                          _SHARP_FOR_SEARCH, _POINTED_FOR_SEARCH],
                          device=device_from_torch(body.device))
            edge_counts = torch.cat((tensors["extent"] > 0, tensors["extent"].new_zeros(1, dtype=torch.bool)))
            corner_counts = torch.cat(((tensors["outward"] != 0).any(1), edge_counts[-1:]))
            # (index -1, "none", reads the appended False)
            live = (edge_counts[tensors["face_edges"].long()] | corner_counts[tensors["face_corners"].long()]).any(1)
            for name in ("face_edges", "face_corners"):
                tensors[name] = tensors[name][live].contiguous()
                setattr(features, name, from_torch(tensors[name]))
            self._features = (features, tensors, count, self.faces[live].flatten().contiguous())
        features, _, count, indices = self._features
        if self.feature_mesh is None and len(indices):
            self.feature_mesh = wp.Mesh(points=from_torch(self.points, dtype=wp.vec3), indices=from_torch(indices))
        return features, count, self.feature_mesh

    def invalidate_cache(self, prev_faces=None):
        """Reset temporal contact cache after target planes are overwritten externally."""
        if prev_faces is not None:
            prev_faces.fill_(-1)
        if self._cache_val is not None:
            self._cache_val.zero_()

    def _ensure_cache(self, total, device, target_ptr, max_dist, prev_faces):
        reset = False
        if self._cache_total != total or self._cache_pos is None or self._cache_pos.device != device:
            self._cache_total = total
            self._cache_pos = torch.zeros((total, 3), dtype=torch.float32, device=device)
            self._cache_bacc = torch.zeros(total, dtype=torch.float32, device=device)
            self._cache_val = torch.zeros(total, dtype=torch.float32, device=device)
            reset = True
        if self._cache_target_ptr != target_ptr or self._cache_max_dist != max_dist:
            self._cache_target_ptr = target_ptr
            self._cache_max_dist = max_dist
            reset = True
        if reset:
            prev_faces.fill_(-1)
            self._cache_val.zero_()

    def _update_bounds(self, body_wp, prev_wp, device, track_disp: int):
        n_comp = len(self.components)
        self.launcher.launch(_reset_bounds, n_comp,
                             inputs=[self._bounds_lo_wp, self._bounds_hi_wp, self._comp_disp_wp], device=device)
        n_cv = len(self._comp_verts)
        acc_dim = ((n_cv + 255) // 256) * 256
        self.launcher.launch(_accumulate_bounds, acc_dim,
                             inputs=[body_wp, prev_wp, self._comp_verts_wp, self._comp_ids_wp,
                                     self._bounds_lo_wp, self._bounds_hi_wp, self._comp_disp_wp,
                                     track_disp, n_cv], device=device)
        if track_disp:
            self.launcher.launch(_add_body_accum, n_comp,
                                 inputs=[self._body_accum_wp, self._comp_disp_wp], device=device)

    def reset_mesh(self):
        """Drop cached BVH meshes while preserving precomputed face components."""
        self.points = None
        self.mesh = None
        self.feature_mesh = None
        self.component_meshes.clear()
        self.shapes.clear()
        self.shape_array = None
        self._body_accum.zero_()
        self._cache_target_ptr = None
        self._refit_plan_key = None
        self._refit_plan = None

    def refit(self, body, *, merged=True, update_bounds=True):
        dev = wp.device_from_torch(body.device)
        if self.points is None:
            self.points = body.contiguous().clone()
            self._body_accum.zero_()
            points_wp = from_torch(self.points, dtype=wp.vec3)
            if merged or len(self.components) == 1:
                self.mesh = wp.Mesh(points=points_wp, indices=from_torch(self.indices))
            if len(self.components) > 1:
                for comp_faces, indices in zip(self.components, self.component_indices):
                    mesh = wp.Mesh(points=points_wp, indices=from_torch(indices))
                    self.component_meshes.append(mesh)
                    shape = BodyShape()
                    shape.mesh = mesh.id
                    shape.faces = from_torch(comp_faces)
                    self.shapes.append(shape)
                self.shape_array = wp.array(self.shapes, dtype=BodyShape, device=dev)
            if update_bounds:
                self._update_bounds(points_wp, points_wp, dev, 0)
            if dev.is_cuda:
                meshes_to_refit = []
                if merged and self.mesh is not None:
                    meshes_to_refit.append(self.mesh)
                elif len(self.components) == 1 and self.mesh is not None:
                    meshes_to_refit.append(self.mesh)
                meshes_to_refit.extend(self.component_meshes)
                self._get_refit_plan(meshes_to_refit, dev)
        else:
            prev_wp = from_torch(self.points, dtype=wp.vec3)
            if update_bounds:
                body_c = body if body.is_contiguous() else body.contiguous()
                self._update_bounds(from_torch(body_c, dtype=wp.vec3), prev_wp, dev, 1)
            self.points.copy_(body)
            points_wp = from_torch(self.points, dtype=wp.vec3)
            meshes_to_refit = []
            if merged:
                if self.mesh is None:
                    self.mesh = wp.Mesh(points=points_wp, indices=from_torch(self.indices))
                else:
                    meshes_to_refit.append(self.mesh)
            meshes_to_refit.extend(self.component_meshes)
            if self.feature_mesh is not None:
                meshes_to_refit.append(self.feature_mesh)
            self._refit_meshes_fast(meshes_to_refit, dev)
        return self.mesh.id if self.mesh is not None else None

    def allocate_planes(self, n, device) -> ContactPlanes:
        shape = (n, len(self.components), 3)
        return ContactPlanes(
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
        )

    @torch.no_grad()
    def query(self, candidate, body_next, body_current=None, *, max_dist=1.0e8, swept=False):
        """`swept`: `candidate` are the positions at the start of the step that moves the collider from
        `body_current` to `body_next`; planes are then put on the side each vertex is on (`swept_plane`)."""
        if body_current is None:
            body_current = body_next
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            mesh = self.refit(body_next, merged=True)
            tensors, outputs = allocate_contact_outputs(candidate)
            wp.launch(_closest, len(candidate), inputs=[
                from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
                from_torch(body_next, dtype=wp.vec3), from_torch(self.faces), wp.uint64(mesh), float(max_dist),
                int(swept)],
                outputs=outputs, device=wp.device_from_torch(candidate.device))
            if len(self.components) == 1:
                return BodyContact.single(*tensors)
            collisions = query_components(candidate[None], body_next[None], body_current[None],
                                          self.shape_array, len(self.components), max_dist, swept=swept)
        return BodyContact(*tensors, *(tensor[0] for tensor in collisions))

    @torch.no_grad()
    def query_into(self, candidate, body_next, body_current, target, *,
                   max_dist=1.0e8, cull_radius=0.0, prev_faces=None, refit=True, swept=False):
        """`swept` as in `query`; with the cached query only (`prev_faces` given)."""
        if swept and prev_faces is None:
            raise NotImplementedError("swept planes need the cached query (prev_faces)")
        if cull_radius == 0.0 and max_dist < 1.0e7:
            cull_radius = max_dist
        dev = device_from_torch(candidate.device)
        n_comp = len(self.components)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            if refit or self.points is None:
                self.refit(body_next, merged=n_comp == 1)
            if prev_faces is not None:
                total = len(candidate) * n_comp
                max_d = float(max_dist)
                probe_margin = min(max_d, 0.010) if max_d < 1.0 else 0.0
                self._ensure_cache(total, candidate.device, target.collision_points.data_ptr(), max_d, prev_faces)
                if n_comp == 1:
                    self.launcher.launch(_closest_planes_cached, len(candidate), inputs=[
                        (candidate, wp.vec3),
                        (body_current, wp.vec3),
                        (body_next, wp.vec3),
                        self._faces_wp,
                        wp.uint64(self.mesh.id),
                        max_d,
                        probe_margin,
                        self._bounds_lo_wp,
                        self._bounds_hi_wp,
                        float(cull_radius),
                        self._body_accum_wp,
                        self._comp_closed_wp,
                        prev_faces.reshape(-1),
                        (self._cache_pos, wp.vec3),
                        self._cache_bacc,
                        self._cache_val,
                        (target.collision_points.squeeze(1), wp.vec3),
                        (target.collision_displacement.squeeze(1), wp.vec3),
                        (target.collision_normals.squeeze(1), wp.vec3),
                        int(swept),
                    ], device=dev)
                else:
                    self.launcher.launch(_component_contacts_cached, (len(candidate), n_comp), inputs=[
                        (candidate, wp.vec3),
                        (body_current, wp.vec3),
                        (body_next, wp.vec3),
                        self.shape_array,
                        n_comp,
                        max_d,
                        probe_margin,
                        self._bounds_lo_wp,
                        self._bounds_hi_wp,
                        float(cull_radius),
                        self._body_accum_wp,
                        self._comp_closed_wp,
                        prev_faces.reshape(-1),
                        (self._cache_pos, wp.vec3),
                        self._cache_bacc,
                        self._cache_val,
                        (target.collision_points.reshape(-1, 3), wp.vec3),
                        (target.collision_displacement.reshape(-1, 3), wp.vec3),
                        (target.collision_normals.reshape(-1, 3), wp.vec3),
                        int(swept),
                    ], device=dev)
            elif n_comp == 1:
                self.launcher.launch(_closest_planes, len(candidate), inputs=[
                    (candidate, wp.vec3),
                    (body_current, wp.vec3),
                    (body_next, wp.vec3),
                    self._faces_wp,
                    wp.uint64(self.mesh.id),
                    float(max_dist),
                    self._bounds_lo_wp,
                    self._bounds_hi_wp,
                    float(cull_radius),
                    self._empty_prev_faces,
                    (target.collision_points.squeeze(1), wp.vec3),
                    (target.collision_displacement.squeeze(1), wp.vec3),
                    (target.collision_normals.squeeze(1), wp.vec3),
                ], device=dev)
            else:
                query_components(
                    candidate[None], body_next[None], body_current[None],
                    self.shape_array, n_comp, max_dist,
                    outputs=(target.collision_points[None], target.collision_displacement[None],
                             target.collision_normals[None]),
                    prev_faces=self._empty_prev_faces_3d,
                    bounds=(self._bounds_lo_wp, self._bounds_hi_wp),
                    cull_radius=cull_radius,
                    launcher=self.launcher,
                )
