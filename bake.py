"""Bake the normals of a dense mesh into a tangent-space normal map (glTF convention) for a light, UV-mapped mesh."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from trimesh import Trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

CHUNK = 500_000


def unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(length > 1e-20, length, 1)


def weld(vertices, faces):
    """Join the vertices that share a position (UV seams split them). Returns positions, faces, vertex -> position."""
    _, first, inverse = np.unique(np.round(vertices, 7), axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    return vertices[first], inverse[faces], inverse


def corner_angles(triangles):
    angles = np.empty(triangles.shape[:2])
    for i in range(3):
        a = unit(triangles[:, (i + 1) % 3] - triangles[:, i])
        b = unit(triangles[:, (i + 2) % 3] - triangles[:, i])
        angles[:, i] = np.arccos(np.clip((a * b).sum(1), -1, 1))
    return angles


def smooth_normals(vertices, faces):
    """Angle-weighted vertex normals, continuous across UV seams."""
    points, welded, inverse = weld(vertices, faces)
    triangles = points[welded]
    normals = unit(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]))
    angles, total = corner_angles(triangles), np.zeros_like(points)
    for i in range(3):
        np.add.at(total, welded[:, i], normals * angles[:, i:i + 1])
    return unit(total)[inverse]


def tangents(vertices, faces, normals, uv):
    """Per-corner tangents averaged the way MikkTSpace does. Vertices shared by mirrored UVs are split.

    uv has V pointing up (trimesh's convention). Returns the new faces, the source vertex of each new vertex and the
    (n, 4) tangents.
    """
    p, t = vertices[faces], uv[faces]
    e1, e2, d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    sign = np.where(area < 0, -1.0, 1.0)
    direction = unit((e1 * d2[:, 1:] - e2 * d1[:, 1:]) * sign[:, None])
    key = faces * 2 + (sign > 0)[:, None]
    used, inverse = np.unique(key, return_inverse=True)
    new_faces, source = inverse.reshape(-1, 3), used // 2
    n, angles, total = normals[source], corner_angles(p), np.zeros((len(used), 3))
    for i in range(3):
        corner = n[new_faces[:, i]]
        total_i = unit(direction - corner * (direction * corner).sum(1, keepdims=True))
        np.add.at(total, new_faces[:, i], total_i * angles[:, i:i + 1])
    total -= n * (total * n).sum(1, keepdims=True)
    lost = np.linalg.norm(total, axis=1) < 1e-9
    if lost.any():
        axis = np.eye(3)[np.abs(n[lost]).argmin(1)]
        total[lost] = np.cross(n[lost], axis)
    return new_faces, source, np.column_stack([unit(total), np.where(used % 2, 1.0, -1.0)])


def unsigned_normals(vertices, faces, smooth):
    """Vertex normals of a mesh whose faces may point either way: the main axis of the neighbouring face normals.

    Their sign is arbitrary.
    """
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals, area = unit(cross), np.linalg.norm(cross, axis=1)
    count = len(vertices)
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    tensor = np.zeros((count, 3, 3))
    corners = faces.ravel()
    for i, j in pairs:
        weight = np.repeat(normals[:, i] * normals[:, j] * area, 3)
        tensor[:, i, j] = tensor[:, j, i] = np.bincount(corners, weight, count)
    result = np.empty((count, 3))
    for start in range(0, count, CHUNK):
        result[start:start + CHUNK] = np.linalg.eigh(tensor[start:start + CHUNK])[1][:, :, 2]
    if smooth:
        edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        for _ in range(smooth):
            same = np.where((result[edges[:, 0]] * result[edges[:, 1]]).sum(1) < 0, -1.0, 1.0)
            graph = coo_matrix((same, (edges[:, 0], edges[:, 1])), (count, count)).tocsr()
            result = unit(result + (graph + graph.T) @ result / 6)
    return result


def barycentric(points, a, b, c):
    v0, v1, v2 = b - a, c - a, points - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    scale = d00 * d11 - d01 * d01
    scale = np.where(np.abs(scale) > 1e-30, scale, 1e-30)
    v, w = (d11 * d20 - d01 * d21) / scale, (d00 * d21 - d01 * d20) / scale
    result = np.clip(np.column_stack([1 - v - w, v, w]), 0, 1)
    return result / result.sum(1, keepdims=True)


def rasterize(uv, faces, size):
    """The texels covered by the UV islands: (row, column, face, barycentric coordinates). Embree does the drawing."""
    flat = np.column_stack([uv * size, np.zeros(len(uv))])
    scene = RayMeshIntersector(Trimesh(flat, faces, process=False), scale_to_box=False)
    found = []
    for start in range(0, size * size, CHUNK):
        texel = np.arange(start, min(start + CHUNK, size * size))
        row, column = texel // size, texel % size
        origins = np.column_stack([column + 0.5, size - row - 0.5, np.ones(len(texel))])
        face = scene.intersects_first(origins, np.tile([0.0, 0.0, -1.0], (len(texel), 1)))
        hit = face >= 0
        corners = flat[faces[face[hit]]]
        points = origins[hit] * [1, 1, 0]
        found.append((row[hit], column[hit], face[hit], barycentric(points, *corners.transpose(1, 0, 2))))
    return [np.concatenate(part) for part in zip(*found)]


def align(light, dense, samples=30_000):
    """Uniform scale and translation from the light mesh to the dense one (texturing re-centres and rescales it).

    Returns scale, translation and the typical remaining distance, as a share of the model's size.
    """
    size = np.linalg.norm(np.ptp(dense, axis=0))
    points = light[np.random.default_rng(0).permutation(len(light))[:samples]]
    scale = np.linalg.norm(np.ptp(dense, axis=0)) / np.linalg.norm(np.ptp(light, axis=0))
    move = (dense.max(0) + dense.min(0)) / 2 - scale * (light.max(0) + light.min(0)) / 2
    tree = cKDTree(dense)
    for _ in range(40):
        moved = points * scale + move
        distance, index = tree.query(moved, workers=-1)
        keep = distance <= np.quantile(distance, 0.85)
        a, b = points[keep], dense[index[keep]]
        ca, cb = a.mean(0), b.mean(0)
        new_scale = ((a - ca) * (b - cb)).sum() / ((a - ca) ** 2).sum()
        new_move = cb - new_scale * ca
        done = abs(new_scale / scale - 1) < 1e-6 and np.abs(new_move - move).max() < 1e-6 * size
        scale, move = new_scale, new_move
        if done:
            break
    distance, _ = tree.query(points * scale + move, workers=-1)
    return scale, move, float(np.quantile(distance, 0.85) / size)


def bake(vertices, faces, uv, dense_vertices, dense_faces, size=2048, distance=0.02, smooth=2, strength=1.0,
         progress=lambda share: None):
    """light mesh already aligned with the dense one -> dict of the new light mesh, its normal map and statistics."""
    normals = smooth_normals(vertices, faces)
    faces, source, tangent = tangents(vertices, faces, normals, uv)
    vertices, normals, uv = vertices[source], normals[source], uv[source]
    dense_vertices, dense_faces, _ = weld(dense_vertices, dense_faces)
    dense_normals = unsigned_normals(dense_vertices, dense_faces, smooth)
    progress(0.35)
    reach = distance * np.linalg.norm(np.ptp(dense_vertices, axis=0))
    # Embree works in single precision: tiny models are baked at a comfortable scale.
    unit_scale = 100.0 / np.ptp(dense_vertices, axis=0).max()
    scene = RayMeshIntersector(Trimesh(dense_vertices * unit_scale, dense_faces, process=False), scale_to_box=False)
    row, column, face, weights = rasterize(uv, faces, size)
    progress(0.5)
    image = np.zeros((size, size, 3), np.float32)
    covered, missed = np.zeros((size, size), bool), 0
    for start in range(0, len(row), CHUNK):
        part = slice(start, start + CHUNK)
        corner, w = faces[face[part]], weights[part][:, :, None]
        point = (vertices[corner] * w).sum(1)
        n = unit((normals[corner] * w).sum(1))
        best = np.full(len(point), np.inf)
        relief = n.copy()
        for way in (1.0, -1.0):  # outwards, then inwards: the closest surface wins
            origin = (point - n * way * reach * 1e-3) * unit_scale
            triangle, ray, location = scene.intersects_id(origin, n * way, multiple_hits=False, return_locations=True)
            if not len(ray):
                continue
            location = location / unit_scale
            far = np.linalg.norm(location - point[ray], axis=1)
            better = (far < best[ray]) & (far <= reach)
            triangle, ray, location, far = triangle[better], ray[better], location[better], far[better]
            index = dense_faces[triangle]
            hit = dense_normals[index]
            hit = hit * np.where((hit * n[ray][:, None]).sum(2, keepdims=True) < 0, -1.0, 1.0)
            share = barycentric(location, *dense_vertices[index].transpose(1, 0, 2))[:, :, None]
            relief[ray] = unit((hit * share).sum(1))
            best[ray] = far
        missed += int(np.isinf(best).sum())
        # Same frame as the shader: interpolated, not renormalised.
        t = (tangent[corner][:, :, :3] * w).sum(1)
        m = (normals[corner] * w).sum(1)
        b = np.cross(m, t) * tangent[corner[:, 0], 3:]
        frame = np.stack([t, b, m], axis=2)
        frame[np.abs(np.linalg.det(frame)) < 1e-6] = np.eye(3)
        local = np.linalg.solve(frame, relief[:, :, None])[:, :, 0]
        local = unit(local)
        local[:, 2] = np.maximum(local[:, 2], 0.05)
        local[:, :2] *= strength
        image[row[part], column[part]] = unit(local)
        covered[row[part], column[part]] = True
        progress(0.5 + 0.45 * min(1, (start + CHUNK) / len(row)))
    if not covered.any():
        raise ValueError("This mesh's UVs are empty.")
    nearest = ndimage.distance_transform_edt(~covered, return_distances=False, return_indices=True)
    image = image[nearest[0], nearest[1]]  # fill the gaps between islands, so that mipmaps do not bleed
    pixels = np.round((image * 0.5 + 0.5) * 255).astype(np.uint8)
    return {"vertices": vertices, "faces": faces, "uv": uv, "normals": normals, "tangents": tangent, "image": pixels,
            "missed": missed / len(row)}
