"""Light version of a mesh, and what is needed to bake the lost detail onto it."""

from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree
import trimesh

INSTANT_MESHES = Path(__file__).resolve().parent / "tools" / "instant-meshes" / "Instant Meshes.exe"


def decimate(mesh, faces):
    """Quadric edge collapse down to about `faces` triangles, keeping the mesh closed."""
    mesh = mesh.copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    if len(mesh.faces) <= faces:
        return mesh
    import pymeshlab

    meshes = pymeshlab.MeshSet()
    meshes.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    meshes.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, preservenormal=True,
                                                    preservetopology=True)
    reduced = meshes.current_mesh()
    return trimesh.Trimesh(reduced.vertex_matrix(), reduced.face_matrix(), process=True)


def closest_surface(mesh, points, normals, neighbours=12):
    """Nearest point of a detailed mesh, and its smooth normal, for each query point.

    `normals` says which way each query faces, so that thin parts do not borrow
    from the surface on their other side.
    """
    triangles = np.asarray(mesh.triangles)
    face_normals = np.asarray(mesh.face_normals)
    corner_normals = np.asarray(mesh.vertex_normals)[mesh.faces]
    tree = cKDTree(triangles.mean(axis=1))
    k = min(neighbours, len(triangles))
    found = np.empty((len(points), 3), dtype=np.float32)
    smooth = np.empty((len(points), 3), dtype=np.float32)
    for start in range(0, len(points), 100_000):
        query = np.asarray(points[start:start + 100_000], dtype=np.float64)
        facing = np.asarray(normals[start:start + 100_000], dtype=np.float64)
        _, faces = tree.query(query, k=k, workers=-1)
        faces = faces.reshape(len(query), k)
        repeated = np.repeat(query, k, axis=0)
        nearest = trimesh.triangles.closest_point(triangles[faces.ravel()], repeated)
        distance = np.einsum("ij,ij->i", nearest - repeated, nearest - repeated).reshape(len(query), k)
        distance += 1e9 * (np.einsum("ijk,ik->ij", face_normals[faces], facing) < 0)
        best = np.argmin(distance, axis=1)
        rows = np.arange(len(query))
        chosen = faces[rows, best]
        position = nearest.reshape(len(query), k, 3)[rows, best]
        weights = trimesh.triangles.points_to_barycentric(triangles[chosen], position)
        weights = np.clip(np.nan_to_num(weights, nan=1 / 3), 0, 1)
        normal = np.einsum("ij,ijk->ik", weights, corner_normals[chosen])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        found[start:start + len(query)] = position
        smooth[start:start + len(query)] = normal
    return found, smooth


def tangent_frame(vertices, faces, uv, normals):
    """Per-vertex tangent (+u) and bitangent (+v), at right angles to the normal."""
    edges = vertices[faces[:, 1:]] - vertices[faces[:, :1]]
    steps = uv[faces[:, 1:]] - uv[faces[:, :1]]
    determinant = steps[:, 0, 0] * steps[:, 1, 1] - steps[:, 1, 0] * steps[:, 0, 1]
    sign = np.sign(determinant)[:, None]
    tangent = (edges[:, 0] * steps[:, 1, 1:2] - edges[:, 1] * steps[:, 0, 1:2]) * sign
    bitangent = (edges[:, 1] * steps[:, 0, 0:1] - edges[:, 0] * steps[:, 1, 0:1]) * sign
    tangents, bitangents = np.zeros_like(vertices), np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(tangents, faces[:, corner], tangent)
        np.add.at(bitangents, faces[:, corner], bitangent)
    tangents -= normals * np.einsum("ij,ij->i", tangents, normals)[:, None]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    across = np.cross(normals, tangents)
    handedness = np.where(np.einsum("ij,ij->i", across, bitangents) < 0, -1.0, 1.0)
    return tangents, across * handedness[:, None]


def quads_ready():
    return INSTANT_MESHES.is_file()


def quad_remesh(mesh, quads):
    """Even quad mesh of about `quads` faces from Instant Meshes, stored as triangle pairs.

    Quads follow the shape, which suits editing and rigging; the small detail is
    carried by the normal map baked from the original afterwards.
    """
    from mesh_tools import repair

    with tempfile.TemporaryDirectory() as temp:
        source, output = Path(temp) / "in.obj", Path(temp) / "out.obj"
        mesh.export(source)
        # In pure-quad mode every face of the field is split in four, so ask for a quarter.
        result = subprocess.run([str(INSTANT_MESHES), "-o", str(output), "-f", str(max(100, quads // 4)),
                                 "-d", "-c", "30", str(source)], capture_output=True, text=True, timeout=1800)
        if result.returncode or not output.is_file():
            raise RuntimeError("Instant Meshes falhou: " + (result.stderr or result.stdout)[-800:])
        remeshed = trimesh.load(output, force="mesh", process=False)
    remeshed.merge_vertices()
    parts = remeshed.split(only_watertight=False)
    if len(parts) > 1:  # loose bits the field could not tie to the body
        keep = [part for part in parts if len(part.faces) >= 0.01 * len(remeshed.faces)]
        remeshed = trimesh.util.concatenate(keep)
    print(f"Malha de quadriláteros: {len(remeshed.faces) // 2} quadriláteros", flush=True)
    return repair(remeshed)
