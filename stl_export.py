"""STL for 3D printing: millimetres, Z up, standing on the bed."""

import numpy as np
import trimesh

import mesh_tools


def stl_bytes(path, height):
    mesh = trimesh.load(path, force="mesh")
    mesh.merge_vertices(merge_tex=True, merge_norm=True)  # seams would read as holes
    if not mesh.is_watertight:
        mesh = mesh_tools.repair(mesh)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))  # Y up to Z up
    low, high = mesh.bounds
    mesh.apply_translation([-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]])
    mesh.apply_scale(height / (high[2] - low[2]))
    return mesh.export(file_type="stl")
