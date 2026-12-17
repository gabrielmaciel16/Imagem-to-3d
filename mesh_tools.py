"""Repair generated meshes: weld, drop degenerate faces and close holes."""

import numpy as np
import trimesh


def repair(mesh):
    """Return a repaired copy. Lost detail is not recovered, only openings closed."""
    mesh = mesh.copy()
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if not mesh.is_watertight:
        mesh.fill_holes()
    if not mesh.is_watertight:
        try:
            import pymeshlab
        except ImportError:
            pass
        else:
            workspace = pymeshlab.MeshSet()
            workspace.add_mesh(pymeshlab.Mesh(np.asarray(mesh.vertices, dtype=np.float64),
                                              np.asarray(mesh.faces, dtype=np.int32)))
            workspace.meshing_repair_non_manifold_edges()
            workspace.meshing_close_holes(maxholesize=2000, selfintersection=False)
            result = workspace.current_mesh()
            mesh = trimesh.Trimesh(result.vertex_matrix(), result.face_matrix(), process=True)
    trimesh.repair.fix_normals(mesh, multibody=True)
    print("Malha fechada" if mesh.is_watertight else "Aviso: a malha continua com aberturas", flush=True)
    return mesh
