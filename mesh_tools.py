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


def mirror_plane(mesh):
    """X of the plane that best mirrors the mesh onto itself (the character's centre line).

    The middle of the bounding box is a poor guess when one side carries
    something the other does not, so the plane is searched around it.
    """
    from scipy.spatial import cKDTree

    vertices = np.asarray(mesh.vertices)
    sample = vertices[:: max(1, len(vertices) // 4000)]
    tree = cKDTree(vertices)
    width = float(np.ptp(vertices[:, 0])) or 1.0

    def gap(centre):
        mirrored = sample.copy()
        mirrored[:, 0] = 2 * centre - mirrored[:, 0]
        return float(np.mean(tree.query(mirrored)[0]))

    best = float(vertices[:, 0].min() + vertices[:, 0].max()) / 2
    for step in (0.05, 0.01, 0.002, 0.0004):
        candidates = best + np.arange(-5, 6) * step * width
        best = float(min(candidates, key=gap))
    return best


def symmetrize(mesh, keep):
    """Keep the character's left (+X) or right (-X) half and mirror it over the other.

    `keep` is "left", "right" or "off". Anything only on the dropped side is lost.
    """
    if keep not in ("left", "right"):
        return mesh
    centre = mirror_plane(mesh)
    normal = np.array([1.0 if keep == "left" else -1.0, 0.0, 0.0])
    sliced = trimesh.intersections.slice_faces_plane(np.asarray(mesh.vertices), np.asarray(mesh.faces),
                                                     normal, (centre, 0.0, 0.0))
    vertices, faces = np.array(sliced[0]), sliced[1]
    on_plane = np.abs(vertices[:, 0] - centre) < 1e-6 * max(1.0, float(np.ptp(vertices)))
    vertices[on_plane, 0] = centre  # both halves must meet on exactly the same points
    half = trimesh.Trimesh(vertices, faces, process=False)
    mirrored = half.copy()
    mirrored.vertices[:, 0] = 2 * centre - mirrored.vertices[:, 0]
    mirrored.invert()  # mirroring turns the faces inside out
    print(f"Simetria: lado {'esquerdo' if keep == 'left' else 'direito'} copiado para o outro", flush=True)
    return repair(trimesh.util.concatenate([half, mirrored]))
