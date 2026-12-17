"""Light mesh version: decimation, surface lookup and normal baking.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_lod
"""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import trimesh

import mesh_lod
import texture_runner as tr


def cut_out(color, size=128):
    """An already cut-out picture: a colored square with a see-through border."""
    picture = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    border = max(1, size // 32)
    picture.paste((*color, 255), (border, border, size - border, size - border))
    return picture


def test_decimation_reaches_the_target_and_stays_closed():
    mesh = trimesh.creation.icosphere(subdivisions=5)          # 20480 faces
    light = mesh_lod.decimate(mesh, 2000)
    assert len(light.faces) <= 2000
    assert light.is_watertight and light.volume > 0.95 * mesh.volume


def test_small_mesh_is_left_alone():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    assert len(mesh_lod.decimate(mesh, 10000).faces) == len(mesh.faces)


def test_surface_lookup_returns_nearest_point_and_its_normal():
    sphere = trimesh.creation.icosphere(subdivisions=4)
    directions = trimesh.creation.icosphere(subdivisions=2).vertices
    points, normals = mesh_lod.closest_surface(sphere, directions * 1.05, directions)
    assert np.abs(np.linalg.norm(points, axis=1) - 1).max() < 0.01
    assert (normals * directions).sum(axis=1).min() > 0.99


def test_thin_parts_keep_the_side_that_faces_the_same_way():
    slab = trimesh.creation.box((1, 1, 0.02))
    point = np.array([[0.1, 0.1, -0.005]])                     # nearer to the back side
    found, normal = mesh_lod.closest_surface(slab, point, np.array([[0.0, 0.0, 1.0]]))
    assert found[0, 2] > 0 and normal[0, 2] > 0.5


def test_quad_remesh_gives_a_closed_mesh_near_the_target():
    """Instant Meshes lays quads along the shape; the GLB stores each quad as two triangles."""
    assert mesh_lod.quads_ready(), "tools/instant-meshes is missing"
    mesh = trimesh.creation.capsule(height=1.5, radius=0.4, count=[64, 64])
    quads = mesh_lod.quad_remesh(mesh, 2000)
    assert 1500 <= len(quads.faces) / 2 <= 2600, len(quads.faces)
    assert quads.is_watertight
    assert abs(quads.volume - mesh.volume) < 0.05 * mesh.volume


def frame_of(mesh, face):
    """World direction of +u and +v on one face, solved from its UVs."""
    corners, uv = mesh.vertices[mesh.faces[face]], mesh.visual.uv[mesh.faces[face]]
    edges = corners[1:] - corners[0]
    du, dv = np.linalg.solve(uv[1:] - uv[0], edges)
    return du / np.linalg.norm(du), dv / np.linalg.norm(dv)


def test_normal_map_carries_the_tilt_of_the_detailed_surface():
    flat = trimesh.Trimesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    angle = np.radians(20)
    tilted = flat.copy()
    tilted.apply_transform(trimesh.transformations.rotation_matrix(angle, (0, 1, 0)))
    tilted = tilted.subdivide().subdivide()
    with tempfile.TemporaryDirectory() as temp:
        cut_out((90, 90, 90), 64).save(Path(temp) / "front.png")
        views = tr.prepare_views(Path(temp), tilted)
    textured, _ = tr.bake(flat, views, 256, source=tilted)
    normal_texture = np.asarray(textured.visual.material.normalTexture, dtype=np.float32) / 127.5 - 1
    u, v = textured.visual.uv[textured.faces[0]].mean(axis=0)
    local = normal_texture[int(round((1 - v) * 255)), int(round(u * 255))]
    du, dv = frame_of(textured, 0)
    world = du * local[0] + dv * local[1] + np.array([0, 0, 1]) * local[2]
    expected = np.array([np.sin(angle), 0, np.cos(angle)])
    assert np.dot(world / np.linalg.norm(world), expected) > 0.995, world
    assert len(textured.faces) == 2, "the light geometry is what gets exported"


if __name__ == "__main__":
    failed = 0
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                print("PASS", name)
            except Exception as exc:
                failed += 1
                print("FAIL", name, type(exc).__name__, str(exc)[:300])
    raise SystemExit(failed)
