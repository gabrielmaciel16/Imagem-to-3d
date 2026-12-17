"""Left/right symmetry of a generated shape.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_symmetry
"""

import numpy as np
from scipy.spatial import cKDTree
import trimesh

import mesh_tools


def lopsided(offset=0.3):
    """A body centred at x=offset with an extra block on the character's right (-X)."""
    body = trimesh.creation.capsule(height=1.6, radius=0.35, count=[24, 24])
    body.apply_translation((offset, 0, 0))
    arm = trimesh.creation.box((0.5, 0.2, 0.2))
    arm.apply_translation((offset - 0.5, 0.2, 0))
    return trimesh.util.concatenate([body, arm])


def mirror_gap(mesh, centre):
    mirrored = mesh.vertices.copy()
    mirrored[:, 0] = 2 * centre - mirrored[:, 0]
    return cKDTree(mesh.vertices).query(mirrored)[0].max()


def test_mirror_plane_is_found_off_centre():
    mesh = trimesh.creation.capsule(height=1.6, radius=0.35, count=[24, 24])
    mesh.apply_translation((0.3, 0, 0))
    extra = trimesh.creation.box((0.3, 0.3, 0.3))
    extra.apply_translation((0.3, 1.1, 0))          # centred, so the plane stays at 0.3
    mesh = trimesh.util.concatenate([mesh, extra])
    assert abs(mesh_tools.mirror_plane(mesh) - 0.3) < 0.01


def test_kept_side_is_mirrored_onto_the_other():
    for keep, has_block in (("right", True), ("left", False)):
        mesh = lopsided()
        result = mesh_tools.symmetrize(mesh, keep)
        centre = mesh_tools.mirror_plane(result)
        assert mirror_gap(result, centre) < 0.02, keep
        assert result.is_watertight, keep
        block = result.vertices[:, 0].max() - centre > 0.6
        assert block == has_block, (keep, result.bounds)


def test_off_leaves_the_mesh_alone():
    mesh = lopsided()
    assert mesh_tools.symmetrize(mesh, "off") is mesh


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
