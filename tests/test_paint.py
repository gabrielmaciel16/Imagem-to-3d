"""Checks the finishing step applied to Hunyuan3D-Paint's output."""
import numpy as np
import trimesh
from PIL import Image

from paint_runner import finish_material


def textured(level):
    mesh = trimesh.creation.box()
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGB", (8, 8), (level,) * 3))
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.full((len(mesh.vertices), 2), 0.5), material=material)
    return mesh


def reference(level):
    picture = Image.new("RGBA", (8, 8), (255, 255, 255, 0))
    picture.paste((level, level, level, 255), (2, 2, 6, 6))
    return picture


def test_material_is_not_left_fully_metallic():
    mesh = textured(70)
    finish_material(mesh, [reference(70)])
    assert mesh.visual.material.metallicFactor == 0.0


def test_dark_texture_is_brought_to_the_brightness_of_the_images():
    mesh = textured(38)
    finish_material(mesh, [reference(71)])
    level = np.asarray(mesh.visual.material.baseColorTexture)[0, 0, 0]
    assert 68 <= level <= 74, level


def test_gain_is_limited_so_a_black_texture_is_not_blown_up():
    mesh = textured(10)
    finish_material(mesh, [reference(200)])
    assert np.asarray(mesh.visual.material.baseColorTexture)[0, 0, 0] <= 30


def test_painter_output_uses_a_simple_material():
    mesh = textured(70)
    mesh.visual.material = trimesh.visual.material.SimpleMaterial(image=Image.new("RGB", (8, 8), (38,) * 3))
    finish_material(mesh, [reference(71)])
    assert mesh.visual.material.metallicFactor == 0.0
    assert 68 <= np.asarray(mesh.visual.material.baseColorTexture)[0, 0, 0] <= 74


def test_brightness_is_measured_on_the_surface_not_on_the_whole_atlas():
    mesh = textured(20)                       # unused atlas area is dark
    atlas = mesh.visual.material.baseColorTexture.copy()
    atlas.paste((70, 70, 70), (3, 3, 6, 6))   # the faces sample here
    mesh.visual.material.baseColorTexture = atlas
    finish_material(mesh, [reference(70)])
    assert 68 <= np.asarray(mesh.visual.material.baseColorTexture)[4, 4, 0] <= 72


def test_hidden_dark_surfaces_do_not_brighten_the_front():
    mesh = textured(20)
    atlas = mesh.visual.material.baseColorTexture.copy()
    atlas.paste((70, 70, 70), (4, 0, 8, 8))
    mesh.visual.material.baseColorTexture = atlas
    front = mesh.vertices[mesh.faces].mean(axis=1)[:, 2] > 0.49          # faces looking at +Z
    mesh.unmerge_vertices()
    uv = np.tile([0.1, 0.5], (len(mesh.vertices), 1))
    uv[mesh.faces[front].ravel()] = [0.8, 0.5]
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mesh.visual.material)
    finish_material(mesh, [reference(70)])
    assert 68 <= np.asarray(mesh.visual.material.baseColorTexture)[4, 6, 0] <= 72


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
