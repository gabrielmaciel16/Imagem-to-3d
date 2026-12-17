"""Unit checks for seam filling, occlusion, alignment and region materials.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_texture
"""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import trimesh

import texture_runner as tr


def picture(size, box, color):
    """RGBA image with an opaque rectangle (x0, y0, x1, y1) of one color."""
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    x0, y0, x1, y1 = box
    rgba[y0:y1, x0:x1] = (*color, 255)
    return rgba


def test_a_few_see_through_pixels_do_not_count_as_a_removed_background():
    """A crop with one faint edge column still has its white sheet behind it."""
    calls = []

    def remover(image):
        calls.append(image.size)
        return Image.fromarray(picture(100, (30, 10, 70, 90), (60, 60, 60)))

    with tempfile.TemporaryDirectory() as temp:
        crop = np.full((100, 100, 4), 255, dtype=np.uint8)
        crop[10:90, 30:70, :3] = 60
        crop[:, -1, 3] = 213
        crop[0, 0, 3] = 0
        Image.fromarray(crop).save(Path(temp) / "crop.png")
        rgba, _ = tr.load_view(Path(temp) / "crop.png", [remover])
        assert calls, "background must be removed"
        assert rgba[5, 5, 3] == 0
        calls.clear()
        Image.fromarray(picture(100, (30, 10, 70, 90), (60, 60, 60))).save(Path(temp) / "cut.png")
        tr.load_view(Path(temp) / "cut.png", [remover])
        assert not calls, "a real cut-out is used as it is"


def tilted_model():
    """No symmetry, so a wrong camera angle cannot fit as well as the right one."""
    parts = []
    for size, place in (((1, 2, 0.5), (0, 0, 0)), ((0.6, 0.3, 0.9), (0.5, 0.8, 0.4)),
                        ((0.3, 0.3, 1.2), (-0.4, -0.5, 0.5))):
        part = trimesh.creation.box(size)
        part.apply_translation(place)
        parts.append(part)
    return trimesh.util.concatenate(parts)


def test_picture_is_not_stretched_more_one_way_than_the_other():
    """A camera has one scale; free scales would hide a wrong viewing angle."""
    mask = np.ones((200, 100), dtype=np.uint8)
    alpha = picture(300, (50, 100, 250, 200), (1, 1, 1))[:, :, 3]   # twice as wide as tall
    (sx, sy, _, _), _ = tr.align_silhouette(mask, alpha)
    assert abs(sx / sy - 1) <= tr.MAX_STRETCH + 1e-6, (sx, sy)


def test_camera_tilt_is_recovered_from_the_silhouette():
    """A "top view" drawing is usually a high three-quarter look, not straight down."""
    mesh = tilted_model()
    for name, tilt in (("top", -35), ("front", 14)):
        direction, horizontal, vertical = tr.view_axes(name, pitch=tilt)
        points = np.column_stack((mesh.vertices @ horizontal, mesh.vertices @ vertical))
        mask = tr.silhouette(points, mesh.faces, size=300)[0]
        rgba = np.zeros((mask.shape[0] + 20, mask.shape[1] + 20, 4), dtype=np.uint8)
        rgba[10:-10, 10:-10][mask > 0] = (90, 90, 90, 255)
        with tempfile.TemporaryDirectory() as temp:
            Image.fromarray(rgba).save(Path(temp) / f"{name}.png")
            view = tr.prepare_views(Path(temp), mesh)[0]
        assert view["iou"] > 0.95, (name, view["iou"], view["pitch"])
        assert abs(view["pitch"] - tilt) <= 4, (name, view["pitch"])


def test_gutter_takes_color_of_nearest_island():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    covered = np.zeros((32, 32), dtype=bool)
    image[4:10, 4:10], covered[4:10, 4:10] = (250, 0, 0), True
    image[4:10, 20:26], covered[4:10, 20:26] = (0, 0, 10), True
    filled = tr.fill_gutter(image, covered)
    # A max-based dilation would push red over the darker blue neighbour.
    assert tuple(filled[6, 11]) == (250, 0, 0)
    assert tuple(filled[6, 19]) == (0, 0, 10)
    assert tuple(filled[31, 31]) != (0, 0, 0)


def test_occluded_surface_does_not_receive_front_color():
    far = trimesh.creation.box((1, 1, 0.1))
    near = trimesh.creation.box((0.4, 0.4, 0.1))
    near.apply_translation((0, 0, 1))
    mesh = trimesh.util.concatenate([far, near])
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        front = picture(128, (14, 14, 114, 114), (200, 20, 20))
        front[44:84, 44:84, :3] = (20, 200, 20)
        Image.fromarray(front).save(folder / "front.png")
        views = tr.prepare_views(folder, mesh)
        points = np.array([[0, 0, 0.05], [0, 0, 1.05]], dtype=np.float32)
        normals = np.array([[0, 0, 1], [0, 0, 1]], dtype=np.float32)
        _, weight = tr.sample_view(views[0], points, normals)
    assert weight[0] == 0, "hidden face must not see the camera"
    assert weight[1] > 0


def test_alignment_corrects_a_bad_bounding_box():
    mesh = trimesh.creation.box((1, 2, 0.5))
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        image = picture(200, (60, 20, 140, 180), (90, 90, 90))
        # A stray speck stretches the bounding box, as leftover background does.
        image[190:194, 190:194] = (90, 90, 90, 255)
        Image.fromarray(image).save(folder / "front.png")
        view = tr.prepare_views(folder, mesh)[0]
    x, y = tr.project(view, np.array([[-0.5, 1.0, 0.25], [0.5, -1.0, 0.25]]))
    assert abs(x[0] - 60) < 5 and abs(x[1] - 140) < 5, x
    assert abs(y[0] - 20) < 6 and abs(y[1] - 180) < 6, y


def test_unseen_texels_borrow_nearby_colors():
    positions = np.array([[0, 0, 0], [0.01, 0, 0], [10, 0, 0], [10.01, 0, 0]], dtype=np.float32)
    colors = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float32)
    seen = np.array([True, False, True, False])
    out = tr.fill_unseen(positions, colors, seen)
    assert out[1][0] > 0.9 and out[3][2] > 0.9, out


def test_materials_follow_the_chosen_colors():
    colors = np.array([[[200, 200, 210]] * 8 + [[120, 30, 30]] * 8] * 16, dtype=np.uint8)
    orm = tr.material_map(colors, [{"color": "#c8c8d2", "material": "metal"},
                                   {"color": "#781e1e", "material": "fabric"}])
    assert orm[8, 2, 2] > 200 and orm[8, 13, 2] == 0, "blue channel is metallic"
    assert orm[8, 2, 1] < orm[8, 13, 1], "green channel is roughness"


def test_palette_finds_the_two_colors():
    colors = np.array([[200, 200, 210]] * 500 + [[120, 30, 30]] * 500, dtype=np.uint8)
    palette = tr.palette(colors, 2)
    assert len(palette) == 2 and abs(sum(p["share"] for p in palette) - 1) < 0.01


def test_bake_has_no_normal_map_unless_asked():
    mesh = trimesh.creation.box()
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        Image.fromarray(picture(128, (14, 14, 114, 114), (200, 20, 20))).save(folder / "front.png")
        views = tr.prepare_views(folder, mesh)
        plain, info = tr.bake(mesh, views, 256)
        bumped, _ = tr.bake(mesh, views, 256, normal_strength=0.5,
                            materials=[{"color": "#c81414", "material": "metal"}])
    assert plain.visual.material.normalTexture is None
    assert bumped.visual.material.normalTexture is not None
    assert bumped.visual.material.metallicRoughnessTexture is not None
    assert info["palette"] and info["views"][0]["name"] == "front"


def profile(folder, name, face_left):
    """Profile picture of the nose-box mesh, facing the chosen side of the image."""
    image = picture(200, (60, 20, 140, 180), (90, 90, 90))
    if face_left:
        image[30:60, 30:60] = (90, 90, 90, 255)
    else:
        image[30:60, 140:170] = (90, 90, 90, 255)
    Image.fromarray(image).save(folder / f"{name}.png")


def nose_mesh():
    body = trimesh.creation.box((0.5, 2, 1))
    nose = trimesh.creation.box((0.3, 0.375, 0.375))
    nose.apply_translation((0, 0.6875, 0.6875))  # +Z is the front
    return trimesh.util.concatenate([body, nose])


def front_is_on_image_left(view):
    x, _ = tr.project(view, np.array([[0, 0, 0.5], [0, 0, -0.5]], dtype=np.float32))
    return x[0] < x[1]


def test_side_views_follow_the_shape_model_convention():
    # The official example "left.png" faces the left edge of the picture.
    for name, face_left in (("left", True), ("right", False)):
        with tempfile.TemporaryDirectory() as temp:
            profile(Path(temp), name, face_left)
            view = tr.prepare_views(Path(temp), nose_mesh())[0]
        assert front_is_on_image_left(view) == face_left, name
        assert not view["mirrored"], name


def test_mislabelled_side_view_is_detected():
    with tempfile.TemporaryDirectory() as temp:
        profile(Path(temp), "left", face_left=False)
        view = tr.prepare_views(Path(temp), nose_mesh())[0]
    assert view["mirrored"] and not front_is_on_image_left(view)


if __name__ == "__main__":
    failed = 0
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                print("PASS", name)
            except Exception as exc:
                failed += 1
                print("FAIL", name, type(exc).__name__, str(exc)[:200])
    raise SystemExit(failed)
