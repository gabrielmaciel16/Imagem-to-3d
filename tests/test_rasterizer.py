"""Checks the PyTorch stand-in for Hunyuan3D-Paint's compiled rasterizer."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paint_compat"))
import custom_rasterizer as cr  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def draw(vertices, faces, size=64):
    pos = torch.tensor([vertices], dtype=torch.float32, device=DEVICE)
    tri = torch.tensor(faces, dtype=torch.int32, device=DEVICE)
    return cr.rasterize(pos, tri, (size, size)) + (tri,)


def test_triangle_covers_half_the_screen():
    faces, bary, _ = draw([[-1, -1, 0, 1], [1, -1, 0, 1], [-1, 1, 0, 1]], [[0, 1, 2]])
    covered = (faces > 0).float().mean().item()
    assert 0.45 < covered < 0.55, covered
    assert torch.allclose(bary[faces > 0].sum(-1), torch.ones((), device=DEVICE), atol=1e-4)


def test_smaller_depth_wins_regardless_of_face_order():
    near = [[-1, -1, -0.5, 1], [3, -1, -0.5, 1], [-1, 3, -0.5, 1]]
    far = [[-1, -1, 0.5, 1], [3, -1, 0.5, 1], [-1, 3, 0.5, 1]]
    faces, _, _ = draw(far + near, [[0, 1, 2], [3, 4, 5]])
    assert (faces == 2).all()


def test_interpolation_follows_screen_position():
    faces, bary, tri = draw([[-1, -1, 0, 1], [3, -1, 0, 1], [-1, 3, 0, 1]], [[0, 1, 2]])
    values = torch.tensor([[[0.0], [4.0], [0.0]]], device=DEVICE)  # x coordinate in half-screens
    out = cr.interpolate(values, faces, bary, tri)[0, :, :, 0]
    # pixel column c is sampled at screen x = c + 0.5, and x_ndc = -1 maps to screen 0.5
    assert abs(out[10, 1].item() - 2 * 1 / 63) < 1e-4, out[10, 1].item()
    assert abs(out[10, 63].item() - 2.0) < 1e-3, out[10, 63].item()


def test_many_small_and_large_triangles_in_one_call():
    big = [[-1, -1, 0.5, 1], [3, -1, 0.5, 1], [-1, 3, 0.5, 1]]
    small = [[0, 0, 0, 1], [0.2, 0, 0, 1], [0, 0.2, 0, 1]]
    faces, _, _ = draw(big + small, [[0, 1, 2], [3, 4, 5]])
    assert set(faces.unique().tolist()) == {1, 2}
    assert 10 < (faces == 2).sum().item() < 40


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
