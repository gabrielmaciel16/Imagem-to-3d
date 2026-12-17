"""Hunyuan 2.1 as the shape of a turnaround model, with a stand-in for the engine.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_shape21
"""

from pathlib import Path
import sys
import tempfile

from PIL import Image

import shape21

FAKE = """
import argparse, sys, trimesh
from PIL import Image
p = argparse.ArgumentParser()
p.add_argument("--engine"); p.add_argument("--image"); p.add_argument("--output"); p.add_argument("--no-remove-bg", action="store_true")
a = p.parse_args()
picture = Image.open(a.image)
assert a.engine == "hunyuan21" and a.no_remove_bg
assert picture.mode == "RGBA" and picture.width == picture.height, "square cut-out"
assert picture.getpixel((0, 0))[3] == 0
trimesh.creation.box((1, 2, 0.5)).export(a.output)
"""


def test_front_picture_is_squared_and_the_engine_mesh_comes_back():
    with tempfile.TemporaryDirectory() as temp:
        runner = Path(temp) / "fake.py"
        runner.write_text(FAKE, encoding="utf-8")
        picture = Image.new("RGBA", (60, 200), (0, 0, 0, 0))
        picture.paste((90, 90, 90, 255), (10, 10, 50, 190))
        mesh = shape21.generate(picture, sys.executable, runner)
        assert len(mesh.faces) == 12


def test_engine_failure_is_reported_with_its_message():
    with tempfile.TemporaryDirectory() as temp:
        runner = Path(temp) / "fail.py"
        runner.write_text("import sys; sys.exit('sem memoria de video')", encoding="utf-8")
        try:
            shape21.generate(Image.new("RGBA", (8, 8), (1, 1, 1, 255)), sys.executable, runner)
        except RuntimeError as exc:
            assert "sem memoria de video" in str(exc)
        else:
            raise AssertionError("must fail")


def test_automatic_engine_falls_back_to_the_multiview_model():
    calls = []

    def broken(front):
        calls.append("21")
        raise RuntimeError("sem memoria")

    def working(front):
        calls.append("21")
        return "malha 21"

    def multiview():
        calls.append("mv")
        return "malha mv"

    assert shape21.choose("auto", None, working, multiview, available=True) == "malha 21"
    assert shape21.choose("auto", None, broken, multiview, available=True) == "malha mv"
    assert shape21.choose("auto", None, working, multiview, available=False) == "malha mv"
    assert calls == ["21", "21", "mv", "mv"]
    try:
        shape21.choose("21", None, broken, multiview, available=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("an explicit choice must not be replaced silently")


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
