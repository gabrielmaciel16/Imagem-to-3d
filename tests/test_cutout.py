"""Background removal shared by the shape, texture and AI texture steps.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_cutout
"""

import time

from PIL import Image, ImageDraw

import cutout


def figure():
    picture = Image.new("RGB", (240, 400), "white")
    draw = ImageDraw.Draw(picture)
    draw.ellipse((80, 20, 160, 100), fill=(60, 60, 70))
    draw.rectangle((70, 100, 170, 380), fill=(60, 60, 70))
    return picture


def test_background_is_removed_on_the_processor():
    """The default session asks for the GPU, fails, and runs about 35 times slower."""
    out = cutout.remove_background(figure())
    assert out.mode == "RGBA" and out.size == (240, 400)
    assert out.getpixel((5, 5))[3] == 0
    assert cutout.session().inner_session.get_providers() == ["CPUExecutionProvider"]
    started = time.time()
    cutout.remove_background(figure())
    assert time.time() - started < 5


def test_cut_out_picture_is_kept_as_it_is():
    picture = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    picture.paste((90, 90, 90, 255), (10, 10, 40, 40))
    assert cutout.ensure_cutout(picture) is picture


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
