"""Finding and naming the poses of a turnaround sheet.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_sheet_views
"""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sheet_views


def body(draw, x, y, scale=1.0, side=False, colour=(70, 70, 80)):
    """A rough figure 400 px tall; the side view has its nose and pack on one side only."""
    s = lambda v: int(v * scale)
    if side:
        draw.ellipse((x + s(-35), y, x + s(35), y + s(70)), fill=colour)
        draw.polygon([(x + s(30), y + s(25)), (x + s(60), y + s(40)), (x + s(30), y + s(50))], fill=colour)
        draw.rectangle((x + s(-30), y + s(70), x + s(30), y + s(230)), fill=colour)
        draw.rectangle((x + s(-75), y + s(80), x + s(-30), y + s(200)), fill=colour)
        draw.rectangle((x + s(-20), y + s(230), x + s(20), y + s(400)), fill=colour)
    else:
        draw.ellipse((x + s(-35), y, x + s(35), y + s(70)), fill=colour)
        draw.rectangle((x + s(-60), y + s(70), x + s(60), y + s(230)), fill=colour)
        for sign in (-1, 1):
            draw.polygon([(x + sign * s(60), y + s(75)), (x + sign * s(110), y + s(200)),
                          (x + sign * s(90), y + s(210)), (x + sign * s(55), y + s(110))], fill=colour)
            draw.rectangle((x + min(sign * s(15), sign * s(50)), y + s(230),
                            x + max(sign * s(15), sign * s(50)), y + s(400)), fill=colour)


def font(size):
    for name in ("arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def sheet(labels):
    """Four poses in a row under a title bar, crossed by thin reference lines."""
    picture = Image.new("RGB", (1600, 640), (242, 242, 242))
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, 1600, 40), fill=(30, 30, 30))
    for y in (130, 300, 470, 590):
        draw.line((0, y, 1600, y), fill=(150, 150, 150), width=1)
    centres = (200, 560, 920, 1280)
    body(draw, centres[0], 120)                   # front
    body(draw, centres[1], 120, side=True)        # side
    body(draw, centres[2], 120)                   # back looks the same as the front
    draw.rectangle((1440, 330, 1460, 520), fill=(160, 160, 160))   # human scale bar
    draw.ellipse((1436, 300, 1464, 330), fill=(160, 160, 160))
    body(draw, centres[3], 120, side=True)
    for x, y, text in zip(centres + (1450,), (85,) * 4 + (275,), labels):
        if text:
            draw.text((x, y), text, fill=(20, 20, 20), font=font(26 if y == 85 else 18), anchor="mm")
    return picture


def analyse(picture, **options):
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "folha.png"
        picture.save(path)
        return sheet_views.analyze(path, **options)


def test_words_name_the_view():
    cases = {"FRONT VIEW": "front", "BACK VIEW": "back", "LEFT SIDE VIEW": "left", "RIGHT SIDE VIEW": "right",
             "TOP-DOWN VIEW": "top", "3/4 VIEW": "front_left_34", "BACK 3/4 RIGHT": "back_right_34",
             "Vista frontal": "front", "COSTAS": "back", "Lado direito": "right", "Vista de cima": "top",
             "PROFILE": "left", "HUMAN SCALE 1.80M": "skip", "Escala humana": "skip", "CINZA ESCURO": None,
             "HEAD TOP": None}
    for text, view in cases.items():
        assert sheet_views.view_from_text(text) == view, (text, sheet_views.view_from_text(text))


def test_poses_are_found_one_by_one_through_title_bar_and_lines():
    found = analyse(sheet([None] * 5), read_text=False)
    assert len(found) == 4, found
    centres = [(view["bounds"][0] + view["bounds"][2]) / 2 * 1600 for view in found]
    assert all(abs(a - b) < 60 for a, b in zip(centres, (200, 560, 920, 1280))), centres
    for view in found:
        x0, y0, x1, y1 = view["bounds"]
        assert y0 * 640 > 90 and y1 * 640 < 560, view   # no title bar, labels or floor below


def test_without_text_the_shape_decides():
    views = [view["view"] for view in analyse(sheet([None] * 5), read_text=False)]
    assert views == ["front", "left", "back", "right"], views


def test_written_labels_win_and_the_human_scale_is_left_out():
    labels = ["BACK VIEW", "LEFT SIDE VIEW", "FRONT VIEW", "RIGHT SIDE VIEW", "HUMAN SCALE"]
    found = analyse(sheet(labels))
    assert [view["view"] for view in found] == ["back", "left", "front", "right"], found
    assert all(view["how"] == "texto" for view in found), found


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
