"""Find the poses of a turnaround sheet and name each one.

Each pose is a blob that stands out from the sheet's background. Its name
comes from the label written next to it (read with the OCR built into
Windows) and, when there is none, from its shape: front and back views are
mirror-symmetric, side views are not. The texture step later checks every
side and three-quarter view against the model and swaps left and right when
the silhouette says so, so a wrong side here is corrected there.
"""

from pathlib import Path
import json
import re
import subprocess
import tempfile
import unicodedata

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OCR_SCRIPT = ROOT / "ocr_windows.ps1"
OCR_MAX_SIDE = 2600  # Windows OCR refuses larger pictures
WORK_MAX_SIDE = 2000  # finding the poses needs no more than this


def plain(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", text.upper()).strip()


def view_from_text(text):
    """View named by a label, "skip" for a human-scale figure, None for anything else."""
    t = plain(text)
    words = set(re.findall(r"[A-Z]+", t))
    has = lambda *options: any(option in words for option in options) or any(
        option in t for option in options if " " in option or not option.isalpha())
    if has("HUMAN", "HUMANO", "HUMANA", "ESCALA", "SCALE", "MANNEQUIN"):
        return "skip"
    quarter = has("3/4", "3 / 4", "THREE-QUARTER", "QUARTER", "QUARTOS", "TRES QUARTOS")
    back = has("BACK", "REAR", "COSTAS", "TRAS", "TRASEIRA", "TRASEIRO", "VERSO")
    left = has("LEFT", "ESQUERDA", "ESQUERDO", "ESQ")
    right = has("RIGHT", "DIREITA", "DIREITO", "DIR")
    if quarter:
        return f"{'back' if back else 'front'}_{'right' if right else 'left'}_34"
    if has("TOP", "TOP-DOWN", "CIMA", "SUPERIOR", "OVERHEAD") and not has("HEAD"):
        return "top"
    if has("BOTTOM", "INFERIOR") and not has("SOLE", "SOLA"):
        return "bottom"
    if back:
        return "back"
    if left:
        return "left"
    if right:
        return "right"
    if has("FRONT", "FRENTE", "FRONTAL"):
        return "front"
    if has("SIDE", "LATERAL", "PROFILE", "PERFIL"):
        return "left"
    return None


def read_text(path):
    """Lines of text with their boxes in the picture's pixels; [] when OCR is unavailable."""
    with Image.open(path) as picture:
        size = picture.size
        scale = min(1.0, OCR_MAX_SIDE / max(size))
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "ocr.png"
            picture.convert("RGB").resize((round(size[0] * scale), round(size[1] * scale))).save(source)
            try:
                result = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                         str(OCR_SCRIPT), "-Image", str(source)],
                                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                                        timeout=120)
                lines = json.loads(result.stdout.lstrip("﻿"), strict=False) if result.returncode == 0 else []
            except (OSError, ValueError, subprocess.TimeoutExpired):
                return []
    return [{"text": line["text"], "box": [line["x"] / scale, line["y"] / scale,
                                         (line["x"] + line["w"]) / scale, (line["y"] + line["h"]) / scale]}
            for line in lines or [] if line.get("text")]


def background(lab):
    """The most common colour, which is the sheet's background."""
    quantised = (lab // 8).reshape(-1, 3).astype(np.int32)
    keys = quantised[:, 0] * 1024 + quantised[:, 1] * 32 + quantised[:, 2]
    key = int(np.bincount(keys).argmax())
    return np.array([key // 1024, (key // 32) % 32, key % 32], dtype=np.float32) * 8 + 4


def find_blobs(rgb):
    """Boxes of everything that stands out, with thin lines and text strokes removed."""
    height, width = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    mask = (np.linalg.norm(lab.astype(np.float32) - background(lab), axis=2) > 12).astype(np.uint8)
    k = max(3, round(min(height, width) / 180)) | 1
    core = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    boxes = [[x, y, x + w, y + h, [i]] for i, (x, y, w, h, area) in enumerate(stats) if i and area > (3 * k) ** 2]
    merged = True
    while merged:  # loose pieces of one figure (a floating strand, a separate pack) lie inside its box
        merged = False
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                first, second = boxes[a], boxes[b]
                across = max(0, min(first[2], second[2]) - max(first[0], second[0]))
                down = max(0, min(first[3], second[3]) - max(first[1], second[1]))
                smaller = min((first[2] - first[0]) * (first[3] - first[1]),
                              (second[2] - second[0]) * (second[3] - second[1]))
                if across * down > 0.6 * smaller:
                    boxes[a] = [min(first[0], second[0]), min(first[1], second[1]),
                                max(first[2], second[2]), max(first[3], second[3]), first[4] + second[4]]
                    del boxes[b]
                    merged = True
                    break
            if merged:
                break
    blobs = []
    for x0, y0, x1, y1, ids in boxes:
        if (x1 - x0) > 4 * (y1 - y0):  # title bars and strips of swatches
            continue
        part = np.isin(labels[y0:y1, x0:x1], ids).astype(np.uint8)
        contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(part)
        cv2.drawContours(filled, contours, -1, 1, -1)
        centre = int(round((filled * np.arange(x1 - x0)).sum() / max(1, filled.sum())))
        half = min(centre, x1 - x0 - centre)
        left, right = filled[:, centre - half:centre], filled[:, centre:centre + half][:, ::-1]
        symmetry = (left & right).sum() / max(1, (left | right).sum())
        blobs.append({"box": [int(x0), int(y0), int(x1), int(y1)], "symmetry": float(symmetry)})
    return blobs


def main_row(blobs):
    """Poses of the main row(s): as tall as the tallest, or inside its band and not tiny."""
    tallest = max(b["box"][3] - b["box"][1] for b in blobs)
    big = [b for b in blobs if b["box"][3] - b["box"][1] >= 0.6 * tallest]
    rows = []
    for blob in sorted(big, key=lambda b: b["box"][1]):
        for row in rows:
            if min(row[1], blob["box"][3]) - max(row[0], blob["box"][1]) > 0.5 * (blob["box"][3] - blob["box"][1]):
                row[0], row[1] = min(row[0], blob["box"][1]), max(row[1], blob["box"][3])
                row[2] += 1
                break
        else:
            rows.append([blob["box"][1], blob["box"][3], 1])
    first = max(rows, key=lambda row: (row[1] - row[0]) * row[2])
    keep = [row for row in rows if row is first or row[2] >= 2]
    return [b for b in blobs if b["box"][3] - b["box"][1] >= 0.3 * tallest and any(
        row[0] <= (b["box"][1] + b["box"][3]) / 2 <= row[1] for row in keep)]


def label_for(blob, lines, tallest):
    """The view label written right above or below a pose, if any."""
    x0, y0, x1, y1 = blob["box"]
    width, height = x1 - x0, y1 - y0
    best = None
    for line in lines:
        lx0, ly0, lx1, ly1 = line["box"]
        centre = (lx0 + lx1) / 2
        if not x0 - 0.25 * width <= centre <= x1 + 0.25 * width:
            continue
        gap = ly0 - y1 if ly0 >= y1 else (y0 - ly1 if ly1 <= y0 else 0)
        if gap > 0.5 * tallest:  # labels sit in a row, so a short top view can be far from its own
            continue
        if best is None or gap < best[0]:
            best = (gap, line)
    return best[1] if best else None


NEXT = {"front": ["back", "front_left_34", "front_right_34", "back_left_34", "back_right_34"],
        "left": ["right", "front_left_34", "front_right_34", "back_left_34", "back_right_34"]}


def free(view, used):
    """The first name of a view's family that is not taken yet."""
    family = NEXT["left"] if view in ("left", "right") or view.endswith("_34") else NEXT["front"]
    for name in [view] + family + ["top", "bottom"]:
        if name not in used:
            return name
    return None


def analyze(path, read_text_labels=True, read_text=None):
    """Poses of the sheet, left to right and top to bottom, each with a view name and box (0..1)."""
    if read_text is not None:
        read_text_labels = read_text
    with Image.open(path) as picture:
        rgb = np.asarray(picture.convert("RGB"))
    height, width = rgb.shape[:2]
    scale = min(1.0, WORK_MAX_SIDE / max(height, width))
    work = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    blobs = find_blobs(work)
    if not blobs:
        return []
    for blob in blobs:
        blob["box"] = [v / scale for v in blob["box"]]
    tallest = max(b["box"][3] - b["box"][1] for b in blobs)
    lines = globals()["read_text"](path) if read_text_labels else []
    views = [line for line in lines if view_from_text(line["text"])]

    poses = []
    if views:  # labels decide which blobs are poses: the only ones near a view label
        claimed = {}
        for blob in blobs:
            line = label_for(blob, views, tallest)
            if not line:
                continue
            view = view_from_text(line["text"])
            size = blob["box"][3] - blob["box"][1]
            if view != "skip" and size < (0.25 if view == "top" else 0.4) * tallest:
                continue  # a close-up captioned "front view" in a detail panel
            key = id(line)
            if key not in claimed or size > claimed[key][0]["box"][3] - claimed[key][0]["box"][1]:
                claimed[key] = (blob, view, line["text"])
        poses = [(blob, view, text) for blob, view, text in claimed.values() if view != "skip"]
        named = {id(blob) for blob, _, _ in claimed.values()}
        for blob in main_row(blobs):  # a pose whose label OCR missed
            if id(blob) not in named and blob["box"][3] - blob["box"][1] >= 0.6 * tallest:
                poses.append((blob, None, None))
    else:
        poses = [(blob, None, None) for blob in main_row(blobs)]
    # Without a label, a thin, perfectly symmetric figure is the human-scale silhouette.
    poses = [(blob, view, text) for blob, view, text in poses if view or not (
        blob["symmetry"] >= 0.9 and blob["box"][2] - blob["box"][0] < 0.3 * (blob["box"][3] - blob["box"][1]))]

    poses.sort(key=lambda p: (round(p[0]["box"][1] / (0.5 * tallest)), p[0]["box"][0]))
    used, result = set(), []
    for blob, view, text in poses:
        how = "texto" if view else "forma"
        if not view:  # mirror-symmetric outlines are front or back views, the others look sideways
            view = "front" if blob["symmetry"] >= 0.75 else "left"
        view = free(view, used)
        if view is None:
            continue
        used.add(view)
        x0, y0, x1, y1 = blob["box"]
        margin = 0.04 * max(x1 - x0, y1 - y0)
        result.append({"view": view, "how": how, "label": text,
                       "bounds": [max(0.0, (x0 - margin) / width), max(0.0, (y0 - margin) / height),
                                  min(1.0, (x1 + margin) / width), min(1.0, (y1 + margin) / height)]})
    return result
