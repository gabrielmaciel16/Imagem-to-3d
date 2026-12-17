"""Bake colors from labeled turnaround views into a UV-textured GLB.

This is image projection, not a generative texture model. Surfaces that no
view can see borrow the color of the nearest seen surface.
"""

from pathlib import Path
import argparse
import json
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
import trimesh
import xatlas

import mesh_lod
from cutout import has_cutout, remove_background

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "multiview-engine"))

# Same convention as the Hunyuan3D-2mv shape model: +Z is the front and the
# "left" camera sits at +X (its picture faces the left edge of the image).
VIEW_DIRECTIONS = {
    "front": (0, 0, 1),
    "back": (0, 0, -1),
    "left": (1, 0, 0),
    "right": (-1, 0, 0),
    "top": (0, 1, 0),
    "bottom": (0, -1, 0),
    "front_left_34": (1, 0, 1),
    "front_right_34": (-1, 0, 1),
    "back_left_34": (1, 0, -1),
    "back_right_34": (-1, 0, -1),
}

# metallic, roughness
MATERIALS = {
    "metal": (1.0, 0.35),
    "painted": (0.35, 0.45),
    "plastic": (0.0, 0.4),
    "fabric": (0.0, 0.95),
    "hair": (0.0, 0.6),
    "skin": (0.0, 0.7),
    "matte": (0.0, 1.0),
}


def reduce_baked_lighting(rgba, strength):
    """Approximate large-scale shading removal while retaining small color details."""
    if strength <= 0:
        return rgba
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[:, :, 0]
    mask = rgba[:, :, 3].astype(np.float32) / 255.0
    scale = min(1.0, 256.0 / max(rgba.shape[:2]))
    small_size = (max(1, round(rgba.shape[1] * scale)), max(1, round(rgba.shape[0] * scale)))
    small_mask = cv2.resize(mask, small_size, interpolation=cv2.INTER_AREA)
    small_lightness = cv2.resize(lightness * mask, small_size, interpolation=cv2.INTER_AREA)
    sigma = max(small_size) / 12.0
    blurred_mask = cv2.GaussianBlur(small_mask, (0, 0), sigma)
    blurred_lightness = cv2.GaussianBlur(small_lightness, (0, 0), sigma)
    illumination = cv2.resize(blurred_lightness / np.maximum(blurred_mask, 1e-4),
                              (rgba.shape[1], rgba.shape[0]), interpolation=cv2.INTER_LINEAR)
    visible = mask > 0.125
    if not np.any(visible):
        return rgba
    target = float(np.median(illumination[visible]))
    lab[:, :, 0] = np.clip(lightness - strength * (illumination - target), 0, 100)
    corrected = rgba.copy()
    corrected[:, :, :3] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)
    return corrected


def load_view(path, background_remover=(None,), delight_strength=0.0):
    """Cut-out view, at most 1024 pixels; `background_remover[0]` replaces the default remover."""
    with Image.open(path) as source:
        picture = source.convert("RGBA")
    if not has_cutout(picture):
        picture = (background_remover[0] or remove_background)(picture.convert("RGB")).convert("RGBA")
    picture.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    rgba = np.asarray(picture.convert("RGBA"), dtype=np.uint8)
    rgba = reduce_baked_lighting(rgba, delight_strength)
    visible = rgba[:, :, 3] > 32
    if not np.any(visible):
        raise ValueError(f"Sem objeto visível em {path.name}")
    ys, xs = np.nonzero(visible)
    bbox = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
    return rgba, bbox


def view_axes(name, yaw=0.0, mirrored=False, pitch=0.0):
    """Orthographic camera: unit vectors toward the camera, image right and image up."""
    direction = np.asarray(VIEW_DIRECTIONS[name], dtype=np.float32)
    if mirrored:
        direction = direction * np.array([-1, 1, 1], dtype=np.float32)
    direction /= np.linalg.norm(direction)
    if name in ("top", "bottom"):
        horizontal = np.array([1, 0, 0], dtype=np.float32)
        vertical = np.array([0, 0, -1 if name == "top" else 1], dtype=np.float32)
    else:
        if yaw:
            c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            x, _, z = direction
            direction = np.array([c * x + s * z, 0, -s * x + c * z], dtype=np.float32)
        horizontal = np.array([direction[2], 0, -direction[0]], dtype=np.float32)
        vertical = np.array([0, 1, 0], dtype=np.float32)
    if pitch:  # tilt around the image's horizontal axis
        c, s = np.float32(np.cos(np.radians(pitch))), np.float32(np.sin(np.radians(pitch)))
        direction, vertical = c * direction + s * vertical, c * vertical - s * direction
    return direction, horizontal, vertical


def silhouette(points, faces, size=384):
    """Orthographic mask of the mesh; points are (h, v) pairs."""
    low, high = points.min(axis=0), points.max(axis=0)
    span = np.maximum(high - low, 1e-6)
    scale = (size - 1) / span.max()
    width, height = (np.ceil(span * scale).astype(int) + 1)
    pixels = np.rint(np.column_stack(((points[:, 0] - low[0]) * scale,
                                      (high[1] - points[:, 1]) * scale))).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    for triangle in pixels[faces]:
        cv2.fillConvexPoly(mask, triangle, 1)
    return mask, low, high, scale


# A camera has a single scale; this much difference absorbs shape errors only.
MAX_STRETCH = 0.12


def align_silhouette(mask, alpha):
    """Fit (sx, sy, tx, ty) mapping the mesh mask onto the picture mask.

    Returns the transform and the intersection over union it reaches.
    """
    height, width = alpha.shape
    target = alpha > 0

    def score(params):
        sx, sy, tx, ty = params
        matrix = np.array([[sx, 0, tx], [0, sy, ty]], dtype=np.float32)
        warped = cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST) > 0
        union = np.count_nonzero(warped | target)
        return np.count_nonzero(warped & target) / union if union else 0.0

    def from_box(x0, y0, x1, y1):
        sx, sy = (x1 - x0) / max(mask.shape[1] - 1, 1), (y1 - y0) / max(mask.shape[0] - 1, 1)
        if abs(sx / sy - 1) > MAX_STRETCH:  # same scale both ways, around the box center
            sx = sy = float(np.sqrt(sx * sy))
        return [sx, sy, (x0 + x1 - sx * (mask.shape[1] - 1)) / 2, (y0 + y1 - sy * (mask.shape[0] - 1)) / 2]

    # Start from the whole bounding box and from the largest blob alone, so a
    # leftover speck of background cannot fix the scale.
    ys, xs = np.nonzero(target)
    starts = [from_box(xs.min(), ys.min(), xs.max(), ys.max())]
    count, _, stats, _ = cv2.connectedComponentsWithStats(target.astype(np.uint8))
    if count > 1:
        x, y, w, h = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), :4]
        starts.append(from_box(x, y, x + w - 1, y + h - 1))
    best = max(starts, key=score)
    best_score = score(best)
    for step in (0.06, 0.03, 0.015, 0.007, 0.003):
        improved = True
        rounds = 0
        while improved and rounds < 8:
            improved, rounds = False, rounds + 1
            for sign in (1, -1):
                candidate = list(best)
                for axis in (0, 1):
                    candidate[axis] *= 1 + sign * step
                    candidate[axis + 2] -= sign * step * best[axis] * (mask.shape[1 - axis] - 1) / 2
                value = score(candidate)
                if value > best_score + 1e-4:
                    best, best_score, improved = candidate, value, True
                    break
            for index in range(4):
                delta = step * (best[index] if index < 2 else max(width, height))
                for sign in (1, -1):
                    candidate = list(best)
                    candidate[index] += sign * delta
                    if index < 2:  # keep the mesh centred while scaling
                        candidate[index + 2] -= sign * delta * (mask.shape[1 - index] - 1) / 2
                        if abs(candidate[0] / candidate[1] - 1) > MAX_STRETCH:
                            continue
                    value = score(candidate)
                    if value > best_score + 1e-4:
                        best, best_score, improved = candidate, value, True
                        break
    return best, best_score


def project(view, positions):
    """World positions to pixel coordinates of a prepared view."""
    low, high, scale = view["low"], view["high"], view["scale"]
    sx, sy, tx, ty = view["transform"]
    h = positions @ view["horizontal"]
    v = positions @ view["vertical"]
    return ((h - low[0]) * scale * sx + tx).astype(np.float32), ((high[1] - v) * scale * sy + ty).astype(np.float32)


def depth_buffer(view, vertices, faces):
    """Nearest-surface depth per pixel (larger means closer to the camera)."""
    x, y = project(view, vertices)
    pixels = np.rint(np.column_stack((x, y))).astype(np.int32)
    depth = vertices @ view["direction"]
    face_depth = depth[faces].mean(axis=1)
    buffer = np.full(view["image"].shape[:2], -1e9, dtype=np.float32)
    for face in np.argsort(face_depth):
        cv2.fillConvexPoly(buffer, pixels[faces[face]], float(face_depth[face]))
    return buffer


def fit_view(name, yaw, mirrored, pitch, vertices, faces, alpha):
    """Camera at the given angles, scaled and placed to cover the picture's outline."""
    direction, horizontal, vertical = view_axes(name, yaw, mirrored, pitch)
    points = np.column_stack((vertices @ horizontal, vertices @ vertical))
    mask, low, high, scale = silhouette(points, faces)
    transform, iou = align_silhouette(mask, alpha)
    return {"name": name, "direction": direction, "horizontal": horizontal, "vertical": vertical,
            "low": low, "high": high, "scale": scale, "transform": transform, "iou": iou,
            "yaw": yaw, "pitch": pitch, "mirrored": mirrored}


def find_camera(name, vertices, faces, alpha):
    # Turnaround cameras are rarely at exact angles, and side pictures are
    # easy to label the wrong way round. The silhouette tells both.
    if name in ("front", "back", "top", "bottom"):
        candidates = [(0, False)]
    else:
        candidates = [(yaw, mirrored) for mirrored in (False, True)
                      for yaw in (0, -15, -10, -5, 5, 10, 15)]
    best = None
    for yaw, mirrored in candidates:
        found = fit_view(name, yaw, mirrored, 0, vertices, faces, alpha)
        # Swapping the side needs much stronger evidence than a small turn.
        margin = 0.01 if best is None or mirrored == best["mirrored"] else 0.03
        if best is None or found["iou"] > best["iou"] + margin:
            best = found
    # The camera may also look down or up, above all in "top view" drawings.
    tilts = (-45, -30, -15, 15, 30, 45) if name in ("top", "bottom") else (-14, -7, 7, 14)
    level = best
    for tilt in tilts:
        found = fit_view(name, level["yaw"], level["mirrored"], tilt, vertices, faces, alpha)
        if found["iou"] > level["iou"] + 0.01 and found["iou"] > best["iou"]:
            best = found
    for step in (4, 2):
        if best["pitch"]:
            for tilt in (best["pitch"] - step, best["pitch"] + step):
                found = fit_view(name, best["yaw"], best["mirrored"], tilt, vertices, faces, alpha)
                if found["iou"] > best["iou"] + 0.001:
                    best = found
    return best


def prepare_views(folder, mesh, delight_strength=0.0):
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    # Searching for the camera only needs the outline, so a light copy is enough.
    light = mesh_lod.decimate(mesh, 20_000) if len(faces) > 20_000 else mesh
    light_vertices = np.asarray(light.vertices, dtype=np.float32)
    light_faces = np.asarray(light.faces, dtype=np.int64)
    tolerance = float(np.ptp(vertices, axis=0).max()) * 0.015
    remover = [None]
    prepared = []
    for name in VIEW_DIRECTIONS:
        path = folder / f"{name}.png"
        if name == "front" and not path.is_file():
            path = folder / "input.png"
        if not path.is_file():
            continue
        image, _ = load_view(path, remover, delight_strength)
        alpha = (image[:, :, 3] > 32).astype(np.uint8)
        found = find_camera(name, light_vertices, light_faces, alpha)
        best = fit_view(name, found["yaw"], found["mirrored"], found["pitch"], vertices, faces, alpha)
        best["image"] = image
        best["depth"] = depth_buffer(best, vertices, faces)
        best["tolerance"] = tolerance
        # Pixels on the outline mix object and background, so trust them less.
        inside = cv2.distanceTransform(np.pad(alpha, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        best["interior"] = np.clip((inside - 1.0) / 4.0, 0.0, 1.0).astype(np.float32) * alpha
        prepared.append(best)
        swapped = ", lado trocado corrigido" if best["mirrored"] else ""
        print(f"Vista {name}: encaixe {best['iou']:.0%}, giro {best['yaw']}°, "
              f"inclinação {best['pitch']}°{swapped}", flush=True)
    if not prepared:
        raise ValueError("Nenhuma vista de cor disponível")
    return prepared


def to_linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(linear):
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def remap_points(image, x, y):
    """Bilinear samples at arbitrary points (cv2.remap limits one side to 32767)."""
    channels = image.shape[2] if image.ndim == 3 else 1
    parts = [cv2.remap(image, x[i:i + 30_000].reshape(1, -1), y[i:i + 30_000].reshape(1, -1),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1, channels)
             for i in range(0, len(x), 30_000)]
    return np.concatenate(parts)


def sample_view(view, positions, normals):
    """Linear RGB and blend weight of one view at surface points."""
    x, y = project(view, positions)
    color = remap_points(view["image"][:, :, :3], x, y)
    interior = remap_points(view["interior"], x, y)[:, 0]
    height, width = view["depth"].shape
    column = np.clip(np.rint(x).astype(np.int64), 0, width - 1)
    row = np.clip(np.rint(y).astype(np.int64), 0, height - 1)
    visible = positions @ view["direction"] >= view["depth"][row, column] - view["tolerance"]
    facing = np.maximum(normals @ view["direction"], 0.0)
    # Sharp falloff avoids ghosting; a view that fits the mesh badly counts less.
    trust = view["iou"] ** 4 * (2.0 if view["name"] == "front" else 1.0)
    weight = np.where((facing > 0.2) & visible, facing ** 6 * interior * trust, 0.0).astype(np.float32)
    return to_linear(color.astype(np.float32) / 255.0), weight


def blend_views(views, positions, normals):
    """Blend all views, matching each one's exposure to what is already blended."""
    total = np.zeros((len(positions), 3), dtype=np.float32)
    weights = np.zeros(len(positions), dtype=np.float32)
    report = []
    pending = list(views)
    while pending:
        samples = [(view, *sample_view(view, positions, normals)) for view in pending[:1]]
        # Front first, then whichever view overlaps the blended surface most.
        if report:
            overlaps = [np.count_nonzero((sample_view(v, positions[::97], normals[::97])[1] > 0.05)
                                         & (weights[::97] > 0.05)) for v in pending]
            chosen = pending[int(np.argmax(overlaps))]
            samples = [(chosen, *sample_view(chosen, positions, normals))]
        view, color, weight = samples[0]
        pending.remove(view)
        gain = np.ones(3, dtype=np.float32)
        shared = np.flatnonzero((weight > 0.1) & (weights > 0.1))
        if len(shared) > 200:
            shared = shared[:: max(1, len(shared) // 50_000)]
            reference = total[shared] / weights[shared, None]
            ratio = (reference + 0.01) / (color[shared] + 0.01)
            gain = np.clip(np.median(ratio, axis=0), 0.8, 1.25).astype(np.float32)
        total += color * gain * weight[:, None]
        weights += weight
        report.append({"name": view["name"], "iou": round(float(view["iou"]), 3), "yaw": view["yaw"], "pitch": view["pitch"],
                       "mirrored": view["mirrored"],
                       "gain": [round(float(g), 3) for g in gain]})
    seen = weights > 1e-4
    total[seen] /= weights[seen, None]
    return total, seen, report


def fill_unseen(positions, colors, seen):
    """Give hidden points the colors of the closest seen points in 3D."""
    if seen.all():
        return colors
    if not seen.any():
        raise ValueError("Nenhuma vista alcança a superfície")
    known = np.flatnonzero(seen)
    known = known[:: max(1, len(known) // 300_000)]
    tree = cKDTree(positions[known])
    hidden = np.flatnonzero(~seen)
    neighbours = min(12, len(known))
    distance, index = tree.query(positions[hidden], k=neighbours, workers=-1)
    distance = distance.reshape(len(hidden), neighbours)
    index = index.reshape(len(hidden), neighbours)
    weight = 1.0 / np.maximum(distance, 1e-4) ** 2
    out = colors.copy()
    out[hidden] = np.einsum("ij,ijk->ik", weight, colors[known][index]) / weight.sum(axis=1)[:, None]
    return out


def fill_gutter(image, covered):
    """Fill empty texels with the nearest island texel, so mipmaps stay clean."""
    rows, columns = distance_transform_edt(~covered, return_distances=False, return_indices=True)
    return image[rows, columns]


def to_lab(rgb):
    return cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def palette(colors, count=6):
    """Dominant colors of the surface, offered as editable material regions."""
    lab = to_lab(colors[:: max(1, len(colors) // 40_000)])
    count = min(count, len(np.unique(lab.round(1), axis=0)))
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    _, labels, centers = cv2.kmeans(lab, count, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(labels.ravel(), minlength=count) / len(lab)
    result = []
    for i in np.argsort(-shares):
        rgb = cv2.cvtColor(centers[i].reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3)
        rgb = np.clip(np.rint(rgb * 255), 0, 255).astype(int)
        result.append({"color": "#%02x%02x%02x" % tuple(rgb), "share": round(float(shares[i]), 4)})
    return result


def material_map(base, materials):
    """glTF occlusion-roughness-metallic image from color -> material choices."""
    chosen = np.array([[int(m["color"][i:i + 2], 16) for i in (1, 3, 5)] for m in materials], dtype=np.uint8)
    centers = to_lab(chosen)
    lab = to_lab(base.reshape(-1, 3))
    labels = np.zeros(len(lab), dtype=np.uint8)
    best = np.full(len(lab), np.inf, dtype=np.float32)
    for i, center in enumerate(centers):
        difference = (lab - center) * np.array([0.6, 1.0, 1.0], dtype=np.float32)  # shading moves L most
        distance = np.einsum("ij,ij->i", difference, difference)
        closer = distance < best
        labels[closer], best[closer] = i, distance[closer]
    labels = cv2.medianBlur(labels.reshape(base.shape[:2]), 5)
    values = np.array([[1.0, MATERIALS[m["material"]][1], MATERIALS[m["material"]][0]] for m in materials])
    return np.rint(values * 255).astype(np.uint8)[labels]


def normal_map(color, covered, strength):
    """Subtle relief guessed from color detail. It is shading only, not geometry."""
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    detail = cv2.GaussianBlur(gray, (0, 0), 1.0) - cv2.GaussianBlur(gray, (0, 0), 6.0)
    detail = np.where(np.abs(detail) < 0.01, 0.0, detail).astype(np.float32)  # ignore noise
    gx = cv2.Sobel(detail, cv2.CV_32F, 1, 0, ksize=3) * strength
    gy = cv2.Sobel(detail, cv2.CV_32F, 0, 1, ksize=3) * strength
    normal = np.dstack((-gx, gy, np.ones_like(gray)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    result = np.clip(np.rint((normal * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
    inner = cv2.erode(covered.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    result[~inner] = (128, 128, 255)  # island borders would read as cliffs
    return result


def unwrap(vertices, faces, size):
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices, faces)
    options = xatlas.PackOptions()
    options.resolution = size
    options.padding = max(2, size // 256)
    atlas.generate(pack_options=options)
    return atlas[0]


def bake(mesh, views, size, metallic=0.0, roughness=1.0, normal_strength=0.0, materials=None,
         source=None):
    """Texture `mesh`. With `source`, it is a light copy: color and relief come from `source`."""
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    print(f"Abrindo UV para {len(faces)} faces...", flush=True)
    mapping, atlas_faces, uv = unwrap(vertices, faces, size)
    atlas_faces = np.asarray(atlas_faces, dtype=np.int32)
    uv = np.asarray(uv, dtype=np.float32)
    uv_pixels = np.column_stack((uv[:, 0] * (size - 1), (1 - uv[:, 1]) * (size - 1)))
    face_map = np.zeros((size, size), dtype=np.int32)
    for face_id, corners in enumerate(atlas_faces):
        cv2.fillConvexPoly(face_map, np.rint(uv_pixels[corners]).astype(np.int32), face_id + 1)
    ys, xs = np.nonzero(face_map)
    if len(xs) == 0:
        raise RuntimeError("UV vazia")
    print(f"Projetando cor em {len(xs)} texels com {len(views)} vistas...", flush=True)
    atlas_vertices = vertices[mapping]
    atlas_normals = vertex_normals[mapping]

    tri = atlas_faces[face_map[ys, xs] - 1]
    corners = uv_pixels[tri]
    x0, y0 = corners[:, 0, 0], corners[:, 0, 1]
    x1, y1 = corners[:, 1, 0], corners[:, 1, 1]
    x2, y2 = corners[:, 2, 0], corners[:, 2, 1]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
    w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
    w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
    weights = np.clip(np.stack((w0, w1, 1 - w0 - w1), axis=1), 0, 1).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    positions = np.einsum("ij,ijk->ik", weights, atlas_vertices[tri])
    normals = np.einsum("ij,ijk->ik", weights, atlas_normals[tri])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)

    if source is not None:
        print(f"Lendo o detalhe da malha original ({len(source.faces)} faces)...", flush=True)
        low_normals = normals
        positions, normals = mesh_lod.closest_surface(source, positions, low_normals)

    colors, seen, report = blend_views(views, positions, normals)
    colors = fill_unseen(positions, colors, seen)
    texels = np.rint(to_srgb(colors) * 255).astype(np.uint8)
    covered = face_map > 0
    output = np.zeros((size, size, 3), dtype=np.uint8)
    output[ys, xs] = texels
    output = fill_gutter(output, covered)

    options = {"baseColorTexture": Image.fromarray(output, mode="RGB"),
               "metallicFactor": metallic, "roughnessFactor": roughness, "doubleSided": True}
    relief = normal_map(output, covered, normal_strength * 4) if normal_strength > 0 else None
    if source is not None:
        tangents, bitangents = mesh_lod.tangent_frame(atlas_vertices, atlas_faces, uv, atlas_normals)
        basis = [np.einsum("ij,ijk->ik", weights, values[tri])
                 for values in (tangents, bitangents, atlas_normals)]
        local = np.stack([np.einsum("ij,ij->i", normals, axis / np.maximum(
            np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)) for axis in basis], axis=1)
        if relief is not None:  # add the guessed color relief on top of the real one
            detail = relief[ys, xs].astype(np.float32) / 127.5 - 1
            local[:, :2] += detail[:, :2]
            local[:, 2] *= detail[:, 2]
        local /= np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-8)
        relief = np.full((size, size, 3), (128, 128, 255), dtype=np.uint8)
        relief[ys, xs] = np.clip(np.rint((local * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
        relief = fill_gutter(relief, covered)
    if relief is not None:
        options["normalTexture"] = Image.fromarray(relief, mode="RGB")
    if materials:
        options["metallicRoughnessTexture"] = Image.fromarray(material_map(output, materials), mode="RGB")
        options["metallicFactor"] = options["roughnessFactor"] = 1.0
    visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(**options))
    textured = trimesh.Trimesh(vertices=atlas_vertices, faces=atlas_faces, visual=visual, process=False)
    textured.vertex_normals = atlas_normals
    info = {"views": report, "coverage": round(float(seen.mean()), 3), "palette": palette(texels),
            "faces": len(atlas_faces)}
    return textured, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--views-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--metallic", type=float, default=0.0)
    parser.add_argument("--roughness", type=float, default=1.0)
    parser.add_argument("--reduce-lighting", type=float, default=0.0)
    parser.add_argument("--normal-strength", type=float, default=0.0)
    parser.add_argument("--faces", type=int, default=0, help="triângulos da versão leve (0 = original)")
    parser.add_argument("--quads", type=int, default=0, help="quadriláteros do Instant Meshes (0 = não usar)")
    parser.add_argument("--materials", type=Path, help="JSON: [{color, material}]")
    parser.add_argument("--info", type=Path, help="Onde salvar encaixe das vistas e paleta")
    args = parser.parse_args()
    if not all(0 <= value <= 1 for value in (args.metallic, args.roughness, args.reduce_lighting,
                                             args.normal_strength)):
        parser.error("metallic, roughness, reduce-lighting e normal-strength devem estar entre 0 e 1")
    materials = json.loads(args.materials.read_text(encoding="utf-8")) if args.materials else None
    scene = trimesh.load(args.mesh, force="scene")
    mesh = scene.to_geometry()
    views = prepare_views(args.views_dir, mesh, args.reduce_lighting)
    light, source = mesh, None
    if args.quads > 0:
        print(f"Refazendo a malha em cerca de {args.quads} quadriláteros...", flush=True)
        light, source = mesh_lod.quad_remesh(mesh, args.quads), mesh
    elif 0 < args.faces < len(mesh.faces):
        print(f"Reduzindo de {len(mesh.faces)} para {args.faces} faces...", flush=True)
        light, source = mesh_lod.decimate(mesh, args.faces), mesh
    textured, info = bake(light, views, args.size, args.metallic, args.roughness,
                          args.normal_strength, materials, source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    textured.export(args.output)
    if args.info:
        args.info.write_text(json.dumps(info), encoding="utf-8")
    print(f"GLB com textura: {args.output}", flush=True)


if __name__ == "__main__":
    main()
