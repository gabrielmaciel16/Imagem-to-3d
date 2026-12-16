"""Bake colors from labeled turnaround views into a UV-textured GLB.

This is image projection, not a generative texture model. Unseen surfaces
receive an approximate color from the available views.
"""

from pathlib import Path
import argparse
import sys

import cv2
import numpy as np
from PIL import Image
import trimesh
import xatlas

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "multiview-engine"))

VIEW_DIRECTIONS = {
    "front": (0, 0, 1),
    "back": (0, 0, -1),
    "left": (-1, 0, 0),
    "right": (1, 0, 0),
    "top": (0, 1, 0),
    "bottom": (0, -1, 0),
    "front_left_34": (-1, 0, 1),
    "front_right_34": (1, 0, 1),
    "back_left_34": (-1, 0, -1),
    "back_right_34": (1, 0, -1),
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


def load_view(path, background_remover, delight_strength=0.0):
    with Image.open(path) as source:
        picture = source.convert("RGBA")
    if picture.getchannel("A").getextrema() == (255, 255):
        if background_remover[0] is None:
            from hy3dgen.rembg import BackgroundRemover
            background_remover[0] = BackgroundRemover()
        picture = background_remover[0](picture.convert("RGB"))
    picture.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    rgba = np.asarray(picture.convert("RGBA"), dtype=np.uint8)
    rgba = reduce_baked_lighting(rgba, delight_strength)
    visible = rgba[:, :, 3] > 32
    if not np.any(visible):
        raise ValueError(f"Sem objeto visível em {path.name}")
    ys, xs = np.nonzero(visible)
    bbox = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
    return rgba, bbox


def view_axes(name):
    direction = np.asarray(VIEW_DIRECTIONS[name], dtype=np.float32)
    direction /= np.linalg.norm(direction)
    if name == "top":
        horizontal = np.array([1, 0, 0], dtype=np.float32)
        vertical = np.array([0, 0, -1], dtype=np.float32)
    elif name == "bottom":
        horizontal = np.array([1, 0, 0], dtype=np.float32)
        vertical = np.array([0, 0, 1], dtype=np.float32)
    else:
        horizontal = np.array([direction[2], 0, -direction[0]], dtype=np.float32)
        vertical = np.array([0, 1, 0], dtype=np.float32)
    return direction, horizontal, vertical


def prepare_views(folder, vertices, delight_strength=0.0):
    remover = [None]
    prepared = []
    for name in VIEW_DIRECTIONS:
        path = folder / f"{name}.png"
        if name == "front" and not path.is_file():
            path = folder / "input.png"
        if not path.is_file():
            continue
        image, bbox = load_view(path, remover, delight_strength)
        direction, horizontal, vertical = view_axes(name)
        h_values = vertices @ horizontal
        v_values = vertices @ vertical
        prepared.append((name, image, bbox, direction, horizontal, vertical,
                         float(h_values.min()), float(h_values.max()),
                         float(v_values.min()), float(v_values.max())))
    if not prepared:
        raise ValueError("Nenhuma vista de cor disponível")
    return prepared


def bake(mesh, views, size, metallic=0.0, roughness=1.0):
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    vertex_normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    print(f"Abrindo UV para {len(faces)} faces...", flush=True)
    mapping, atlas_faces, uv = xatlas.parametrize(vertices, faces)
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
    output = np.zeros((size, size, 3), dtype=np.uint8)
    atlas_vertices = vertices[mapping]
    atlas_normals = vertex_normals[mapping]
    fallback = np.mean(np.concatenate([view[1][:, :, :3][view[1][:, :, 3] > 32]
                                       for view in views], axis=0), axis=0)
    for start in range(0, len(xs), 20_000):
        end = min(start + 20_000, len(xs))
        px, py = xs[start:end].astype(np.float32), ys[start:end].astype(np.float32)
        tri = atlas_faces[face_map[ys[start:end], xs[start:end]] - 1]
        coords = uv_pixels[tri]
        x0, y0 = coords[:, 0, 0], coords[:, 0, 1]
        x1, y1 = coords[:, 1, 0], coords[:, 1, 1]
        x2, y2 = coords[:, 2, 0], coords[:, 2, 1]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
        w2 = 1 - w0 - w1
        weights = np.stack((w0, w1, w2), axis=1)
        position = np.einsum("ij,ijk->ik", weights, atlas_vertices[tri])
        normal = np.einsum("ij,ijk->ik", weights, atlas_normals[tri])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        color_sum = np.zeros((len(px), 3), dtype=np.float32)
        weight_sum = np.zeros(len(px), dtype=np.float32)
        for _, image, bbox, direction, horizontal, vertical, hmin, hmax, vmin, vmax in views:
            h = position @ horizontal
            v = position @ vertical
            source_x = bbox[0] + (h - hmin) / max(hmax - hmin, 1e-6) * (bbox[2] - bbox[0])
            source_y = bbox[3] - (v - vmin) / max(vmax - vmin, 1e-6) * (bbox[3] - bbox[1])
            sampled = cv2.remap(image, source_x.reshape(1, -1), source_y.reshape(1, -1),
                                interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 4)
            facing = np.maximum(normal @ direction, 0.0) ** 3
            confidence = facing * (sampled[:, 3].astype(np.float32) / 255.0)
            color_sum += sampled[:, :3].astype(np.float32) * confidence[:, None]
            weight_sum += confidence
        colors = np.where(weight_sum[:, None] > 1e-5,
                          color_sum / np.maximum(weight_sum[:, None], 1e-5), fallback)
        output[ys[start:end], xs[start:end]] = np.clip(colors, 0, 255).astype(np.uint8)
    covered = face_map > 0
    for _ in range(3):
        dilated = cv2.dilate(output, np.ones((3, 3), dtype=np.uint8))
        output[~covered] = dilated[~covered]
        covered = cv2.dilate(covered.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(output, mode="RGB"),
        metallicFactor=metallic, roughnessFactor=roughness, doubleSided=True)
    visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    textured = trimesh.Trimesh(vertices=atlas_vertices, faces=atlas_faces,
                               visual=visual, process=False)
    textured.vertex_normals = atlas_normals
    return textured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--views-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(1024, 2048), default=2048)
    parser.add_argument("--metallic", type=float, default=0.0)
    parser.add_argument("--roughness", type=float, default=1.0)
    parser.add_argument("--reduce-lighting", type=float, default=0.0)
    args = parser.parse_args()
    if not all(0 <= value <= 1 for value in (args.metallic, args.roughness, args.reduce_lighting)):
        parser.error("metallic, roughness e reduce-lighting devem estar entre 0 e 1")
    scene = trimesh.load(args.mesh, force="scene")
    mesh = scene.to_geometry()
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    views = prepare_views(args.views_dir, vertices, args.reduce_lighting)
    textured = bake(mesh, views, args.size, args.metallic, args.roughness)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    textured.export(args.output)
    print(f"GLB com textura: {args.output}", flush=True)


if __name__ == "__main__":
    main()
