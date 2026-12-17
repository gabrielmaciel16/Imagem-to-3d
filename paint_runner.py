"""Experimental AI texturing with Hunyuan3D-Paint on an 8 GB card.

Usage: python paint_runner.py MESH.glb OUTPUT.glb front.png [back.png right.png ...]
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "paint_compat"))
sys.path.insert(0, str(ROOT / "multiview-engine"))


def finish_material(mesh, images):
    """Declare a non-metal material and match the texture's brightness to the input images."""
    import numpy as np
    from PIL import Image

    pixels = [np.asarray(images[0].convert("RGBA"))]
    target = np.median(np.concatenate([p[p[..., 3] > 128, :3] for p in pixels]))
    import trimesh

    material = mesh.visual.material
    if isinstance(material, trimesh.visual.material.SimpleMaterial):  # what the painter returns
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=material.image)
        mesh.visual.material = material
    texture = np.asarray(material.baseColorTexture.convert("RGB")).astype(np.float32)
    # Only what the faces show counts; the rest of the atlas is filler.
    centres = mesh.visual.uv[mesh.faces].mean(axis=1)
    height, width = texture.shape[:2]
    columns = (centres[:, 0] * (width - 1)).round().astype(int).clip(0, width - 1)
    rows = ((1 - centres[:, 1]) * (height - 1)).round().astype(int).clip(0, height - 1)
    # Compare like with like: the first image shows the side of the mesh that faces +Z.
    weights = mesh.area_faces * np.clip(mesh.face_normals[:, 2], 0, None)
    levels = texture[rows, columns].mean(axis=1)
    order = np.argsort(levels)
    total = weights[order].cumsum()
    visible = levels[order][np.searchsorted(total, total[-1] / 2)]
    gain = float(np.clip(target / max(visible, 1.0), 0.7, 2.5))
    material.baseColorTexture = Image.fromarray((texture * gain).clip(0, 255).astype(np.uint8))
    material.metallicFactor = 0.0
    material.roughnessFactor = 0.85


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", type=Path, nargs="+", help="front view first")
    parser.add_argument("--faces", type=int, default=60000)
    parser.add_argument("--texture-size", type=int, default=2048)
    args = parser.parse_args()

    import pymeshlab
    import torch
    import trimesh
    from PIL import Image
    from hy3dgen.rembg import BackgroundRemover
    from cutout import has_cutout
    from hy3dgen.texgen import pipelines

    started = time.time()

    def log(message):
        print(f"[{time.time() - started:6.1f}s] {message}", flush=True)

    model = ROOT / "models" / "tencent" / "Hunyuan3D-2"
    needed = ("hunyuan3d-paint-v2-0/unet/diffusion_pytorch_model.bin",
              "hunyuan3d-delight-v2-0/unet/diffusion_pytorch_model.safetensors")
    if not all((model / name).is_file() for name in needed):
        from huggingface_hub import snapshot_download
        log("Baixando pesos da textura por IA (~9,5 GB)...")
        snapshot_download("tencent/Hunyuan3D-2", local_dir=model,
                          allow_patterns=["hunyuan3d-delight-v2-0/*", "hunyuan3d-paint-v2-0/*"],
                          ignore_patterns=["hunyuan3d-paint-v2-0/unet/*.safetensors",
                                           "hunyuan3d-paint-v2-0/vae/*.bin"])

    mesh = trimesh.load(args.mesh, force="mesh")
    if len(mesh.faces) > args.faces:
        meshes = pymeshlab.MeshSet()
        meshes.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
        meshes.meshing_decimation_quadric_edge_collapse(targetfacenum=args.faces, preservenormal=True)
        reduced = meshes.current_mesh()
        mesh = trimesh.Trimesh(reduced.vertex_matrix(), reduced.face_matrix(), process=False)
    log(f"Malha com {len(mesh.faces)} faces")

    remover = None
    images = []
    for path in args.images:
        picture = Image.open(path).convert("RGBA")
        if not has_cutout(picture):
            remover = remover or BackgroundRemover()
            picture = remover(picture.convert("RGB"))
        images.append(picture)

    # Load on the CPU and let diffusers move one model at a time to the 8 GB card.
    class Config(pipelines.Hunyuan3DTexGenConfig):
        def __init__(self, *arguments):
            super().__init__(*arguments)
            self.device = "cpu"
            self.texture_size = args.texture_size

    pipelines.Hunyuan3DTexGenConfig = Config

    # The multiview pipeline is code shipped in multiview-engine; diffusers asks before running it.
    from diffusers import DiffusionPipeline
    original = DiffusionPipeline.from_pretrained.__func__
    local_code = (ROOT / "multiview-engine" / "hy3dgen" / "texgen" / "hunyuanpaint").resolve()

    def from_pretrained(cls, *arguments, **options):
        custom = options.get("custom_pipeline")
        if custom and Path(custom).resolve() == local_code:
            options["trust_remote_code"] = True
        return original(cls, *arguments, **options)

    DiffusionPipeline.from_pretrained = classmethod(from_pretrained)
    log("Carregando modelos")
    painter = pipelines.Hunyuan3DPaintPipeline.from_pretrained(str(model), subfolder="hunyuan3d-paint-v2-0")
    painter.enable_model_cpu_offload()
    # With offload the learned prompt is still on the CPU when the pipeline reads it.
    paint = painter.models["multiview_model"].pipeline
    encode = paint.encode_prompt

    def encode_on_gpu(*arguments, **options):
        return tuple(None if value is None else value.to(paint._execution_device)
                     for value in encode(*arguments, **options))

    paint.encode_prompt = encode_on_gpu
    torch.cuda.reset_peak_memory_stats()
    log("Gerando textura")
    textured = painter(mesh, image=images)
    finish_material(textured, images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    textured.export(args.output)
    log(f"Pronto: {args.output} (pico de VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)")


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
