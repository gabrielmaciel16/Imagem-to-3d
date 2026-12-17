"""Run the official Hunyuan3D-2mv shape model on separate turnaround views."""

from pathlib import Path
from PIL import Image
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "multiview-engine"))


def clean_mesh(mesh):
    """Drop tiny disconnected extraction artifacts while keeping substantial parts."""
    import trimesh

    components = sorted(mesh.split(only_watertight=False), key=lambda part: len(part.faces), reverse=True)
    if not components:
        return mesh
    threshold = max(100, int(len(components[0].faces) * 0.001))
    kept = [part for part in components if len(part.faces) >= threshold]
    if len(kept) == len(components):
        return mesh
    print(f"Removidos {len(components) - len(kept)} fragmentos isolados minúsculos", flush=True)
    return kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)


def multiview_shape(args, images):
    from huggingface_hub import snapshot_download
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    model_root = ROOT / "models"
    model_folder = model_root / "tencent" / "Hunyuan3D-2mv"
    subfolder = "hunyuan3d-dit-v2-mv"
    if not (model_folder / subfolder / "model.fp16.safetensors").is_file():
        print("Baixando pesos multivista (~5 GB)...", flush=True)
        snapshot_download(
            repo_id="tencent/Hunyuan3D-2mv",
            allow_patterns=[f"{subfolder}/config.yaml", f"{subfolder}/model.fp16.safetensors"],
            local_dir=model_folder,
        )
    os.environ["HY3DGEN_MODELS"] = str(model_root)

    print("Carregando Hunyuan3D-2mv...", flush=True)
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv", subfolder=subfolder, variant="fp16"
    )
    print("Gerando forma 3D...", flush=True)

    def generate(resolution):
        return pipeline(
            image=images,
            num_inference_steps=args.steps,
            octree_resolution=resolution,
            num_chunks=5000,
            generator=torch.manual_seed(12345),
            output_type="trimesh",
        )[0]

    try:
        return generate(args.resolution)
    except torch.cuda.OutOfMemoryError:
        if args.resolution <= 256:
            raise
        print("Sem memória de vídeo para o detalhe alto; repetindo em 256", flush=True)
        torch.cuda.empty_cache()
        return generate(256)


def main():
    parser = argparse.ArgumentParser()
    for view in ("front", "back", "left", "right"):
        parser.add_argument(f"--{view}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shape", choices=("mv", "21"), default="mv")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--resolution", type=int, default=256)
    args = parser.parse_args()
    if args.front is None:
        parser.error("A vista frontal é obrigatória")

    from hy3dgen.rembg import BackgroundRemover
    from cutout import has_cutout

    background_remover = None
    images = {}
    for view in ("front",) if args.shape == "21" else ("front", "back", "left", "right"):
        path = getattr(args, view)
        if path is None:
            continue
        with Image.open(path) as source:
            picture = source.convert("RGBA")
        if not has_cutout(picture):
            if background_remover is None:
                background_remover = BackgroundRemover()
            picture = background_remover(picture.convert("RGB"))
        images[view] = picture

    if args.shape == "21":
        import shape21

        print("Gerando forma com Hunyuan 2.1 (usa a vista frontal)...", flush=True)
        mesh = shape21.generate(images["front"])
    else:
        mesh = multiview_shape(args, images)
    from mesh_tools import repair

    mesh = repair(clean_mesh(mesh))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output)
    print(f"Salvo: {args.output}", flush=True)


if __name__ == "__main__":
    main()
