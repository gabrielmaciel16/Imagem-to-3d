"""Stable Fast 3D inference adapter for the local image-to-3D app."""

from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parent
SF3D_ROOT = ROOT / "stable-fast-3d"
sys.path.insert(0, str(SF3D_ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--texture-resolution", type=int, choices=(512, 1024, 2048), default=1024)
    parser.add_argument("--remesh", choices=("none", "triangle", "quad"), default="none")
    parser.add_argument("--vertex-count", type=int, default=-1)
    parser.add_argument("--remove-background", action="store_true")
    args = parser.parse_args()

    import rembg
    import torch
    from PIL import Image
    from sf3d.system import SF3D
    from sf3d.utils import remove_background, resize_foreground, get_device

    device = get_device()
    if device == "cpu":
        print("Stable Fast 3D requer CUDA ou MPS para o baker de textura.", file=sys.stderr)
        raise RuntimeError("GPU compatível não encontrada")

    with Image.open(args.input) as source:
        image = source.convert("RGBA")
    if args.remove_background:
        image = remove_background(image, rembg.new_session())
    image = resize_foreground(image, 0.85)

    model = SF3D.from_pretrained(
        os.environ.get("SF3D_MODEL", "stabilityai/stable-fast-3d"),
        config_name="config.yaml",
        weight_name="model.safetensors",
    )
    model.to(device)
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" else _nullcontext():
            mesh, _ = model.run_image(
                image,
                bake_resolution=args.texture_resolution,
                remesh=args.remesh,
                vertex_count=args.vertex_count,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output, include_normals=True)
    print(f"Stable Fast 3D GLB: {args.output}", flush=True)


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


if __name__ == "__main__":
    main()
