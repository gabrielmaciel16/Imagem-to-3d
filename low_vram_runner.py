"""Isolated adapters for community low-VRAM engines; no quality guarantees."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parent


def load_hunyuan_adapter():
    # Minimal host contract used by the unmodified Modly extension.
    class BaseGenerator:
        def __init__(self, model_dir, outputs_dir):
            self.model_dir, self.outputs_dir = model_dir, outputs_dir
            self._model = None

        def unload(self):
            self._model = None

        def _report(self, callback, percent, message):
            if callback:
                callback(percent, message)

        @staticmethod
        def _check_cancelled(event):
            if event and event.is_set():
                raise RuntimeError("Generation cancelled")

    for name in ("services", "services.generators", "services.generators.base"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["services.generators.base"].BaseGenerator = BaseGenerator
    spec = importlib.util.spec_from_file_location("hunyuan21_adapter", ROOT / "hunyuan21-lowvram/generator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Hunyuan3D21LowVRAMGenerator


def hunyuan(args):
    generator = load_hunyuan_adapter()(ROOT / "models/hunyuan21-int8", args.output.parent)
    try:
        generated = generator.generate(args.image.read_bytes(), {
            "precision": "int8", "memory_profile": "low_memory",
            "num_inference_steps": 30, "octree_resolution": 256,
            "num_chunks": 2000, "seed": 12345,
            "remove_background": not args.no_remove_bg,
        }, lambda pct, msg: print(f"{pct}% {msg}", flush=True))
        generated.replace(args.output)
    finally:
        generator.unload()


def trellis(args):
    import gc
    import torch
    from PIL import Image
    sys.path.insert(0, str(ROOT / "trellis2-lowvram"))
    from pipeline_worker import _apply_patches
    _apply_patches()
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    import o_voxel

    pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipeline.low_vram = True
    pipeline.cuda()
    with Image.open(args.image) as image:
        image = image.convert("RGBA")
    with torch.inference_mode():
        mesh = pipeline.run(image, seed=12345, pipeline_type="512",
                            preprocess_image=not args.no_remove_bg)[0]
        layout = pipeline.pbr_attr_layout
        # Release models before UV unwrapping and texture baking.
        for model in pipeline.models.values():
            model.cpu()
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
        mesh.attrs = mesh.attrs.float()
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
            coords=mesh.coords, attr_layout=layout, grid_size=512,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=100000, texture_size=args.texture_size,
            remesh=True, remesh_band=1, remesh_project=0, use_tqdm=True,
        )
        glb.export(str(args.output))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("hunyuan21", "trellis2"), required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--texture-size", type=int, choices=(512, 1024, 2048), default=1024)
    parser.add_argument("--no-remove-bg", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    # The download cache is local to the project; the login stays in the usual place.
    os.environ.setdefault("HF_TOKEN_PATH", str(Path.home() / ".cache/huggingface/token"))
    os.environ.setdefault("HF_HOME", str(ROOT / "models/hf-lowvram"))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel neste ambiente")
    if args.check:
        if args.engine == "hunyuan21":
            import mmgp, optimum.quanto, transformers, diffusers
            load_hunyuan_adapter()
        else:
            sys.path.insert(0, str(ROOT / "trellis2-lowvram"))
            import o_voxel, cumesh, flex_gemm, nvdiffrast, xformers
            from trellis2.pipelines import Trellis2ImageTo3DPipeline
        print(json.dumps({"dependencies": "ok", "generation_verified": False,
                          "gpu": torch.cuda.get_device_name(0)}))
        return
    if not args.image or not args.output:
        parser.error("--image e --output sao obrigatorios")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    try:
        (hunyuan if args.engine == "hunyuan21" else trellis)(args)
    finally:
        metrics = {"engine": args.engine, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                   "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                   "output_exists": args.output.is_file()}
        args.output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
