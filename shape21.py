"""Shape of a turnaround model from Hunyuan 2.1, which works from the front view only.

The engine lives in its own environment, so it runs as a separate process.
The colors still come from all the views, through the usual texture step.
"""

from pathlib import Path
import subprocess
import tempfile

from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "hunyuan21-lowvram" / "venv" / "Scripts" / "python.exe"
RUNNER = ROOT / "low_vram_runner.py"
WEIGHTS = ROOT / "models" / "hunyuan21-int8" / "hunyuan_3d_v2.1.safetensors"


def ready():
    """Installed; the weights come down on the first generation if they are not here yet."""
    return PYTHON.is_file() and RUNNER.is_file()


def squared(picture, margin=1.15):
    """Center the cut-out object on a transparent square, as the engine expects."""
    picture = picture.convert("RGBA")
    box = picture.getchannel("A").point(lambda a: 255 if a > 32 else 0).getbbox()
    if box:
        picture = picture.crop(box)
    side = int(max(picture.size) * margin)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(picture, ((side - picture.width) // 2, (side - picture.height) // 2))
    return square


def choose(shape, front, engine, multiview, available):
    """Shape from the best engine for "auto", falling back to the multiview model."""
    if shape == "mv" or (shape == "auto" and not available):
        return multiview()
    try:
        return engine(front)
    except RuntimeError as exc:
        if shape != "auto":
            raise
        print(f"{exc}\nUsando o Hunyuan 2mv no lugar.", flush=True)
        return multiview()


def generate(front, python=PYTHON, runner=RUNNER):
    """Mesh of the cut-out front picture, in the same axes as the multiview engine."""
    with tempfile.TemporaryDirectory() as temp:
        image, output = Path(temp) / "front.png", Path(temp) / "shape.glb"
        squared(front).save(image)
        result = subprocess.run([str(python), str(runner), "--engine", "hunyuan21", "--image", str(image),
                                 "--output", str(output), "--no-remove-bg"],
                                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode or not output.is_file():
            raise RuntimeError("Hunyuan 2.1 falhou: " + (result.stderr or result.stdout)[-1200:])
        mesh = trimesh.load(output, force="mesh")
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return mesh
