"""Install engines in separate runtimes. Model access uses original HF repositories."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=("hunyuan21", "trellis2"))
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Execute com Python 3.11")
    directory = ROOT / ("hunyuan21-lowvram" if args.engine == "hunyuan21" else "trellis2-lowvram")
    if args.engine == "hunyuan21":
        import torch

        major, minor = torch.cuda.get_device_capability(0)  # 86 is an RTX 30, 89 an RTX 40
        subprocess.run([sys.executable, str(directory / "setup.py"), sys.executable,
                        str(directory), f"{major}{minor}", "126"], check=True)
    else:
        subprocess.run([sys.executable, "-m", "venv", str(directory / "venv")], check=True)
        python = directory / "venv/Scripts/python.exe"
        def pip(*packages):
            subprocess.run([str(python), "-m", "pip", "install", *packages], check=True)
        pip("--upgrade", "pip")
        pip("torch==2.8.0+cu128", "torchvision==0.23.0+cu128", "torchaudio==2.8.0+cu128",
            "--index-url", "https://download.pytorch.org/whl/cu128")
        pip("-r", str(directory / "requirements-lock.txt"))
        pip("xformers==0.0.32.post2", "--no-deps", "--index-url", "https://download.pytorch.org/whl/cu128")
        for wheel in sorted((directory / "whl").glob("*.whl")):
            if not wheel.name.lower().startswith(("pillow", "flash_attn")):
                pip("--no-deps", str(wheel))
    python = directory / "venv/Scripts/python.exe"
    subprocess.run([str(python), str(ROOT / "low_vram_runner.py"), "--engine", args.engine, "--check"], check=True)
    print("Dependencias verificadas. A geracao real e os pesos ainda precisam ser validados.")


if __name__ == "__main__":
    main()
