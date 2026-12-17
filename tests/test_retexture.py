"""Exercise retexturing through the local HTTP API without starting a model generator."""

import base64
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
import numpy as np
import trimesh

import app
from texture_runner import reduce_baked_lighting


def cut_out(color, size=128):
    """An already cut-out picture: a colored square with a see-through border."""
    picture = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    border = max(1, size // 32)
    picture.paste((*color, 255), (border, border, size - border, size - border))
    return picture


def request(url, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, body, {"Content-Type": "application/json"} if body else {})
    try:
        with urlopen(req, timeout=30) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def main():
    gradient = np.linspace(50, 200, 128, dtype=np.uint8)[None, :, None]
    lit = np.empty((128, 128, 4), dtype=np.uint8)
    lit[:, :, :3] = gradient
    lit[:, :, 3] = 254
    corrected = reduce_baked_lighting(lit, 0.85)
    assert np.std(corrected[:, :, 0]) < np.std(lit[:, :, 0]) * 0.55
    assert np.array_equal(corrected[:, :, 3], lit[:, :, 3])
    with tempfile.TemporaryDirectory() as temp:
        app.JOBS = Path(temp)
        job_id = "a" * 32
        folder = app.JOBS / job_id / "0"
        folder.mkdir(parents=True)
        trimesh.creation.box().export(folder / "mesh-mv.glb")
        cut_out((220, 20, 20), 128).save(folder / "front.png")
        cut_out((220, 20, 20), 128).save(folder / "input.png")
        picture = cut_out((20, 20, 220), 128)
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG")
        encoded = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            code, _ = request(f"{base}/api/texture/{job_id}", {"resolution": 123})
            assert code == 400
            code, _ = request(f"{base}/api/texture/{job_id}", {"reduce_lighting": 2})
            assert code == 400
            code, _ = request(f"{base}/api/texture/{job_id}",
                              {"resolution": 1024, "metallic": 0.5, "roughness": 0.65,
                               "reduce_lighting": 0.5,
                               "references": {"back": encoded}})
            assert code == 202
            for _ in range(90):
                _, status = request(f"{base}/api/jobs/{job_id}")
                if status["status"] != "running":
                    break
                time.sleep(1)
            assert status["status"] == "done", status
            assert status["textured"] is True, status
            assert status["mesh"].endswith("mesh-mv-textured.glb")
            mesh = trimesh.load(folder / "mesh-mv-textured.glb", force="mesh")
            assert len(mesh.faces) == 12
            assert mesh.visual.material.baseColorTexture.size == (1024, 1024)
            assert mesh.visual.material.metallicFactor == 0.5
            assert mesh.visual.material.roughnessFactor == 0.65
            assert (folder / "back.png").is_file()
            print("Retextura HTTP: OK; UV e textura 1024x1024; malha preservada")
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
