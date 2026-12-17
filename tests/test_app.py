"""Material, mesh repair and rigging features through the local HTTP API.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_app
"""

from pathlib import Path
import base64
import io
import json
import os
import struct
import tempfile
import threading
import time

from PIL import Image
import trimesh

import app
import app_version
import mesh_tools
import texture_runner
from tests.test_retexture import request


def cut_out(color, size=128):
    """An already cut-out picture: a colored square with a see-through border."""
    picture = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    border = max(1, size // 32)
    picture.paste((*color, 255), (border, border, size - border, size - border))
    return picture


def wait(base, job_id):
    for _ in range(180):
        _, status = request(f"{base}/api/jobs/{job_id}")
        if status["status"] != "running":
            return status
        time.sleep(1)
    raise AssertionError("tarefa não terminou")


def test_material_names_match_the_texturizer():
    assert set(app.MATERIAL_NAMES) == set(texture_runner.MATERIALS)


def test_holes_are_closed():
    mesh = trimesh.creation.icosphere(subdivisions=3)
    mesh.update_faces([i > 5 for i in range(len(mesh.faces))])
    assert not mesh.is_watertight
    assert mesh_tools.repair(mesh).is_watertight


def test_materials_and_rig_over_http():
    with tempfile.TemporaryDirectory() as temp:
        app.JOBS = Path(temp)
        job_id = "b" * 32
        folder = app.JOBS / job_id / "0"
        folder.mkdir(parents=True)
        trimesh.creation.capsule(height=2, radius=0.3).export(folder / "mesh-mv.glb")
        cut_out((220, 20, 20), 128).save(folder / "front.png")
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for bad in ({"materials": [{"color": "red", "material": "metal"}]},
                        {"materials": [{"color": "#ff0000", "material": "gold"}]},
                        {"materials": "metal"}, {"normal_strength": 3}):
                code, _ = request(f"{base}/api/texture/{job_id}", bad)
                assert code == 400, bad
            code, _ = request(f"{base}/api/texture/{job_id}", {
                "resolution": 1024, "normal_strength": 0.3,
                "materials": [{"color": "#dc1414", "material": "metal"}]})
            assert code == 202
            status = wait(base, job_id)
            assert status["textured"] and status["palette"], status
            assert status["views"][0]["name"] == "front"
            code, _ = request(f"{base}/api/rig/{'c' * 32}", {})
            assert code == 404
            if app.find_blender():
                code, _ = request(f"{base}/api/rig/{job_id}", {})
                assert code == 202
                status = wait(base, job_id)
                assert status["rigged"].endswith("mesh-rigged.glb"), status
                data = (folder / "mesh-rigged.glb").read_bytes()
                gltf = json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])
                assert gltf["skins"][0]["joints"] and gltf["images"], "esqueleto e textura"
        finally:
            server.shutdown()


def test_light_version_over_http_keeps_the_original_mesh():
    with tempfile.TemporaryDirectory() as temp:
        app.JOBS = Path(temp)
        job_id = "e" * 32
        folder = app.JOBS / job_id / "0"
        folder.mkdir(parents=True)
        trimesh.creation.icosphere(subdivisions=6).export(folder / "mesh-mv.glb")  # 81920 faces
        original = (folder / "mesh-mv.glb").read_bytes()
        cut_out((220, 20, 20), 128).save(folder / "front.png")
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for bad in (5, "10000", True):
                code, _ = request(f"{base}/api/texture/{job_id}", {"faces": bad})
                assert code == 400, bad
            code, _ = request(f"{base}/api/texture/{job_id}", {"resolution": 1024, "faces": 10000})
            assert code == 202
            status = wait(base, job_id)
            assert status["textured"] and status["faces"] <= 10000, status
            light = trimesh.load(folder / "mesh-mv-textured.glb", force="mesh")
            assert len(light.faces) == status["faces"]
            assert light.visual.material.normalTexture is not None
            assert (folder / "mesh-mv.glb").read_bytes() == original
        finally:
            server.shutdown()


def test_typed_part_names_are_saved_as_references():
    """The GPU model is replaced by a script that fails at once; only the upload matters."""
    with tempfile.TemporaryDirectory() as temp:
        app.JOBS = Path(temp) / "jobs"
        fake = Path(temp) / "fake_mv.py"
        fake.write_text("import sys; sys.exit('sem GPU no teste')\n", encoding="utf-8")
        real_runner, app.MV_RUNNER = app.MV_RUNNER, fake
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        buffer = io.BytesIO()
        cut_out((9, 9, 9), 16).save(buffer, "PNG")
        picture = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        try:
            for bad in ("Ombreira", [{"name": "  ", "image": picture}], [{"name": "x" * 41, "image": picture}],
                        [{"name": 5, "image": picture}], [{"name": "Ombreira", "image": "nada"}],
                        [{"name": "Ombreira", "image": picture}] * 21):
                code, _ = request(f"{base}/api/generate-mv", {"front": picture, "custom": bad})
                assert code == 400, str(bad)[:80]
            code, answer = request(f"{base}/api/generate-mv", {"front": picture, "custom": [
                {"name": " Ombreira esquerda ", "image": picture}, {"name": "../../Cauda", "image": picture}]})
            assert code == 202, answer
            wait(base, answer["id"])
            folder = app.JOBS / answer["id"] / "0"
            names = json.loads((folder / "partes.json").read_text(encoding="utf-8"))
            assert names == {"parte-01.png": "Ombreira esquerda", "parte-02.png": "../../Cauda"}, names
            assert all((folder / name).is_file() for name in names)
        finally:
            app.MV_RUNNER = real_runner
            server.shutdown()


def test_server_reports_its_version_and_whether_it_is_busy():
    server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        app.jobs.clear()
        code, answer = request(f"{base}/api/version")
        assert code == 200 and answer["app"] == "image3d", answer
        assert answer["version"] == app_version.fingerprint(app.ROOT) and answer["pid"] == os.getpid()
        assert answer["busy"] is False
        app.jobs["f" * 32] = {"status": "running", "message": ""}
        assert request(f"{base}/api/version")[1]["busy"] is True
    finally:
        app.jobs.clear()
        server.shutdown()


def test_ai_texture_is_an_extra_that_keeps_the_default_mesh():
    """The GPU model is replaced by a script that writes the output, or fails on request."""
    with tempfile.TemporaryDirectory() as temp:
        app.JOBS = Path(temp) / "jobs"
        job_id = "d" * 32
        folder = app.JOBS / job_id / "0"
        folder.mkdir(parents=True)
        fake = Path(temp) / "fake_paint.py"
        fake.write_text("import sys, shutil, pathlib\n"
                        "mesh, out, *images = sys.argv[1:]\n"
                        "if pathlib.Path(mesh).with_name('fail').exists(): sys.exit('boom')\n"
                        "pathlib.Path(out).write_text(','.join(pathlib.Path(i).stem for i in images))\n",
                        encoding="utf-8")
        real_runner, app.PAINT_RUNNER = app.PAINT_RUNNER, fake
        server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            code, _ = request(f"{base}/api/paint/{job_id}", {})
            assert code == 404
            for name in ("mesh-mv.glb", "mesh-mv-textured.glb"):
                (folder / name).write_bytes(b"glTF")
            for name in ("right.png", "front.png", "input.png"):
                Image.new("RGBA", (8, 8)).save(folder / name)
            code, _ = request(f"{base}/api/paint/{job_id}", {})
            assert code == 202
            status = wait(base, job_id)
            assert status["painted"].endswith("mesh-mv-paint.glb"), status
            assert status["mesh"].endswith("mesh-mv-textured.glb"), status
            assert (folder / "mesh-mv-paint.glb").read_text() == "front,right"
            (folder / "fail").write_text("")
            request(f"{base}/api/paint/{job_id}", {})
            status = wait(base, job_id)
            assert "boom" in status["message"] and status["painted"], status
            app.jobs.clear()                      # as after restarting the server
            _, status = request(f"{base}/api/jobs/{job_id}")
            assert status["painted"].endswith("mesh-mv-paint.glb"), status
        finally:
            app.PAINT_RUNNER = real_runner
            server.shutdown()


if __name__ == "__main__":
    failed = 0
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                print("PASS", name)
            except Exception as exc:
                failed += 1
                print("FAIL", name, type(exc).__name__, str(exc)[:300])
    raise SystemExit(failed)
