"""Requests from other sites, caching and compression of the local server.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_server
"""

from contextlib import contextmanager
import gzip
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time

import trimesh

import app
from tests.test_app import cut_out, wait


@contextmanager
def server():
    instance = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    try:
        yield instance.server_port
    finally:
        instance.shutdown()


def call(port, method, path, headers=None, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    headers = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    connection.request(method, path, body=body, headers=headers)
    response = connection.getresponse()
    return response.status, dict(response.getheaders()), response.read()


def test_other_sites_cannot_use_the_app():
    with server() as port:
        status, _, _ = call(port, "GET", "/api/version", {"Host": "ataque.exemplo:80"})
        assert status == 403, "a page renamed to point at this computer (DNS rebinding)"
        status, _, _ = call(port, "POST", "/api/rig/" + "a" * 32, {"Origin": "https://ataque.exemplo"})
        assert status == 403, "a form on another site"
        status, _, _ = call(port, "POST", "/api/rig/" + "a" * 32, {"Origin": f"http://127.0.0.1:{port}"})
        assert status != 403
        status, _, _ = call(port, "GET", "/api/version", {"Host": f"localhost:{port}"})
        assert status == 200


def test_viewer_is_compressed_and_cached_by_version():
    with server() as port:
        status, headers, body = call(port, "GET", "/viewer.js", {"Accept-Encoding": "gzip"})
        assert status == 200 and headers.get("Content-Encoding") == "gzip"
        assert gzip.decompress(body) == app.VIEWER and len(body) < len(app.VIEWER) / 2
        status, _, body = call(port, "GET", "/viewer.js", {"If-None-Match": headers["ETag"]})
        assert status == 304 and body == b""
        status, headers, body = call(port, "GET", "/", {"Accept-Encoding": "gzip"})
        assert headers.get("Content-Encoding") == "gzip" and gzip.decompress(body) == app.HTML


def test_model_files_are_not_downloaded_again_when_unchanged():
    with tempfile.TemporaryDirectory() as temp, server() as port:
        app.JOBS = Path(temp)
        job_id = "7" * 32
        folder = app.JOBS / job_id / "0"
        folder.mkdir(parents=True)
        trimesh.creation.box().export(folder / "mesh-mv.glb")
        call(port, "GET", f"/api/jobs/{job_id}")
        status, headers, body = call(port, "GET", f"/files/{job_id}/0/mesh-mv.glb")
        assert status == 200 and body and "ETag" in headers
        status, _, body = call(port, "GET", f"/files/{job_id}/0/mesh-mv.glb", {"If-None-Match": headers["ETag"]})
        assert status == 304 and body == b""
        time.sleep(0.05)
        trimesh.creation.icosphere().export(folder / "mesh-mv.glb")
        status, _, _ = call(port, "GET", f"/files/{job_id}/0/mesh-mv.glb", {"If-None-Match": headers["ETag"]})
        assert status == 200


def test_retexturing_keeps_the_ai_texture_link():
    with tempfile.TemporaryDirectory() as temp, server() as port:
        app.JOBS = Path(temp)
        job_id = "6" * 32
        folder = app.JOBS / job_id / "0"
        folder.mkdir(parents=True)
        trimesh.creation.capsule(height=2, radius=0.3).export(folder / "mesh-mv.glb")
        (folder / "mesh-mv-paint.glb").write_bytes(b"glTF")
        cut_out((200, 30, 30)).save(folder / "front.png")
        status, _, _ = call(port, "POST", f"/api/texture/{job_id}", {"Content-Type": "application/json"},
                            json.dumps({"resolution": 1024}))
        assert status == 202
        job = wait(f"http://127.0.0.1:{port}", job_id)
        assert job["textured"] and job["painted"].endswith("mesh-mv-paint.glb"), job


def test_removed_single_image_engine_says_so():
    with server() as port:
        status, _, body = call(port, "POST", "/api/generate", {"Content-Type": "image/png"}, b"x" * 10)
        assert status == 410 and "TripoSR" in json.loads(body)["error"]


def test_quad_version_over_http():
    with tempfile.TemporaryDirectory() as temp, server() as port:
        app.JOBS = Path(temp)
        job_id = "5" * 32
        folder = app.JOBS / job_id / "0"
        folder.mkdir(parents=True)
        trimesh.creation.icosphere(subdivisions=6).export(folder / "mesh-mv.glb")
        cut_out((40, 120, 200)).save(folder / "front.png")
        status, _, _ = call(port, "POST", f"/api/texture/{job_id}", {"Content-Type": "application/json"},
                            json.dumps({"resolution": 1024, "quads": "sim"}))
        assert status == 400
        status, _, _ = call(port, "POST", f"/api/texture/{job_id}", {"Content-Type": "application/json"},
                            json.dumps({"resolution": 1024, "quads": True}))
        assert status == 202
        job = wait(f"http://127.0.0.1:{port}", job_id)
        assert job["textured"] and 14000 <= job["faces"] <= 26000, job
        assert "quadriláteros" in job["message"], job["message"]


def test_sheet_poses_are_found_and_named_by_the_server():
    import base64, io
    from tests.test_sheet_views import sheet

    buffer = io.BytesIO()
    sheet(["BACK VIEW", "LEFT SIDE VIEW", "FRONT VIEW", None, None]).save(buffer, "PNG")
    image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    with server() as port:
        status, _, _ = call(port, "POST", "/api/sheet", {"Content-Type": "application/json"}, json.dumps({"image": "x"}))
        assert status == 400
        status, _, body = call(port, "POST", "/api/sheet", {"Content-Type": "application/json"}, json.dumps({"image": image}))
        assert status == 200, body
        found = json.loads(body)["views"]
        assert [v["view"] for v in found] == ["back", "left", "front", "right"], found
        assert [v["how"] for v in found] == ["texto", "texto", "texto", "forma"], found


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
