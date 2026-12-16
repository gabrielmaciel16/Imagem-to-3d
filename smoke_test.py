"""Exercise the local HTTP flow using the repository's sample image."""

from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen
import json
import time

from app import Handler, JOBS

JOBS.mkdir(exist_ok=True)
server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}"


def get(path):
    with urlopen(base + path, timeout=15) as response:
        return response.status, response.read()


assert get("/")[0] == 200
assert get("/vendor/build/three.module.js")[0] == 200
assert get("/vendor/build/three.core.js")[0] == 200
assert get("/vendor/examples/jsm/loaders/GLTFLoader.js")[0] == 200
assert get("/vendor/examples/jsm/utils/BufferGeometryUtils.js")[0] == 200
source = Path("engine/examples/chair.png").read_bytes()
request = Request(base + "/api/generate", source, {
    "Content-Type": "image/png",
    "X-Quality": "128",
    "X-Remove-Background": "false",
}, method="POST")
with urlopen(request, timeout=15) as response:
    job_id = json.load(response)["id"]

for _ in range(90):
    _, body = get("/api/jobs/" + job_id)
    job = json.loads(body)
    if job["status"] != "running":
        break
    time.sleep(1)

assert job["status"] == "done", job
assert get(job["mesh"])[1][:4] == b"glTF"
assert get(job["preview"])[1][:8] == b"\x89PNG\r\n\x1a\n"
print("HTTP upload, inference, GLB and preview: OK")
server.shutdown()
