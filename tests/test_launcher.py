"""The launcher replaces a running server that is older than the files on disk.

Run with: .venv-mv\\Scripts\\python.exe -m tests.test_launcher
"""

from pathlib import Path
import shutil
import socket
import sys
import tempfile

import launcher

ROOT = Path(__file__).resolve().parents[1]

# Stands in for app.py: a real server process that reports its version like the app does.
STUB = """
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, os
import app_version

ROOT = Path(__file__).resolve().parent
VERSION = app_version.fingerprint(ROOT)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"app": "image3d", "version": VERSION, "pid": os.getpid(),
                           "busy": (ROOT / "busy").exists()}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *arguments):
        pass

ThreadingHTTPServer(("127.0.0.1", int(os.environ["IMAGE3D_PORT"])), Handler).serve_forever()
"""


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def project(temp):
    root = Path(temp)
    shutil.copy(ROOT / "app_version.py", root)
    (root / "app.py").write_text(STUB, encoding="utf-8")
    (root / "index.html").write_text("um", encoding="utf-8")
    return root


def pid(port):
    return launcher.probe(port)["pid"]


def test_starts_keeps_and_replaces_the_server():
    with tempfile.TemporaryDirectory() as temp:
        root, port = project(temp), free_port()
        try:
            assert launcher.ensure_server(port, root, sys.executable) == "started"
            first = pid(port)
            assert launcher.ensure_server(port, root, sys.executable) == "current"
            assert pid(port) == first
            (root / "index.html").write_text("dois", encoding="utf-8")
            (root / "busy").write_text("")
            assert launcher.ensure_server(port, root, sys.executable) == "busy"
            assert pid(port) == first, "a running generation must not be interrupted"
            (root / "busy").unlink()
            assert launcher.ensure_server(port, root, sys.executable) == "restarted"
            assert pid(port) != first
            assert launcher.ensure_server(port, root, sys.executable) == "current"
        finally:
            running = launcher.probe(port)
            if running and running.get("pid"):
                launcher.stop(port, running["pid"])


def test_another_program_on_the_port_is_left_alone():
    with tempfile.TemporaryDirectory() as temp, socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        assert launcher.ensure_server(other.getsockname()[1], project(temp), sys.executable) == "unknown"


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
