"""Local image-to-3D interface: Hunyuan3D shape, texture from the user's views."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import json
import base64
import binascii
import gzip
import io
import mimetypes
import os
import re
import shutil
from PIL import Image
import subprocess
import threading
import uuid

import app_version
import shape21


ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "jobs"
VERSION = app_version.fingerprint(ROOT)  # of the code this process loaded
HTML = (ROOT / "index.html").read_bytes()
VIEWER = (ROOT / "viewer.js").read_bytes()
# Page and viewer are compressed once; they change only when the app restarts.
STATIC = {"/": (HTML, "text/html; charset=utf-8"), "/viewer.js": (VIEWER, "text/javascript")}
STATIC_GZ = {path: gzip.compress(body, 9) for path, (body, _) in STATIC.items()}
LOCAL_NAMES = ("127.0.0.1", "localhost")
THREE = ROOT / "node_modules" / "three"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MODEL_VIEWS = ("front", "left", "back", "right")
EXTRA_VIEWS = ("top", "bottom", "front_left_34", "front_right_34", "back_left_34", "back_right_34")
DETAIL_VIEWS = ("head", "arm", "leg", "torso", "hands", "feet")
ALL_VIEWS = MODEL_VIEWS + EXTRA_VIEWS + DETAIL_VIEWS + ("complete",)
MAX_COMPLETE_BYTES = 80 * 1024 * 1024
MAX_MULTIVIEW_BYTES = 320 * 1024 * 1024
MV_PYTHON = ROOT / ".venv-mv" / "Scripts" / "python.exe"
MV_RUNNER = ROOT / "multiview_runner.py"
TEXTURE_RUNNER = ROOT / "texture_runner.py"
SF3D_ROOT = ROOT / "stable-fast-3d"
SF3D_RUNNER = ROOT / "sf3d_runner.py"
SF3D_PYTHON = ROOT / ".venv-sf3d" / "Scripts" / "python.exe"
RIG_RUNNER = ROOT / "rig_blender.py"
PAINT_RUNNER = ROOT / "paint_runner.py"
FACE_BUDGETS = (0, 10_000, 30_000)  # 0 keeps the generated mesh
QUAD_BUDGET = 10_000  # quads asked of Instant Meshes
MAX_SHEETS = 6  # turnaround sheets in one upload
MAX_CUSTOM_PARTS = 20  # reference pictures with a typed body part name
MATERIAL_NAMES = ("metal", "painted", "plastic", "fabric", "hair", "skin", "matte")
# (octree resolution, diffusion steps) of the multiview shape model
DETAIL_LEVELS = {"normal": (256, 30), "high": (320, 40)}
jobs = {}
lock = threading.Lock()
gpu_lock = threading.Lock()
LOW_MEMORY_ENGINES = {"hunyuan21": ROOT / "hunyuan21-lowvram/venv/Scripts/python.exe",
                      "trellis2": ROOT / "trellis2-lowvram/venv/Scripts/python.exe"}


def mesh_lod_ready():
    import mesh_lod

    return mesh_lod.quads_ready()


def shape21_ready():
    return shape21.ready()


def low_memory_ready(engine):
    python = LOW_MEMORY_ENGINES[engine]
    if not python.is_file():
        return False
    try:
        result = subprocess.run([str(python), str(ROOT / "low_vram_runner.py"),
                                 "--engine", engine, "--check"], cwd=ROOT,
                                capture_output=True, timeout=90)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run_low_memory_job(job_id, image_path, engine, texture_size, remove_bg):
    folder = JOBS / job_id / "0"
    output = folder / "mesh-lowvram.glb"
    command = [str(LOW_MEMORY_ENGINES[engine]), str(ROOT / "low_vram_runner.py"),
               "--engine", engine, "--image", str(image_path), "--output", str(output),
               "--texture-size", str(texture_size)]
    if not remove_bg:
        command.append("--no-remove-bg")
    try:
        with lock:
            jobs[job_id] = {"status": "running", "engine": engine,
                           "message": "Modo experimental 8 GB: carregando e processando por etapas..."}
        with gpu_lock:
            with (folder / "generation.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not output.is_file():
            tail = (folder / "generation.log").read_text(encoding="utf-8", errors="replace")[-2200:]
            raise RuntimeError(tail or "Motor terminou sem produzir uma malha")
        job = {"status": "done", "engine": engine, "textured": engine == "trellis2",
               "message": "Modelo com materiais PBR pronto" if engine == "trellis2" else "Malha Hunyuan 2.1 pronta (sem textura neural)",
               "mesh": f"/files/{job_id}/0/mesh-lowvram.glb",
               "preview": f"/files/{job_id}/0/input.png"}
        (folder / "lowvram-result.json").write_text(json.dumps(job), encoding="utf-8")
        with lock:
            jobs[job_id] = job
    except Exception as exc:
        with lock:
            jobs[job_id] = {"status": "error", "engine": engine, "message": str(exc)}


def sf3d_dependencies_ready():
    site_packages = SF3D_PYTHON.parent.parent / "Lib" / "site-packages"
    return (site_packages / "texture_baker").is_dir() and (site_packages / "uv_unwrapper").is_dir()


def reference_urls(job_id):
    folder = JOBS / job_id / "0"
    return {view: f"/files/{job_id}/0/{view}.png" for view in ALL_VIEWS
            if (folder / f"{view}.png").is_file()}


def texture_info(folder, output_name):
    """View fit and color palette saved next to a textured mesh."""
    path = (folder / output_name).with_suffix(".json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {"palette": data["palette"], "views": data["views"], "faces": data.get("faces")}
    except (OSError, ValueError, KeyError):
        return {}


def find_blender():
    configured = os.environ.get("BLENDER_PATH") or shutil.which("blender")
    if configured and Path(configured).is_file():
        return configured
    base = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
    found = sorted(base.glob("Blender */blender.exe"),
                   key=lambda p: [int(n) for n in re.findall(r"\d+", p.parent.name)])
    return str(found[-1]) if found else None


def rig_job(job_id, source_name, previous):
    folder = JOBS / job_id / "0"
    temporary = folder / "mesh-rigged-next.glb"
    temporary.unlink(missing_ok=True)
    try:
        result = subprocess.run([find_blender(), "-b", "--factory-startup", "--python-exit-code", "1",
                                 "-P", str(RIG_RUNNER), "--", str(folder / source_name), str(temporary)],
                                cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=900)
        success = result.returncode == 0 and temporary.is_file() and temporary.stat().st_size > 0
        if success:
            temporary.replace(folder / "mesh-rigged.glb")
        message = ("Esqueleto adicionado. Confira as juntas antes de animar." if success
                   else "Rigging falhou: " + (result.stderr or result.stdout)[-900:])
        job = {**previous, "status": "done", "message": message}
        if success:
            job["rigged"] = f"/files/{job_id}/0/mesh-rigged.glb"
    except Exception as exc:
        job = {**previous, "status": "done", "message": f"Rigging falhou: {exc}"}
    with lock:
        jobs[job_id] = job


def paint_job(job_id, previous):
    """Optional AI texture, kept beside the default mesh instead of replacing it."""
    folder = JOBS / job_id / "0"
    temporary = folder / "mesh-mv-paint-next.glb"
    temporary.unlink(missing_ok=True)
    command = [str(MV_PYTHON), str(PAINT_RUNNER), str(folder / "mesh-mv.glb"), str(temporary)]
    command += [str(folder / f"{view}.png") for view in MODEL_VIEWS if (folder / f"{view}.png").is_file()]
    try:
        with gpu_lock:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", timeout=7200,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        success = result.returncode == 0 and temporary.is_file() and temporary.stat().st_size > 0
        if success:
            temporary.replace(folder / "mesh-mv-paint.glb")
        message = ("Textura por IA pronta. Compare com a textura padrão antes de usar." if success
                   else "Textura por IA falhou: " + (result.stderr or result.stdout)[-900:])
    except Exception as exc:
        success, message = False, f"Textura por IA falhou: {exc}"
    job = {**previous, "status": "done", "message": message}
    job.pop("view", None)
    if (folder / "mesh-mv-paint.glb").is_file():
        job["painted"] = f"/files/{job_id}/0/mesh-mv-paint.glb"
        if success:
            job["view"] = job["painted"]
    with lock:
        jobs[job_id] = job


def latest_mesh(folder):
    for name in ("mesh-mv-textured.glb", "mesh-single-textured.glb", "mesh-sf3d.glb",
                 "mesh-lowvram.glb", "mesh-mv.glb", "mesh-upright-v2.glb"):
        if (folder / name).is_file():
            return name
    return None


def shape_mesh(folder):
    """The most detailed geometry of a job, textured or not."""
    for name in ("mesh-mv.glb", "mesh-upright-v2.glb", "mesh-sf3d.glb", "mesh-lowvram.glb"):
        if (folder / name).is_file():
            return folder / name
    return None


def texture_mesh(job_id, source_name, output_name, texture_size=2048, metallic=0.0, roughness=1.0,
                 reduce_lighting=0.0, normal_strength=0.0, materials=None, faces=0, quads=0):
    folder = JOBS / job_id / "0"
    output = folder / output_name
    temporary = folder / (output.stem + "-next.glb")
    temporary.unlink(missing_ok=True)
    command = [str(MV_PYTHON), str(TEXTURE_RUNNER), "--mesh", str(folder / source_name),
               "--views-dir", str(folder), "--output", str(temporary), "--size", str(texture_size),
               "--metallic", str(metallic), "--roughness", str(roughness),
               "--reduce-lighting", str(reduce_lighting),
               "--normal-strength", str(normal_strength),
               "--faces", str(faces), "--quads", str(quads),
               "--info", str(temporary.with_suffix(".json"))]
    if materials:
        choices = folder / "materials.json"
        choices.write_text(json.dumps(materials), encoding="utf-8")
        command += ["--materials", str(choices)]
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                                encoding="utf-8", errors="replace",
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if result.returncode == 0 and temporary.is_file() and temporary.stat().st_size > 0:
            temporary.replace(output)
            if temporary.with_suffix(".json").is_file():
                temporary.with_suffix(".json").replace(output.with_suffix(".json"))
            (folder / "mesh-rigged.glb").unlink(missing_ok=True)  # rigged from the old texture
            return True, ""
        return False, (result.stderr or result.stdout)[-1200:]
    except Exception as exc:
        return False, str(exc)


def recolor_job(job_id, source_name, output_name, *options):
    try:
        with gpu_lock:
            textured, error = texture_mesh(job_id, source_name, output_name, *options)
        folder = JOBS / job_id / "0"
        available = (folder / output_name).is_file()
        info = texture_info(folder, output_name) if available else {}
        count = f" ({info['faces']:,} triângulos)".replace(",", ".") if info.get("faces") else ""
        if options and options[-1]:
            count += ", em quadriláteros"
        with lock:
            jobs[job_id] = {
                "status": "done",
                "message": "Modelo com textura pronto" + count if textured else (f"Nova textura falhou; textura anterior preservada: {error}" if available else f"Textura falhou: {error}"),
                "mesh": f"/files/{job_id}/0/{output_name if available else source_name}",
                "textured": available,
                "preview": f"/files/{job_id}/0/input.png" if (folder / "input.png").is_file() else None,
                "references": reference_urls(job_id),
                **info,
            }
            if (folder / "mesh-mv-paint.glb").is_file():  # the AI texture is a separate file
                jobs[job_id]["painted"] = f"/files/{job_id}/0/mesh-mv-paint.glb"
    except Exception as exc:
        with lock:
            jobs[job_id] = {"status": "error", "message": str(exc)}


def upright_mesh(job_id):
    """Y-up GLB of a model made by the removed TripoSR engine, so old jobs still open."""
    import numpy as np
    import trimesh

    folder = JOBS / job_id / "0"
    original = folder / "mesh.glb"
    upright = folder / "mesh-upright-v2.glb"
    if not original.is_file():
        return None
    if upright.is_file() and upright.stat().st_mtime_ns >= original.stat().st_mtime_ns:
        return upright
    scene = trimesh.load(original, force="scene")
    for geometry in scene.geometry.values():
        if geometry.is_watertight and geometry.volume < 0:
            geometry.invert()
    rotation_x = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    rotation_y = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
    scene.apply_transform(rotation_y @ rotation_x)
    temporary = folder / "mesh-upright-v2.tmp"
    temporary.write_bytes(scene.export(file_type="glb"))
    temporary.replace(upright)
    return upright


def run_sf3d_job(job_id, image_path, texture_size, remove_bg, remesh):
    folder = JOBS / job_id
    output = folder / "0" / "mesh-sf3d.glb"
    command = [str(SF3D_PYTHON), str(SF3D_RUNNER), "--input", str(image_path),
               "--output", str(output), "--texture-resolution", str(texture_size),
               "--remesh", remesh]
    if remove_bg:
        command.append("--remove-background")
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SF3D_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        with gpu_lock:
            result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, env=env)
        success = result.returncode == 0 and output.is_file() and output.stat().st_size > 0
        with lock:
            jobs[job_id] = {
                "status": "done" if success else "error",
                "message": "Stable Fast 3D: modelo com UV, textura e materiais pronto" if success else (result.stderr or result.stdout)[-2200:],
                "mesh": f"/files/{job_id}/0/mesh-sf3d.glb" if success else None,
                "textured": success,
                "engine": "sf3d",
                "preview": f"/files/{job_id}/0/input.png",
            }
    except Exception as exc:
        with lock:
            jobs[job_id] = {"status": "error", "message": str(exc), "engine": "sf3d"}


def run_multiview_job(job_id, views, detail="normal", shape="auto", symmetry="off"):
    folder = JOBS / job_id / "0"
    command = [str(MV_PYTHON), str(MV_RUNNER), "--output", str(folder / "mesh-mv.glb"), "--shape", shape,
               "--symmetry", symmetry]
    for view in MODEL_VIEWS:
        if view in views:
            command += [f"--{view}", str(views[view])]
    try:
        resolution, steps = DETAIL_LEVELS[detail]
        with gpu_lock:
            result = subprocess.run(command + ["--resolution", str(resolution), "--steps", str(steps)],
                                    cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        mesh = folder / "mesh-mv.glb"
        success = result.returncode == 0 and mesh.is_file() and mesh.stat().st_size > 0
        if success:
            with lock:
                jobs[job_id] = {"status": "running", "message": "Aplicando textura e cores..."}
        textured, texture_error = texture_mesh(job_id, "mesh-mv.glb", "mesh-mv-textured.glb") if success else (False, "")
        with lock:
            jobs[job_id] = {
                "status": "done" if success else "error",
                "message": ("Modelo com textura pronto" if textured else "Malha pronta; textura indisponível: " + texture_error) if success else (result.stderr or result.stdout)[-1800:],
                "mesh": f"/files/{job_id}/0/{'mesh-mv-textured.glb' if textured else 'mesh-mv.glb'}" if success else None,
                "textured": textured,
                "preview": f"/files/{job_id}/0/input.png",
                "references": reference_urls(job_id),
                **(texture_info(folder, "mesh-mv-textured.glb") if textured else {}),
            }
    except Exception as exc:
        with lock:
            jobs[job_id] = {"status": "error", "message": str(exc)}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type="application/json", etag=None, compressed=None):
        """Send a body; with an ETag the browser may keep it and ask again cheaply."""
        if etag and self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        if compressed is not None and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = compressed
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache" if etag else "no-store")
        if etag:
            self.send_header("ETag", etag)
        if body is compressed:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        self.wfile.write(body)

    def trusted(self):
        """Only this computer's own page may use the app.

        The Host check stops a website that renames itself to 127.0.0.1 from
        reading answers; the Origin check stops forms on other sites from
        starting work here.
        """
        host = urlparse("//" + self.headers.get("Host", "")).hostname
        origin = self.headers.get("Origin")
        if host not in LOCAL_NAMES:
            return False
        if origin is None:
            return True
        parsed = urlparse(origin)
        return parsed.hostname in LOCAL_NAMES and parsed.port == self.server.server_port

    def do_GET(self):
        if not self.trusted():
            return self.respond(403, b"Acesso negado", "text/plain")
        path = urlparse(self.path).path
        if path in STATIC:
            body, content_type = STATIC[path]
            return self.respond(200, body, content_type, etag=f'"{VERSION}"', compressed=STATIC_GZ[path])
        if path == "/api/version":
            with lock:
                busy = any(job.get("status") == "running" for job in jobs.values())
            answer = {"app": "image3d", "version": VERSION, "pid": os.getpid(), "busy": busy}
            return self.respond(200, json.dumps(answer).encode())
        if path == "/api/engines":
            return self.respond(200, json.dumps({"shape21": shape21_ready()}).encode())
        if path.startswith("/api/stl/"):
            return self.stl(path.rsplit("/", 1)[-1])
        if path.startswith("/vendor/"):
            relative = path.removeprefix("/vendor/")
            candidate = (THREE / relative).resolve()
            if candidate.is_relative_to(THREE.resolve()) and candidate.is_file() and candidate.suffix == ".js":
                return self.respond(200, candidate.read_bytes(), "text/javascript")
            return self.respond(404, b"Modulo nao encontrado", "text/plain")
        if path.startswith("/api/jobs/"):
            job_id = path.split("/")[-1]
            with lock:
                job = jobs.get(job_id)
            if job is None and len(job_id) == 32 and all(c in "0123456789abcdef" for c in job_id):
                folder = JOBS / job_id / "0"
                if (folder / "lowvram-result.json").is_file() and (folder / "mesh-lowvram.glb").is_file():
                    job = json.loads((folder / "lowvram-result.json").read_text(encoding="utf-8"))
                    with lock:
                        jobs[job_id] = job
                elif (folder / "mesh-sf3d.glb").is_file():
                    job = {"status": "done", "message": "Stable Fast 3D: modelo com UV, textura e materiais pronto",
                           "mesh": f"/files/{job_id}/0/mesh-sf3d.glb", "textured": True,
                           "engine": "sf3d", "preview": f"/files/{job_id}/0/input.png"}
                    with lock:
                        jobs[job_id] = job
                elif (folder / "mesh-mv.glb").is_file():
                    textured = (folder / "mesh-mv-textured.glb").is_file()
                    job = {"status": "done", "message": "Modelo com textura pronto" if textured else "Modelo multivista pronto",
                           "mesh": f"/files/{job_id}/0/{'mesh-mv-textured.glb' if textured else 'mesh-mv.glb'}",
                           "textured": textured,
                           "preview": f"/files/{job_id}/0/input.png",
                           "references": reference_urls(job_id),
                           **texture_info(folder, "mesh-mv-textured.glb")}
                    if (folder / "mesh-mv-paint.glb").is_file():
                        job["painted"] = f"/files/{job_id}/0/mesh-mv-paint.glb"
                    if (folder / "mesh-rigged.glb").is_file():
                        job["rigged"] = f"/files/{job_id}/0/mesh-rigged.glb"
                    with lock:
                        jobs[job_id] = job
                elif (folder / "mesh.glb").is_file():
                    upright_mesh(job_id)
                    textured = (folder / "mesh-single-textured.glb").is_file()
                    job = {"status": "done", "message": "Modelo com textura pronto" if textured else "Modelo pronto", "mesh": f"/files/{job_id}/0/{'mesh-single-textured.glb' if textured else 'mesh-upright-v2.glb'}", "textured": textured,
                           "preview": f"/files/{job_id}/0/input.png" if (folder / "input.png").is_file() else None}
                    with lock:
                        jobs[job_id] = job
            return self.respond(200 if job else 404, json.dumps(job or {"error": "Tarefa desconhecida"}).encode())
        if path.startswith("/files/"):
            parts = path.split("/")
            allowed = {"mesh.glb", "mesh-upright.glb", "mesh-upright-v2.glb", "mesh-mv.glb", "mesh-mv-textured.glb", "mesh-single-textured.glb", "mesh-sf3d.glb", "mesh-lowvram.glb", "mesh-rigged.glb", "mesh-mv-paint.glb", "input.png"} | {f"{view}.png" for view in ALL_VIEWS}
            if len(parts) != 5 or parts[2] not in jobs or parts[3] != "0" or parts[4] not in allowed:
                return self.respond(404, b"Arquivo nao encontrado", "text/plain")
            file_path = JOBS / parts[2] / "0" / parts[4]
            if not file_path.is_file():
                return self.respond(404, b"Arquivo nao encontrado", "text/plain")
            stat = file_path.stat()
            etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
            if self.headers.get("If-None-Match") == etag:
                return self.respond(304, b"", etag=etag)
            return self.respond(200, file_path.read_bytes(),
                                mimetypes.guess_type(file_path.name)[0] or "application/octet-stream", etag=etag)
        return self.respond(404, b"Nao encontrado", "text/plain")

    def stl(self, job_id):
        if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            return self.respond(400, b'{"error":"Tarefa invalida"}')
        try:
            height = float(parse_qs(urlparse(self.path).query).get("height", [""])[0])
            if not 10 <= height <= 1000:
                raise ValueError()
        except ValueError:
            return self.respond(400, b'{"error":"Altura deve ficar entre 10 e 1000 mm"}')
        source = shape_mesh(JOBS / job_id / "0")
        if source is None:
            return self.respond(404, b'{"error":"Malha nao encontrada"}')
        import stl_export

        body = stl_export.stl_bytes(source, height)
        self.send_response(200)
        self.send_header("Content-Type", "model/stl")
        self.send_header("Content-Disposition", f'attachment; filename="modelo-{height:g}mm.stl"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def rig(self):
        job_id = self.path.rsplit("/", 1)[-1]
        if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            return self.respond(400, b'{"error":"Tarefa invalida"}')
        folder = JOBS / job_id / "0"
        source = latest_mesh(folder)
        if not source:
            return self.respond(404, b'{"error":"Malha nao encontrada"}')
        if not find_blender() or not RIG_RUNNER.is_file():
            return self.respond(503, json.dumps({"error": "Instale o Blender (ou defina BLENDER_PATH) para criar o esqueleto."}).encode())
        with lock:
            previous = jobs.get(job_id, {})
            if previous.get("status") == "running":
                return self.respond(409, b'{"error":"Tarefa em andamento"}')
            previous = previous or {"mesh": f"/files/{job_id}/0/{source}", "textured": "textured" in source}
            jobs[job_id] = {"status": "running", "message": "Criando esqueleto e pesos no Blender..."}
        threading.Thread(target=rig_job, args=(job_id, source, previous), daemon=True).start()
        return self.respond(202, json.dumps({"id": job_id}).encode())

    def paint(self):
        job_id = self.path.rsplit("/", 1)[-1]
        if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            return self.respond(400, b'{"error":"Tarefa invalida"}')
        folder = JOBS / job_id / "0"
        if not (folder / "mesh-mv.glb").is_file() or not (folder / "front.png").is_file():
            return self.respond(404, json.dumps({"error": "A textura por IA precisa de um modelo gerado pelo turnaround."}).encode())
        if not MV_PYTHON.is_file() or not PAINT_RUNNER.is_file():
            return self.respond(503, b'{"error":"Texturizador por IA nao instalado"}')
        with lock:
            previous = jobs.get(job_id, {})
            if previous.get("status") == "running":
                return self.respond(409, b'{"error":"Tarefa em andamento"}')
            textured = (folder / "mesh-mv-textured.glb").is_file()
            previous = previous or {"mesh": f"/files/{job_id}/0/{'mesh-mv-textured.glb' if textured else 'mesh-mv.glb'}",
                                    "textured": textured}
            jobs[job_id] = {"status": "running", "message": "Gerando textura por IA (alguns minutos; na primeira vez baixa os pesos)..."}
        threading.Thread(target=paint_job, args=(job_id, previous), daemon=True).start()
        return self.respond(202, json.dumps({"id": job_id}).encode())

    def do_POST(self):
        if not self.trusted():
            return self.respond(403, b'{"error":"Acesso negado"}')
        if self.path.startswith("/api/paint/"):
            return self.paint()
        if self.path.startswith("/api/rig/"):
            return self.rig()
        if self.path.startswith("/api/texture/"):
            job_id = self.path.rsplit("/", 1)[-1]
            if len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
                return self.respond(400, b'{"error":"Tarefa invalida"}')
            folder = JOBS / job_id / "0"
            source = "mesh-mv.glb" if (folder / "mesh-mv.glb").is_file() else "mesh-upright-v2.glb"
            if not (folder / source).is_file():
                return self.respond(404, b'{"error":"Malha nao encontrada"}')
            if not TEXTURE_RUNNER.is_file() or not MV_PYTHON.is_file():
                return self.respond(503, b'{"error":"Texturizador nao instalado"}')
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size < 0 or size > MAX_MULTIVIEW_BYTES:
                    raise ValueError("Envio grande demais")
                data = json.loads(self.rfile.read(size)) if size else {}
                if not isinstance(data, dict) or set(data) - {"resolution", "references", "metallic", "roughness", "reduce_lighting",
                                                                  "normal_strength", "materials", "faces", "quads"}:
                    raise ValueError("Opções de textura inválidas")
                texture_size = data.get("resolution", 2048)
                if texture_size not in (1024, 2048):
                    raise ValueError("Resolução deve ser 1024 ou 2048")
                metallic = float(data.get("metallic", 0.0))
                roughness = float(data.get("roughness", 1.0))
                reduce_lighting = float(data.get("reduce_lighting", 0.0))
                normal_strength = float(data.get("normal_strength", 0.0))
                materials = data.get("materials", [])
                faces = data.get("faces", 0)
                if type(faces) is not int or faces not in FACE_BUDGETS:
                    raise ValueError("Tamanho de malha inválido")
                quads = data.get("quads", False)
                if type(quads) is not bool:
                    raise ValueError("Opção de quadriláteros inválida")
                if quads and not mesh_lod_ready():
                    raise ValueError("Instant Meshes não está instalado (tools/instant-meshes)")
                if not isinstance(materials, list) or len(materials) > 12 or not all(
                        isinstance(m, dict) and set(m) == {"color", "material"} and m["material"] in MATERIAL_NAMES
                        and isinstance(m["color"], str) and re.fullmatch(r"#[0-9a-fA-F]{6}", m["color"])
                        for m in materials):
                    raise ValueError("Materiais inválidos")
                if not all(0 <= value <= 1 for value in (metallic, roughness, reduce_lighting, normal_strength)):
                    raise ValueError("Metal, aspereza e redução de luz devem estar entre 0 e 1")
                references = data.get("references", {})
                if not isinstance(references, dict) or set(references) - set(MODEL_VIEWS + EXTRA_VIEWS):
                    raise ValueError("Vista de cor inválida")
                images = {}
                for view, encoded in references.items():
                    if not isinstance(encoded, str) or not encoded.startswith("data:image/") or "," not in encoded:
                        raise ValueError(f"Imagem inválida: {view}")
                    raw = base64.b64decode(encoded.split(",", 1)[1], validate=True)
                    if len(raw) > MAX_IMAGE_BYTES:
                        raise ValueError(f"{view}: imagem grande demais")
                    with Image.open(io.BytesIO(raw)) as uploaded_image:
                        if uploaded_image.format not in {"PNG", "JPEG", "WEBP"} or uploaded_image.width * uploaded_image.height > 16_000_000:
                            raise ValueError(f"Formato ou tamanho inválido: {view}")
                        images[view] = uploaded_image.convert("RGBA")
            except (ValueError, TypeError, binascii.Error, json.JSONDecodeError, OSError) as exc:
                return self.respond(400, json.dumps({"error": str(exc)}).encode())
            with lock:
                if jobs.get(job_id, {}).get("status") == "running":
                    return self.respond(409, b'{"error":"Tarefa em andamento"}')
                jobs[job_id] = {"status": "running", "message": "Aplicando cores das imagens..."}
            for view, picture in images.items():
                picture.save(folder / f"{view}.png")
                if view == "front":
                    picture.save(folder / "input.png")
            output = "mesh-mv-textured.glb" if source == "mesh-mv.glb" else "mesh-single-textured.glb"
            threading.Thread(target=recolor_job, args=(job_id, source, output, texture_size, metallic, roughness, reduce_lighting,
                                                       normal_strength, materials, faces, QUAD_BUDGET if quads else 0), daemon=True).start()
            return self.respond(202, json.dumps({"id": job_id}).encode())
        if self.path == "/api/generate-mv":
            return self.generate_multiview()
        if self.path == "/api/sheet":
            return self.sheet()
        if self.path != "/api/generate":
            return self.respond(404, b"{}")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size < 1 or size > MAX_IMAGE_BYTES:
            return self.respond(413, b'{"error":"Imagem vazia ou maior que 20 MB"}')
        mime = self.headers.get("Content-Type", "").split(";")[0]
        extensions = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
        if mime not in extensions:
            return self.respond(415, b'{"error":"Use PNG, JPG ou WebP"}')
        engine = self.headers.get("X-Engine", "triposr").lower()
        if engine == "triposr":
            return self.respond(410, json.dumps({"error": "TripoSR foi removido. Use a página principal, que escolhe o motor sozinha."}).encode())
        if engine not in {"sf3d", "hunyuan21", "trellis2"}:
            return self.respond(400, b'{"error":"Motor invalido"}')
        try:
            texture_size = int(self.headers.get("X-Texture-Resolution", "1024"))
            if texture_size not in {512, 1024, 2048}:
                raise ValueError()
        except ValueError:
            return self.respond(400, b'{"error":"Resolucao de textura invalida"}')
        remesh = self.headers.get("X-Remesh", "none")
        if remesh not in {"none", "triangle", "quad"}:
            return self.respond(400, b'{"error":"Remesh invalido"}')
        if engine in LOW_MEMORY_ENGINES:
            if not low_memory_ready(engine):
                return self.respond(503, json.dumps({"error": "Motor experimental ainda nao instalado e verificado. Consulte LOW_VRAM.md."}).encode())
        elif engine == "sf3d":
            if not SF3D_ROOT.is_dir() or not SF3D_RUNNER.is_file() or not SF3D_PYTHON.is_file() or not sf3d_dependencies_ready():
                return self.respond(503, b'{"error":"Stable Fast 3D ainda precisa das dependencias compiladas. Consulte instalar-sf3d.ps1."}')
        job_id = uuid.uuid4().hex
        folder = JOBS / job_id
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "0").mkdir()
        image_path = folder / ("source" + extensions[mime])
        image_path.write_bytes(self.rfile.read(size))
        try:
            with Image.open(image_path) as picture:
                picture.save(folder / "0" / "input.png")
        except Exception:
            return self.respond(400, b'{"error":"Imagem invalida"}')
        with lock:
            jobs[job_id] = {"status": "running", "message": "Gerando malha 3D..."}
        remove_bg = self.headers.get("X-Remove-Background", "true") == "true"
        if engine in LOW_MEMORY_ENGINES:
            threading.Thread(target=run_low_memory_job, args=(job_id, image_path, engine, texture_size, remove_bg), daemon=True).start()
        else:
            with lock:
                jobs[job_id] = {"status": "running", "message": "Stable Fast 3D gerando forma, UV e materiais...", "engine": "sf3d"}
            threading.Thread(target=run_sf3d_job, args=(job_id, image_path, texture_size, remove_bg, remesh), daemon=True).start()
        return self.respond(202, json.dumps({"id": job_id}).encode())

    def sheet(self):
        """Poses found on a turnaround sheet, each with a view name and a box from 0 to 1."""
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_MULTIVIEW_BYTES:
                raise ValueError("Envio vazio ou grande demais")
            encoded = json.loads(self.rfile.read(size)).get("image")
            if not isinstance(encoded, str) or not encoded.startswith("data:image/") or "," not in encoded:
                raise ValueError("Imagem inválida")
            raw = base64.b64decode(encoded.split(",", 1)[1], validate=True)
            if len(raw) > MAX_COMPLETE_BYTES:
                raise ValueError("Folha grande demais")
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in {"PNG", "JPEG", "WEBP"} or source.width * source.height > 48_000_000:
                    raise ValueError("Formato ou tamanho inválido")
                picture = source.convert("RGB")
        except (ValueError, TypeError, AttributeError, binascii.Error, json.JSONDecodeError, OSError) as exc:
            return self.respond(400, json.dumps({"error": str(exc)}).encode())
        import tempfile
        import sheet_views

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "folha.png"
            picture.save(path)
            views = sheet_views.analyze(path)
        return self.respond(200, json.dumps({"views": views}).encode())

    def generate_multiview(self):
        if not MV_PYTHON.is_file() or not MV_RUNNER.is_file():
            return self.respond(503, json.dumps({"error": "Motor multivista não instalado"}).encode())
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size < 1 or size > MAX_MULTIVIEW_BYTES:
            return self.respond(413, json.dumps({"error": "O envio ultrapassa o limite total de 320 MB"}).encode())
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.respond(415, json.dumps({"error": "Envie JSON"}).encode())
        try:
            data = json.loads(self.rfile.read(size))
            detail = data.pop("detail", "normal") if isinstance(data, dict) else "normal"
            if detail not in DETAIL_LEVELS:
                raise ValueError("Nível de detalhe inválido")
            shape = data.pop("shape", "auto") if isinstance(data, dict) else "auto"
            if shape not in ("auto", "mv", "21"):
                raise ValueError("Motor de forma inválido")
            symmetry = data.pop("symmetry", "off") if isinstance(data, dict) else "off"
            if symmetry not in ("off", "left", "right"):
                raise ValueError("Opção de simetria inválida")
            custom = data.pop("custom", []) if isinstance(data, dict) else []
            sheets = data.pop("sheets", []) if isinstance(data, dict) else []
            if not isinstance(sheets, list) or len(sheets) > MAX_SHEETS - 1:
                raise ValueError(f"Envie no máximo {MAX_SHEETS} folhas")
            if not isinstance(custom, list) or len(custom) > MAX_CUSTOM_PARTS:
                raise ValueError(f"Use no máximo {MAX_CUSTOM_PARTS} partes com nome próprio")
            if not isinstance(data, dict) or set(data) - set(ALL_VIEWS) or not data.get("front"):
                raise ValueError("A vista frontal é obrigatória")
            images = {}
            complete_original = None
            for view, encoded in data.items():
                if not isinstance(encoded, str) or not encoded.startswith("data:image/") or "," not in encoded:
                    raise ValueError(f"Imagem inválida: {view}")
                raw = base64.b64decode(encoded.split(",", 1)[1], validate=True)
                if len(raw) > (MAX_COMPLETE_BYTES if view == "complete" else MAX_IMAGE_BYTES):
                    raise ValueError(f"{view}: imagem grande demais")
                with Image.open(io.BytesIO(raw)) as source:
                    limit = 48_000_000 if view == "complete" else 16_000_000
                    if source.format not in {"PNG", "JPEG", "WEBP"} or source.width * source.height > limit:
                        raise ValueError(f"Formato ou tamanho inválido: {view}")
                    if view == "complete":
                        complete_original = (raw, {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[source.format])
                        picture = source.convert("RGBA")
                        picture.thumbnail((2048, 2048))
                        images[view] = picture
                    else:
                        images[view] = source.convert("RGBA")
            extra_sheets = []
            for encoded in sheets:
                if not isinstance(encoded, str) or not encoded.startswith("data:image/") or "," not in encoded:
                    raise ValueError("Folha inválida")
                raw = base64.b64decode(encoded.split(",", 1)[1], validate=True)
                if len(raw) > MAX_COMPLETE_BYTES:
                    raise ValueError("Folha grande demais")
                with Image.open(io.BytesIO(raw)) as source:
                    if source.format not in {"PNG", "JPEG", "WEBP"} or source.width * source.height > 48_000_000:
                        raise ValueError("Formato ou tamanho de folha inválido")
                    extra_sheets.append((raw, {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[source.format]))
            parts = []
            for item in custom:
                name = item.get("name") if isinstance(item, dict) else None
                if not isinstance(name, str) or not 0 < len(name.strip()) <= 40:
                    raise ValueError("Escreva o nome da parte (até 40 caracteres)")
                encoded = item.get("image")
                if not isinstance(encoded, str) or not encoded.startswith("data:image/") or "," not in encoded:
                    raise ValueError(f"Imagem inválida: {name}")
                raw = base64.b64decode(encoded.split(",", 1)[1], validate=True)
                if len(raw) > MAX_IMAGE_BYTES:
                    raise ValueError(f"{name}: imagem grande demais")
                with Image.open(io.BytesIO(raw)) as source:
                    if source.format not in {"PNG", "JPEG", "WEBP"} or source.width * source.height > 16_000_000:
                        raise ValueError(f"Formato ou tamanho inválido: {name}")
                    parts.append((name.strip(), source.convert("RGBA")))
        except (ValueError, TypeError, binascii.Error, json.JSONDecodeError, OSError) as exc:
            return self.respond(400, json.dumps({"error": str(exc)}).encode())
        if shape == "21" and not shape21_ready():
            return self.respond(503, json.dumps({"error": "Hunyuan 2.1 não está instalado neste computador"}).encode())
        job_id = uuid.uuid4().hex
        folder = JOBS / job_id / "0"
        folder.mkdir(parents=True, exist_ok=False)
        for number, (raw, extension) in enumerate(extra_sheets, 2):
            (folder / f"complete-original-{number}{extension}").write_bytes(raw)
        if complete_original:
            raw, extension = complete_original
            (folder / f"complete-original{extension}").write_bytes(raw)
        paths = {}
        for view, picture in images.items():
            path = folder / f"{view}.png"
            picture.save(path)
            paths[view] = path
        images["front"].save(folder / "input.png")
        if parts:  # the typed name never becomes a file name
            names = {}
            for number, (name, picture) in enumerate(parts, 1):
                picture.save(folder / f"parte-{number:02}.png")
                names[f"parte-{number:02}.png"] = name
            (folder / "partes.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
        with lock:
            jobs[job_id] = {"status": "running", "message": "Gerando o modelo..."}
        threading.Thread(target=run_multiview_job, args=(job_id, paths, detail, shape, symmetry), daemon=True).start()
        return self.respond(202, json.dumps({"id": job_id}).encode())


if __name__ == "__main__":
    JOBS.mkdir(exist_ok=True)
    port = int(os.environ.get("IMAGE3D_PORT", "7861"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Abra http://127.0.0.1:{port} no navegador")
    server.serve_forever()
