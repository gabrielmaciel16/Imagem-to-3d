from pathlib import Path
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

import app_version

PORT = 7861


def listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def probe(port):
    """None when nothing is listening; {} for a server that does not say what it is."""
    if not listening(port):
        return None
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with direct.open(f"http://127.0.0.1:{port}/api/version", timeout=3) as response:
            answer = json.load(response)
        return answer if answer.get("app") == "image3d" else {}
    except (OSError, ValueError, AttributeError):
        return {}


def stop(port, process_id):
    os.kill(process_id, signal.SIGTERM)
    for _ in range(40):
        if not listening(port):
            return
        time.sleep(0.25)


def ensure_server(port, root, python):
    """Leave a current server running on `port`, replacing an outdated idle one."""
    running = probe(port)
    outcome = "started"
    if running is not None:
        if not running:
            return "unknown"
        if running["version"] == app_version.fingerprint(root):
            return "current"
        if running["busy"]:
            return "busy"
        stop(port, running["pid"])
        outcome = "restarted"
    subprocess.Popen([str(python), str(root / "app.py")], cwd=root,
                     env={**os.environ, "IMAGE3D_PORT": str(port)},
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(60):
        time.sleep(0.25)
        if probe(port):
            return outcome
    return "failed"


def main():
    # A one-file PyInstaller executable extracts itself to a temporary folder.
    # The application files live beside the executable, so use that directory
    # when frozen and the script directory during development.
    root = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    python = root / ".venv-mv" / "Scripts" / "python.exe"
    if not python.is_file():
        installer = root / "instalar.ps1"
        print("O ambiente Python ainda nao foi instalado neste computador.")
        if installer.is_file() and input("Instalar agora? Baixa varios GB. [s/N] ").strip().lower() == "s":
            subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(installer)], cwd=root)
        if not python.is_file():
            print("Veja README.md, secao 'Instalar em outro computador'.")
            input("Pressione Enter para fechar...")
            return 1
    outcome = ensure_server(PORT, root, python)
    if outcome == "failed":
        print("O aplicativo nao iniciou. Execute .venv-mv\\Scripts\\python.exe app.py para ver o erro.")
        input("Pressione Enter para fechar...")
        return 1
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    if outcome == "busy":
        print("Ha uma versao nova, mas o app esta gerando um modelo. Abra este programa de novo quando terminar.")
        input("Pressione Enter para fechar...")
    elif outcome == "unknown":
        print(f"A porta {PORT} esta ocupada por uma versao antiga do app ou por outro programa.")
        print("Para carregar a versao nova, reinicie o computador e abra este programa de novo.")
        input("Pressione Enter para fechar...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
