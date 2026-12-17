from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser


def main():
    # A one-file PyInstaller executable extracts itself to a temporary folder.
    # The application files live beside the executable, so use that directory
    # when frozen and the script directory during development.
    root = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    python = root / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        installer = root / "instalar.ps1"
        print("O ambiente Python ainda nao foi instalado neste computador.")
        if installer.is_file() and input("Instalar agora? Baixa varios GB. [s/N] ").strip().lower() == "s":
            subprocess.run(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(installer)], cwd=root)
        if not python.is_file():
            print("Veja README.md, secao 'Instalar em outro computador'.")
            input("Pressione Enter para fechar...")
            return 1
    try:
        with socket.create_connection(("127.0.0.1", 7861), timeout=0.4):
            pass
    except OSError:
        subprocess.Popen([str(python), str(root / "app.py")], cwd=root,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(40):
            time.sleep(0.25)
            try:
                with socket.create_connection(("127.0.0.1", 7861), timeout=0.4):
                    break
            except OSError:
                continue
        else:
            print("O aplicativo nao iniciou. Execute .venv\\Scripts\\python.exe app.py para ver o erro.")
            input("Pressione Enter para fechar...")
            return 1
    webbrowser.open("http://127.0.0.1:7861")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
