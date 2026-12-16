from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser


def main():
    root = Path(__file__).resolve().parent
    python = root / ".venv" / "Scripts" / "python.exe"
    if not python.is_file():
        print("Python nao encontrado. Instale as dependencias descritas em README.md.")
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
