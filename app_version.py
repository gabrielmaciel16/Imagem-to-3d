"""Fingerprint of the app's files, to tell an outdated running server apart."""

import hashlib
from pathlib import Path


def fingerprint(root):
    root = Path(root)
    files = [*root.glob("*.py"), *root.glob("paint_compat/*.py"), root / "index.html", root / "viewer.js"]
    digest = hashlib.sha256()
    for path in sorted(files):
        if path.is_file():
            digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()[:16]
