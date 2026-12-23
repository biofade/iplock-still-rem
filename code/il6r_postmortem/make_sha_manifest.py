# -*- coding: utf-8 -*-
"""Create MANIFEST_SHA256.txt for all scripts, results, optional_gpu files and report."""
import hashlib
from pathlib import Path

ROOT = Path(r"D:\dsh\downloads\paper3_supplement_experiments\exp5_il6r_postmortem")
out = ROOT / "MANIFEST_SHA256.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


files = []
for p in ROOT.rglob("*"):
    if not p.is_file():
        continue
    rel = p.relative_to(ROOT)
    if p.name == "MANIFEST_SHA256.txt":
        continue
    if "__pycache__" in rel.parts or p.suffix.lower() in (".pyc", ".pyo"):
        continue
    files.append(p)
files.sort(key=lambda p: str(p.relative_to(ROOT)).lower())
lines = [f"{sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in files]
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", out, "files", len(lines))
