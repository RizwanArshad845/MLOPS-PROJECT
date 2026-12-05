"""Build the Phase 2 submission zip: code, configs, docs and report, without data, weights or secrets.

    python scripts/make_zip.py            # -> 23L-0681_23L-0683_Phase2.zip in the repo root

Large/derived artifacts (data/, models/, mlruns/) are tracked by DVC on DagsHub and restored with `dvc pull`.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "23L-0681_23L-0683_Phase2"
EXCLUDE_DIRS = {".git", "venv", ".venv", "env", "__pycache__", ".pytest_cache", ".ruff_cache", "data", "models",
                "mlruns", "logs", "node_modules", ".idea", ".vscode", ".claude"}
EXCLUDE_PATHS = {".dvc/cache", ".dvc/tmp", "reports/drift"}
EXCLUDE_FILES = {".env", ".dvc/config.local"}          # credentials
EXCLUDE_SUFFIXES = {".zip", ".pyc", ".pt", ".bin", ".safetensors", ".ckpt", ".parquet"}


def included(rel: Path) -> bool:
    posix = rel.as_posix()
    if any(part in EXCLUDE_DIRS for part in rel.parts) or posix in EXCLUDE_FILES:
        return False
    if any(posix == p or posix.startswith(p + "/") for p in EXCLUDE_PATHS):
        return False
    return rel.suffix not in EXCLUDE_SUFFIXES


def main() -> None:
    out = ROOT / f"{NAME}.zip"
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p.relative_to(ROOT)))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path(NAME) / p.relative_to(ROOT))
    print(f"{out.name}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
