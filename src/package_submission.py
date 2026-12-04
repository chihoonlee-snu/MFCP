#!/usr/bin/env python3
"""Create an anonymous submission ZIP with POSIX internal paths."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT.parent / f"{ROOT.name}_final.zip"
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints", "results", "KuaiRec"}
EXCLUDED_NAMES = {".DS_Store", "Thumbs.db", "gurobi.lic", "kuairec_health_cache.npz"}


def is_excluded(path: Path) -> bool:
    """Return whether a file is generated data, cache, or private metadata."""
    relative = path.relative_to(ROOT)
    return (
        any(part in EXCLUDED_PARTS for part in relative.parts)
        or path.name in EXCLUDED_NAMES
        or path.suffix == ".pyc"
    )


def validate_archive(archive_path: Path) -> int:
    """Reject unsafe, duplicate, non-POSIX, or unreadable archive entries."""
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        if archive.testzip() is not None:
            raise RuntimeError("ZIP CRC check failed")
    if not names or any(not name.startswith(f"{ROOT.name}/") for name in names):
        raise RuntimeError("ZIP must contain exactly one top-level submission directory")
    if any("\\" in name or name.startswith("/") or ".." in name.split("/") for name in names):
        raise RuntimeError("ZIP contains an unsafe or non-POSIX entry name")
    if len(names) != len(set(names)):
        raise RuntimeError("ZIP contains duplicate entry names")
    return len(names)


def main() -> None:
    paths = sorted(path for path in ROOT.rglob("*") if path.is_file() and not is_excluded(path))
    symlinks = [path for path in ROOT.rglob("*") if path.is_symlink() and not is_excluded(path)]
    if symlinks:
        raise RuntimeError(f"Submission package contains symlink(s): {symlinks!r}")
    with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, arcname=path.relative_to(ROOT.parent).as_posix())
    entry_count = validate_archive(ARCHIVE)
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    print(f"Created {ARCHIVE.name} ({entry_count} files)")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
