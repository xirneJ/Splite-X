"""Resolve all data/output paths against the project root.

Every dataset, checkpoint, run directory, sample grid, FID statistic and model
cache produced by this repository must live under the project root, no matter
which working directory the entry point was launched from.  Relative paths in
configs and CLI options are therefore resolved against :data:`PROJECT_ROOT`
(the directory that contains the entry points), not against ``os.getcwd()``.
Absolute paths are kept untouched so the user can still point at data that
really lives elsewhere.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_ROOT = PROJECT_ROOT / ".cache"


def resolve_project_path(value) -> Path:
    """Resolve ``value`` against the project root when it is relative."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def ensure_project_caches() -> Path:
    """Point third-party caches (torch hub / HF / XDG) at ``<root>/.cache``.

    ``pytorch-fid`` downloads the Inception weights through ``torch.hub``,
    which would otherwise write to ``~/.cache/torch``.  This keeps every
    downloaded artifact inside the project directory.
    """
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))
    os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
    return CACHE_ROOT
