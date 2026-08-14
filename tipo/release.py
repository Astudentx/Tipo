"""Release metadata and model-resource discovery for the Tipo CLI."""

from __future__ import annotations

import os
from pathlib import Path


MODEL_FILENAMES = (
    "TiPo_fold_5_best_model.pt",
    "TiPo_fold_5_best_model.pt_scaler.pkl",
)
MODEL_DIR_ENV = "TIPO_MODEL_DIR"


def default_model_dir(cwd: Path | None = None) -> Path:
    """Return the least-surprising model directory for source and installed use."""
    configured_dir = os.environ.get(MODEL_DIR_ENV)
    if configured_dir:
        return Path(configured_dir).expanduser()

    working_dir = (cwd or Path.cwd()).resolve()
    source_result_dir = working_dir / "result"
    if (working_dir / "pyproject.toml").is_file() or source_result_dir.exists():
        return source_result_dir

    return Path.home() / ".tipo" / "models"


def resource_status(model_dir: Path) -> dict[str, bool]:
    """Report whether each mandatory inference resource is present."""
    return {name: (model_dir / name).is_file() for name in MODEL_FILENAMES}
