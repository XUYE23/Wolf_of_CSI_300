"""Configuration helpers."""

from pathlib import Path
from typing import Any

try:
    import yaml
except Exception:  # pragma: no cover - optional in minimal environments
    yaml = None


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, returning an empty dict for empty files."""
    if yaml is None:
        raise RuntimeError("pyyaml is required to load YAML configuration")
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
