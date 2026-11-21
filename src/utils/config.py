"""Small configuration helpers: YAML loading and dataclass conversion."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def dataclass_from_dict(cls, data: dict[str, Any]):
    """Instantiate a (flat) dataclass from a dict, ignoring unknown keys."""
    if not is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")
    valid = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in data.items() if k in valid}
    return cls(**kwargs)


def resolve_path(p: str | Path) -> Path:
    return Path(p).expanduser()
