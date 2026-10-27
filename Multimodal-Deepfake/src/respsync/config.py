"""Configuration loader using PyYAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load configuration from a YAML file.

    Loads ``.env`` via python-dotenv. Resolves every entry under ``paths``
    to an absolute :class:`pathlib.Path` relative to ``paths.root``. If the
    environment variable ``RESPSYNC_ROOT`` is set, it overrides ``paths.root``.

    Parameters
    ----------
    path : str | Path
        Path to the YAML configuration file (defaults to ``"config.yaml"``).

    Returns
    -------
    dict[str, Any]
        Configuration dictionary with resolved absolute paths.
    """
    load_dotenv(override=False)

    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path

    with open(config_path, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    if "paths" in cfg and isinstance(cfg["paths"], dict):
        env_root = os.environ.get("RESPSYNC_ROOT")
        raw_root = env_root if env_root else cfg["paths"].get("root", ".")
        root_path = Path(raw_root)
        if not root_path.is_absolute():
            root_path = (config_path.parent / root_path).resolve()
        else:
            root_path = root_path.resolve()

        cfg["paths"]["root"] = root_path

        for key, val in list(cfg["paths"].items()):
            if key == "root":
                continue
            p = Path(val)
            if not p.is_absolute():
                cfg["paths"][key] = (root_path / p).resolve()
            else:
                cfg["paths"][key] = p.resolve()

    return cfg
