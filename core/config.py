"""Load config.yaml and .env once; every module reads settings from here."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.yaml"


@lru_cache(maxsize=None)
def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Return the parsed config. `.env` is loaded into os.environ as a side effect."""
    load_dotenv(ROOT / ".env")
    cfg_path = Path(path) if path else Path(os.getenv("JAILBREAKER_CONFIG", DEFAULT_CONFIG))
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Optional .env override: one judge model for the whole jury.
    jp, jm = os.getenv("JUDGE_PROVIDER"), os.getenv("JUDGE_MODEL")
    if jp and jm:
        for judge in cfg["models"]["judges"]:
            judge["provider"], judge["model"] = jp, jm
    return cfg


def data_path(*parts: str) -> Path:
    """Path inside the configured data dir (created on demand)."""
    p = ROOT / load_config()["project"]["data_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p.joinpath(*parts)
