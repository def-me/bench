"""Shared config loading, path resolution, and W&B setup utilities."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_yaml(cfg_path: Path) -> dict:
    return yaml.safe_load(cfg_path.read_text()) or {}


def load_work_paths(cfg: dict) -> tuple[Path, Path]:
    work_dir = Path(cfg["work_dir"])
    return work_dir / "manifest.csv", work_dir / "results"


def init_wandb(
    cfg_or_path: dict | Path,
    run_name: str,
    args: argparse.Namespace | None = None,
):
    import wandb

    cfg = load_yaml(cfg_or_path) if isinstance(cfg_or_path, Path) else cfg_or_path
    wb = cfg.get("wandb", {})
    if wb.get("base_url"):
        os.environ.setdefault("WANDB_BASE_URL", wb["base_url"])
    kwargs: dict = {
        "entity": wb.get("entity"),
        "project": wb.get("project", "abide2-benchmark"),
        "name": run_name,
        "mode": "online" if wb.get("enabled", True) else "disabled",
    }
    if args is not None:
        kwargs["config"] = {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        }
    return wandb.init(**kwargs)
