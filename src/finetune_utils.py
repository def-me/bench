"""Shared helpers for frozen/partial/full fine-tuning, AdamW param groups, and startup logs."""

from __future__ import annotations

import torch
import torch.nn as nn


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    """Recursively set requires_grad on all parameters of a module."""
    for p in module.parameters():
        p.requires_grad = flag


def keep_modules_eval(modules: list[nn.Module]) -> None:
    """Force frozen modules (e.g., BatchNorm3d, Dropout, DropPath) into eval() mode."""
    for mod in modules:
        mod.eval()


def build_adamw_param_groups(
    group_specs: list[tuple[str, nn.Module | list[nn.Parameter], float]],
    weight_decay: float,
) -> tuple[list[dict], list[tuple[str, float, int]]]:
    """Build AdamW param groups from requires_grad=True params, splitting decay vs no-decay."""
    param_groups: list[dict] = []
    summary: list[tuple[str, float, int]] = []
    seen_ids: set[int] = set()

    for label, source, lr in group_specs:
        named = (
            list(source.named_parameters())
            if isinstance(source, nn.Module)
            else [(f"param_{i}", p) for i, p in enumerate(source)]
        )
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []

        for name, p in named:
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            if p.ndim <= 1 or name.endswith(".bias"):
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        total_in_group = sum(p.numel() for p in decay_params) + sum(p.numel() for p in no_decay_params)
        if total_in_group == 0:
            continue

        if decay_params:
            param_groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})
        summary.append((label, lr, total_in_group))

    return param_groups, summary


def log_finetune_setup(
    tag: str,
    finetune_mode: str,
    models_to_inspect: list[tuple[str, nn.Module]],
    group_summary: list[tuple[str, float, int]],
    frozen_modules: list[nn.Module],
) -> None:
    """Print parameter counts, unfrozen groups with LRs, and frozen norm eval-mode check."""
    total_params = sum(p.numel() for _, m in models_to_inspect for p in m.parameters())
    trainable_params = sum(
        p.numel() for _, m in models_to_inspect for p in m.parameters() if p.requires_grad
    )
    pct = 100.0 * trainable_params / max(1, total_params)

    print(
        f"[{tag}] mode={finetune_mode} | total_params={total_params:,} | "
        f"trainable_params={trainable_params:,} ({pct:.2f}%)"
    )
    for label, lr, count in group_summary:
        print(f"[{tag}]   trainable group '{label}': {count:,} params @ lr={lr:.2e}")

    norm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.GroupNorm)
    frozen_norms = []
    for fm in frozen_modules:
        for mod in fm.modules():
            if isinstance(mod, norm_types):
                frozen_norms.append(mod)

    keep_modules_eval(frozen_modules)
    all_eval = all(not m.training for m in frozen_norms)
    print(
        f"[{tag}]   frozen norm modules={len(frozen_norms)} | all_in_eval_mode={all_eval}"
    )
