"""Shared dataset, feature extraction, and binary fine-tuning helpers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from finetune_utils import keep_modules_eval


class MRIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.records = [
            {"image": row["mni_brain_path"], "label": int(row["label"])}
            for _, row in df.iterrows()
        ]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        item = self.transform(self.records[idx])
        return item["image"], torch.tensor(item["label"], dtype=torch.float32)


def extract_and_save_features(
    dataset: Dataset,
    eval_module: nn.Module,
    feature_fn: Callable[[torch.Tensor], torch.Tensor],
    df: pd.DataFrame,
    out_path: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    log_tag: str,
) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    eval_module.eval()
    feats = []
    with torch.no_grad():
        for imgs, _ in loader:
            feats.append(feature_fn(imgs.to(device)).cpu().numpy())
    X = np.concatenate(feats, axis=0)
    np.savez(
        out_path,
        X=X,
        y=df["label"].to_numpy(),
        split=df["split"].to_numpy(),
        site=df["SITE_ID"].to_numpy(),
        sub_id=df["SUB_ID"].to_numpy(),
    )
    print(f"[{log_tag}] Saved features {X.shape}")
    return X


def _snapshot_state(model_parts: dict[str, nn.Module]) -> dict[str, dict[str, torch.Tensor]]:
    return {
        name: {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        for name, mod in model_parts.items()
    }


def _predict_probs(
    loader: DataLoader,
    model_parts: list[nn.Module],
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    use_amp: bool,
) -> tuple[list[float], list[float]]:
    keep_modules_eval(model_parts)
    probs_list: list[float] = []
    y_list: list[float] = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                probs = torch.sigmoid(logits_fn(imgs))
            probs_list.extend(probs.float().cpu().numpy())
            y_list.extend(labels.numpy())
    return probs_list, y_list


def run_binary_finetune(
    model_parts: dict[str, nn.Module],
    train_modules: list[nn.Module],
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epochs: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    out_path: Path,
    log_tag: str,
    epoch_width: int = 3,
    max_grad_norm: float | None = None,
) -> tuple[float, float]:
    import wandb

    criterion = nn.BCEWithLogitsLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    parts_list = list(model_parts.values())
    best_auc = -1.0
    best_state = _snapshot_state(model_parts)

    for epoch in range(1, epochs + 1):
        keep_modules_eval(parts_list)
        for mod in train_modules:
            mod.train()

        train_loss = 0.0
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(logits_fn(imgs), labels)
            scaler.scale(loss).backward()
            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                params = [p for group in optimizer.param_groups for p in group["params"]]
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(labels)

        scheduler.step()
        train_loss /= len(train_loader.dataset)

        val_probs, val_y = _predict_probs(val_loader, parts_list, logits_fn, device, use_amp)
        auc = roc_auc_score(val_y, val_probs)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:0{epoch_width}d}/{epochs} | LR: {current_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} | Val AUROC: {auc:.4f}"
        )
        wandb.log({"epoch": epoch, "lr": current_lr, "train/loss": train_loss, "val/auroc": auc})

        if auc > best_auc:
            best_auc = auc
            best_state = _snapshot_state(model_parts)

    for name, mod in model_parts.items():
        mod.load_state_dict(best_state[name])

    test_probs, test_y = _predict_probs(test_loader, parts_list, logits_fn, device, use_amp)
    test_auc = roc_auc_score(test_y, test_probs)
    print(f"[{log_tag}] Best Val AUROC: {best_auc:.4f} | Test AUROC: {test_auc:.4f}")
    wandb.log({"val/best_auroc": best_auc, "test/auroc": test_auc})
    wandb.finish()

    np.savez(out_path, y_true=np.array(test_y), y_prob=np.array(test_probs))
    return best_auc, test_auc
