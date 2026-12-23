import argparse
import os
import sys
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
import wandb
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Resized,
    NormalizeIntensityd,
    RandAffined,
    RandFlipd,
    RandGaussianSmoothd,
    RandGaussianNoised,
    RandAdjustContrastd,
    EnsureTyped,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(cfg_path: Path) -> dict:
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    work_dir = Path(cfg["work_dir"])
    return {
        "repo": resolve_path(cfg.get("repos", {}).get("brainiac", "external/BrainIAC")),
        "ckpt": resolve_path(cfg.get("checkpoints", {}).get("brainiac", "src/checkpoints/BrainIAC.ckpt")),
        "manifest": work_dir / "manifest.csv",
        "out_dir": work_dir / "results",
    }


def init_wandb(cfg_path: Path, run_name: str, args: argparse.Namespace):
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    wb = cfg.get("wandb", {})
    if wb.get("base_url"):
        os.environ.setdefault("WANDB_BASE_URL", wb["base_url"])
    run_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    return wandb.init(
        entity=wb.get("entity"),
        project=wb.get("project", "abide2-benchmark"),
        name=run_name,
        config=run_cfg,
        mode="online" if wb.get("enabled", True) else "disabled",
    )


def build_brainiac_backbone(repo_dir: Path, ckpt_path: Path, device: torch.device) -> nn.Module:
    src_dir = repo_dir / "src"
    if src_dir.exists() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from model import ViTBackboneNet

    backbone = ViTBackboneNet(simclr_ckpt_path=str(ckpt_path))
    print(f"[BrainIAC] Loaded ViTBackboneNet from {ckpt_path}")
    return backbone.to(device)


def extract_token(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = backbone(x)
    if isinstance(out, tuple):
        out = out[0]
    return out[:, 0] if out.ndim == 3 else out


def configure_trainable(backbone: nn.Module, unfreeze_blocks: int) -> list[nn.Module]:
    for p in backbone.parameters():
        p.requires_grad = False

    if unfreeze_blocks == 0:
        return []
    if unfreeze_blocks < 0:
        for p in backbone.parameters():
            p.requires_grad = True
        return [backbone]

    vit = backbone.backbone if hasattr(backbone, "backbone") else backbone
    if not hasattr(vit, "blocks") or not hasattr(vit, "norm"):
        children = [n for n, _ in backbone.named_children()]
        raise RuntimeError(f"Expected ViT with .blocks and .norm, found children: {children}")

    targets = list(vit.blocks[-unfreeze_blocks:]) + [vit.norm]
    for mod in targets:
        for p in mod.parameters():
            p.requires_grad = True
    return targets


class MRIDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.records = [
            {"image": row["mni_brain_path"], "label": int(row["label"])}
            for _, row in df.iterrows()
        ]
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        item = self.transform(self.records[idx])
        return item["image"], torch.tensor(item["label"], dtype=torch.float32)


def get_eval_transforms():
    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Resized(keys=["image"], spatial_size=(96, 96, 96), mode="trilinear"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        EnsureTyped(keys=["image"]),
    ])


def get_train_transforms():
    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Resized(keys=["image"], spatial_size=(96, 96, 96), mode="trilinear"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        RandAffined(
            keys=["image"],
            prob=0.5,
            rotate_range=(0.1, 0.1, 0.1),
            scale_range=(0.1, 0.1, 0.1),
            translate_range=(5, 5, 5),
            mode="bilinear",
            padding_mode="zeros",
        ),
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
        RandGaussianSmoothd(keys=["image"], prob=0.2, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),
        RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.1),
        RandAdjustContrastd(keys=["image"], prob=0.2, gamma=(0.7, 1.5)),
        EnsureTyped(keys=["image"]),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--mode", choices=["extract", "finetune"], default="extract")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--t0", type=int, default=50)
    parser.add_argument("--t_mult", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--freeze", action="store_true", help="Freeze ViT backbone (native linear probe)")
    parser.add_argument(
        "--unfreeze_blocks",
        type=int,
        default=2,
        help="Last N ViT blocks + final norm to unfreeze (0=linear probe, -1=full)",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = args.manifest or cfg["manifest"]
    ckpt = args.ckpt or cfg["ckpt"]
    out_dir = args.out_dir or cfg["out_dir"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(manifest)
    eval_tf = get_eval_transforms()
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone = build_brainiac_backbone(cfg["repo"], ckpt, device)

    if args.mode == "extract":
        loader = DataLoader(MRIDataset(df, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        backbone.eval()
        feats = []
        with torch.no_grad():
            for imgs, _ in loader:
                feats.append(extract_token(backbone, imgs.to(device)).cpu().numpy())
        X = np.concatenate(feats, axis=0)
        np.savez(
            out_dir / "brainiac_features.npz",
            X=X,
            y=df["label"].to_numpy(),
            split=df["split"].to_numpy(),
            site=df["SITE_ID"].to_numpy(),
            sub_id=df["SUB_ID"].to_numpy(),
        )
        print(f"[BrainIAC] Saved features {X.shape}")
        return

    unfreeze_blocks = 0 if args.freeze else args.unfreeze_blocks
    if unfreeze_blocks == 0:
        run_name = "brainiac-linear-probe"
    elif unfreeze_blocks < 0:
        run_name = "brainiac-finetune-full"
    else:
        run_name = f"brainiac-finetune-b{unfreeze_blocks}"
    init_wandb(args.config, run_name=run_name, args=args)

    unfrozen_modules = configure_trainable(backbone, unfreeze_blocks)

    head = nn.Sequential(
        nn.Dropout(args.dropout),
        nn.Linear(768, 1),
    ).to(device)

    n_bb = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in backbone.parameters())
    n_head = sum(p.numel() for p in head.parameters())
    print(f"[BrainIAC] unfreeze_blocks={unfreeze_blocks} | backbone trainable: {n_bb:,}/{n_all:,} | head: {n_head:,}")

    trainable_params = [p for p in [*backbone.parameters(), *head.parameters()] if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=args.t0, T_mult=args.t_mult)
    criterion = nn.BCEWithLogitsLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_loader = DataLoader(
        MRIDataset(df[df["split"] == "train"], get_train_transforms()),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(MRIDataset(df[df["split"] == "val"], eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(MRIDataset(df[df["split"] == "test"], eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    best_auc = -1.0
    best_state = {
        "backbone": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
        "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
    }

    for epoch in range(1, args.epochs + 1):
        backbone.eval()
        for mod in unfrozen_modules:
            mod.train()
        head.train()
        train_loss = 0.0

        for imgs, labels in train_loader:
            optimizer.zero_grad()
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = head(extract_token(backbone, imgs)).squeeze(-1)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(labels)

        scheduler.step()
        train_loss /= len(train_loader.dataset)

        backbone.eval()
        head.eval()
        val_probs, val_y = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    probs = torch.sigmoid(head(extract_token(backbone, imgs)).squeeze(-1))
                val_probs.extend(probs.float().cpu().numpy())
                val_y.extend(labels.numpy())

        auc = roc_auc_score(val_y, val_probs)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d}/{args.epochs} | LR: {current_lr:.2e} | Train Loss: {train_loss:.4f} | Val AUROC: {auc:.4f}")
        wandb.log({"epoch": epoch, "lr": current_lr, "train/loss": train_loss, "val/auroc": auc})

        if auc > best_auc:
            best_auc = auc
            best_state = {
                "backbone": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            }

    backbone.load_state_dict(best_state["backbone"])
    head.load_state_dict(best_state["head"])
    backbone.eval()
    head.eval()
    test_probs, test_y = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                probs = torch.sigmoid(head(extract_token(backbone, imgs)).squeeze(-1))
            test_probs.extend(probs.float().cpu().numpy())
            test_y.extend(labels.numpy())

    test_auc = roc_auc_score(test_y, test_probs)
    print(f"[BrainIAC] Best Val AUROC: {best_auc:.4f} | Test AUROC: {test_auc:.4f}")
    wandb.log({"val/best_auroc": best_auc, "test/auroc": test_auc})
    wandb.finish()

    np.savez(out_dir / "brainiac_finetune_preds.npz", y_true=np.array(test_y), y_prob=np.array(test_probs))


if __name__ == "__main__":
    main()
