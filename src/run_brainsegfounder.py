import argparse
import os
import sys
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
import wandb
from monai.networks.nets import SwinUNETR
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    CropForegroundd,
    NormalizeIntensityd,
    Resized,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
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
        "repo": resolve_path(cfg.get("repos", {}).get("brainsegfounder", "external/BrainSegFounder")),
        "ckpt": resolve_path(cfg.get("checkpoints", {}).get("brainsegfounder", "src/checkpoints/brainsegfounder.pt")),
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


class BrainSegFounderClassifier(nn.Module):
    def __init__(self, ckpt_path: Path, feature_size: int = 48, dropout: float = 0.1):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("state_dict", ckpt.get("model", ckpt))

        in_channels = 1
        for k, v in state.items():
            if "patch_embed.proj.weight" in k and v.ndim == 5:
                in_channels = v.shape[1]
                break

        self.in_channels = in_channels
        self.swin_unetr = SwinUNETR(
            img_size=(96, 96, 96),
            in_channels=in_channels,
            out_channels=14,
            feature_size=feature_size,
            use_checkpoint=False,
        )

        cleaned = {}
        for k, v in state.items():
            k_clean = k.replace("module.", "")
            if k_clean.startswith("swinViT.") or k_clean.startswith("encoder"):
                cleaned[k_clean] = v
            elif not k_clean.startswith("out."):
                cleaned[f"swinViT.{k_clean}"] = v

        missing, unexpected = self.swin_unetr.load_state_dict(cleaned, strict=False)
        swin_missing = [m for m in missing if m.startswith("swinViT.")]
        print(f"[BrainSegFounder] in_channels={in_channels} | swinViT missing={len(swin_missing)} | unexpected={len(unexpected)}")

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_size * 16, 1),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.in_channels == 2 and x.shape[1] == 1:
            x = x.repeat(1, 2, 1, 1, 1)
        hidden_states = self.swin_unetr.swinViT(x, self.swin_unetr.normalize)
        return F.adaptive_avg_pool3d(hidden_states[-1], 1).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x)).squeeze(-1)


def configure_trainable(model: BrainSegFounderClassifier, unfreeze: str) -> list[nn.Module]:
    for p in model.swin_unetr.parameters():
        p.requires_grad = False

    if unfreeze == "none":
        return []
    target = model.swin_unetr.swinViT if unfreeze == "all" else model.swin_unetr.swinViT.layers4
    for p in target.parameters():
        p.requires_grad = True
    return [target]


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
        Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        CropForegroundd(keys=["image"], source_key="image"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        Resized(keys=["image"], spatial_size=(96, 96, 96), mode="trilinear"),
        EnsureTyped(keys=["image"]),
    ])


def get_train_transforms():
    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RAS"),
        Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        CropForegroundd(keys=["image"], source_key="image"),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        Resized(keys=["image"], spatial_size=(96, 96, 96), mode="trilinear"),
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image"], prob=0.5, spatial_axis=2),
        RandRotate90d(keys=["image"], prob=0.5, max_k=3),
        RandScaleIntensityd(keys=["image"], factors=0.1, prob=0.5),
        RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.5),
        EnsureTyped(keys=["image"]),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--mode", choices=["extract", "finetune"], default="extract")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--unfreeze",
        choices=["none", "layers4", "all"],
        default="layers4",
        help="SwinViT scope to unfreeze for classification fine-tuning",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg["repo"].exists() and str(cfg["repo"]) not in sys.path:
        sys.path.insert(0, str(cfg["repo"]))

    manifest = args.manifest or cfg["manifest"]
    ckpt = args.ckpt or cfg["ckpt"]
    out_dir = args.out_dir or cfg["out_dir"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(manifest)
    eval_tf = get_eval_transforms()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = BrainSegFounderClassifier(ckpt, dropout=args.dropout).to(device)

    if args.mode == "extract":
        loader = DataLoader(MRIDataset(df, eval_tf), batch_size=8, shuffle=False, num_workers=args.num_workers)
        model.eval()
        feats = []
        with torch.no_grad():
            for imgs, _ in loader:
                feats.append(model.extract_features(imgs.to(device)).cpu().numpy())
        X = np.concatenate(feats, axis=0)
        np.savez(
            out_dir / "brainsegfounder_features.npz",
            X=X,
            y=df["label"].to_numpy(),
            split=df["split"].to_numpy(),
            site=df["SITE_ID"].to_numpy(),
            sub_id=df["SUB_ID"].to_numpy(),
        )
        print(f"[BrainSegFounder] Saved features {X.shape}")
        return

    init_wandb(args.config, run_name=f"brainsegfounder-finetune-{args.unfreeze}", args=args)

    unfrozen_modules = configure_trainable(model, args.unfreeze)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    n_enc = sum(p.numel() for p in model.swin_unetr.swinViT.parameters() if p.requires_grad)
    n_enc_all = sum(p.numel() for p in model.swin_unetr.swinViT.parameters())
    n_head = sum(p.numel() for p in model.head.parameters())
    print(f"[BrainSegFounder] unfreeze={args.unfreeze} | swinViT trainable: {n_enc:,}/{n_enc_all:,} | head: {n_head:,}")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(args.warmup_epochs, max(1, args.epochs - 1))
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - warmup_epochs))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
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
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, args.epochs + 1):
        model.eval()
        for mod in unfrozen_modules:
            mod.train()
        model.head.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(labels)

        scheduler.step()
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_probs, val_y = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    probs = torch.sigmoid(model(imgs))
                val_probs.extend(probs.float().cpu().numpy())
                val_y.extend(labels.numpy())

        auc = roc_auc_score(val_y, val_probs)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:03d}/{args.epochs} | LR: {current_lr:.2e} | Train Loss: {train_loss:.4f} | Val AUROC: {auc:.4f}")
        wandb.log({"epoch": epoch, "lr": current_lr, "train/loss": train_loss, "val/auroc": auc})

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    test_probs, test_y = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                probs = torch.sigmoid(model(imgs))
            test_probs.extend(probs.float().cpu().numpy())
            test_y.extend(labels.numpy())

    test_auc = roc_auc_score(test_y, test_probs)
    print(f"[BrainSegFounder] Best Val AUROC: {best_auc:.4f} | Test AUROC: {test_auc:.4f}")
    wandb.log({"val/best_auroc": best_auc, "test/auroc": test_auc})
    wandb.finish()

    np.savez(out_dir / "brainsegfounder_finetune_preds.npz", y_true=np.array(test_y), y_prob=np.array(test_probs))


if __name__ == "__main__":
    main()
