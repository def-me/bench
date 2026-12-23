import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SwinUNETR
from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandFlipd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    Resized,
    Spacingd,
)

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bench_utils import REPO_ROOT, init_wandb, load_work_paths, load_yaml, resolve_path  # noqa: E402
from finetune_utils import set_requires_grad  # noqa: E402
from train_utils import MRIDataset, extract_and_save_features, run_binary_finetune  # noqa: E402


def load_config(cfg_path: Path) -> dict:
    cfg = load_yaml(cfg_path)
    manifest, out_dir = load_work_paths(cfg)
    return {
        "repo": resolve_path(cfg.get("repos", {}).get("brainsegfounder", "external/BrainSegFounder")),
        "ckpt": resolve_path(cfg.get("checkpoints", {}).get("brainsegfounder", "src/checkpoints/brainsegfounder.pt")),
        "manifest": manifest,
        "out_dir": out_dir,
    }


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
    set_requires_grad(model.swin_unetr, False)

    if unfreeze == "none":
        return []
    target = model.swin_unetr.swinViT if unfreeze == "all" else model.swin_unetr.swinViT.layers4
    set_requires_grad(target, True)
    return [target]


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
        extract_and_save_features(
            dataset=MRIDataset(df, eval_tf),
            eval_module=model,
            feature_fn=model.extract_features,
            df=df,
            out_path=out_dir / "brainsegfounder_features.npz",
            device=device,
            batch_size=8,
            num_workers=args.num_workers,
            log_tag="BrainSegFounder",
        )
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

    run_binary_finetune(
        model_parts={"model": model},
        train_modules=[*unfrozen_modules, model.head],
        logits_fn=model,
        train_ds=MRIDataset(df[df["split"] == "train"], get_train_transforms()),
        val_ds=MRIDataset(df[df["split"] == "val"], eval_tf),
        test_ds=MRIDataset(df[df["split"] == "test"], eval_tf),
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        out_path=out_dir / "brainsegfounder_finetune_preds.npz",
        log_tag="BrainSegFounder",
        epoch_width=3,
        max_grad_norm=args.max_grad_norm,
    )


if __name__ == "__main__":
    main()
