import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandAdjustContrastd,
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    Resized,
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
        "repo": resolve_path(cfg.get("repos", {}).get("brainiac", "external/BrainIAC")),
        "ckpt": resolve_path(cfg.get("checkpoints", {}).get("brainiac", "src/checkpoints/BrainIAC.ckpt")),
        "manifest": manifest,
        "out_dir": out_dir,
    }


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
    set_requires_grad(backbone, False)

    if unfreeze_blocks == 0:
        return []
    if unfreeze_blocks < 0:
        set_requires_grad(backbone, True)
        return [backbone]

    vit = backbone.backbone if hasattr(backbone, "backbone") else backbone
    if not hasattr(vit, "blocks") or not hasattr(vit, "norm"):
        children = [n for n, _ in backbone.named_children()]
        raise RuntimeError(f"Expected ViT with .blocks and .norm, found children: {children}")

    targets = list(vit.blocks[-unfreeze_blocks:]) + [vit.norm]
    for mod in targets:
        set_requires_grad(mod, True)
    return targets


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
        extract_and_save_features(
            dataset=MRIDataset(df, eval_tf),
            eval_module=backbone,
            feature_fn=lambda x: extract_token(backbone, x),
            df=df,
            out_path=out_dir / "brainiac_features.npz",
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            log_tag="BrainIAC",
        )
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

    run_binary_finetune(
        model_parts={"backbone": backbone, "head": head},
        train_modules=[*unfrozen_modules, head],
        logits_fn=lambda imgs: head(extract_token(backbone, imgs)).squeeze(-1),
        train_ds=MRIDataset(df[df["split"] == "train"], get_train_transforms()),
        val_ds=MRIDataset(df[df["split"] == "val"], eval_tf),
        test_ds=MRIDataset(df[df["split"] == "test"], eval_tf),
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        out_path=out_dir / "brainiac_finetune_preds.npz",
        log_tag="BrainIAC",
        epoch_width=3,
    )


if __name__ == "__main__":
    main()
