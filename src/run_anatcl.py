import argparse
import os
import sys
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score
import wandb

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from checkpoints.anatcl_weights import get_anatcl_weights  # noqa: E402


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(cfg_path: Path) -> dict:
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    work_dir = Path(cfg["work_dir"])
    return {
        "ckpt_dir": resolve_path(cfg.get("checkpoints", {}).get("dir", "src/checkpoints")),
        "manifest": work_dir / "manifest.csv",
        "out_dir": work_dir / "results",
    }


def init_wandb(cfg_path: Path, run_name: str, args: argparse.Namespace):
    for mod in list(sys.modules.values()):
        if not isinstance(getattr(mod, "__file__", None), (str, bytes, type(None))):
            try:
                mod.__file__ = None
            except Exception:
                pass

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


def configure_trainable(backbone: nn.Module, unfreeze: str) -> list[nn.Module]:
    for p in backbone.parameters():
        p.requires_grad = False

    if unfreeze == "none":
        return []
    if unfreeze == "all":
        for p in backbone.parameters():
            p.requires_grad = True
        return [backbone]

    matched = [
        mod for name, mod in backbone.named_modules()
        if name == unfreeze or name.endswith(f".{unfreeze}")
    ]
    if not matched:
        candidates = [n for n, _ in backbone.named_modules() if "layer4" in n][:10]
        raise RuntimeError(
            f"No module matched --unfreeze={unfreeze!r}. layer4 candidates: {candidates}"
        )
    for mod in matched:
        for p in mod.parameters():
            p.requires_grad = True
    return matched


class AnatCLDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.paths = df["anatcl_path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transforms.Compose([
            transforms.Lambda(lambda x: torch.from_numpy(x.copy()).float()),
            transforms.Normalize(mean=0.0, std=1.0),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        vol = nib.load(self.paths[idx]).get_fdata().astype(np.float32)
        vmin, vmax = vol.min(), vol.max()
        if vmax > vmin:
            vol = (vol - vmin) / (vmax - vmin)
        if vol.ndim == 3:
            vol = vol[None, ...]
        return self.transform(vol), torch.tensor(self.labels[idx], dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--ckpt_dir", type=Path, default=None)
    parser.add_argument("--descriptor", choices=["global", "local"], default="local")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--mode", choices=["extract", "finetune"], default="extract")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-5)
    parser.add_argument("--step_size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--unfreeze",
        choices=["none", "layer4.1", "layer4", "all"],
        default="layer4.1",
        help="Backbone scope to unfreeze for fine-tuning",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = args.manifest or cfg["manifest"]
    ckpt_dir = args.ckpt_dir or cfg["ckpt_dir"]
    out_dir = args.out_dir or cfg["out_dir"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"anatcl_{args.descriptor}_f{args.fold}"
    if args.mode == "finetune":
        init_wandb(args.config, run_name=f"{tag}-finetune-{args.unfreeze}", args=args)

    backbone, _ = get_anatcl_weights(
        descriptor=args.descriptor,
        fold=args.fold,
        ckpt_dir=ckpt_dir,
        device=str(device),
    )

    if args.mode == "extract":
        loader = DataLoader(AnatCLDataset(df), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        backbone.eval()
        feats = []
        with torch.no_grad():
            for imgs, _ in loader:
                feats.append(backbone(imgs.to(device)).cpu().numpy())
        X = np.concatenate(feats, axis=0)
        np.savez(
            out_dir / f"{tag}_features.npz",
            X=X,
            y=df["label"].to_numpy(),
            split=df["split"].to_numpy(),
            site=df["SITE_ID"].to_numpy(),
            sub_id=df["SUB_ID"].to_numpy(),
        )
        print(f"[{tag}] Saved features {X.shape}")
        return

    backbone.eval()
    with torch.no_grad():
        feat_dim = backbone(torch.zeros(1, 1, 121, 128, 121, device=device)).shape[-1]

    unfrozen_modules = configure_trainable(backbone, args.unfreeze)
    trainable_backbone = [p for p in backbone.parameters() if p.requires_grad]

    head = nn.Sequential(
        nn.Linear(feat_dim, args.hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(args.dropout),
        nn.Linear(args.hidden_dim, 1),
    ).to(device)

    n_bb = sum(p.numel() for p in trainable_backbone)
    n_all = sum(p.numel() for p in backbone.parameters())
    n_head = sum(p.numel() for p in head.parameters())
    print(f"[{tag}] unfreeze={args.unfreeze} | backbone trainable: {n_bb:,}/{n_all:,} | head: {n_head:,}")

    optimizer = torch.optim.Adam(
        [*trainable_backbone, *head.parameters()],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    criterion = nn.BCEWithLogitsLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_loader = DataLoader(AnatCLDataset(df[df["split"] == "train"]), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(AnatCLDataset(df[df["split"] == "val"]), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(AnatCLDataset(df[df["split"] == "test"]), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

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
                logits = head(backbone(imgs)).squeeze(-1)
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
                    probs = torch.sigmoid(head(backbone(imgs)).squeeze(-1))
                val_probs.extend(probs.float().cpu().numpy())
                val_y.extend(labels.numpy())

        auc = roc_auc_score(val_y, val_probs)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:02d}/{args.epochs} | LR: {current_lr:.2e} | Train Loss: {train_loss:.4f} | Val AUROC: {auc:.4f}")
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
                probs = torch.sigmoid(head(backbone(imgs)).squeeze(-1))
            test_probs.extend(probs.float().cpu().numpy())
            test_y.extend(labels.numpy())

    test_auc = roc_auc_score(test_y, test_probs)
    print(f"[{tag}] Best Val AUROC: {best_auc:.4f} | Test AUROC: {test_auc:.4f}")
    wandb.log({"val/best_auroc": best_auc, "test/auroc": test_auc})
    wandb.finish()

    np.savez(out_dir / f"{tag}_finetune_preds.npz", y_true=np.array(test_y), y_prob=np.array(test_probs))


if __name__ == "__main__":
    main()
