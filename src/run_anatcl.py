import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bench_utils import REPO_ROOT, init_wandb, load_work_paths, load_yaml, resolve_path  # noqa: E402
from checkpoints.anatcl_weights import get_anatcl_weights  # noqa: E402
from finetune_utils import set_requires_grad  # noqa: E402
from train_utils import extract_and_save_features, run_binary_finetune  # noqa: E402


def load_config(cfg_path: Path) -> dict:
    cfg = load_yaml(cfg_path)
    manifest, out_dir = load_work_paths(cfg)
    return {
        "ckpt_dir": resolve_path(cfg.get("checkpoints", {}).get("dir", "src/checkpoints")),
        "manifest": manifest,
        "out_dir": out_dir,
    }


def _sanitize_sys_modules() -> None:
    for mod in list(sys.modules.values()):
        if not isinstance(getattr(mod, "__file__", None), (str, bytes, type(None))):
            try:
                mod.__file__ = None
            except Exception:
                pass


def configure_trainable(backbone: nn.Module, unfreeze: str) -> list[nn.Module]:
    set_requires_grad(backbone, False)

    if unfreeze == "none":
        return []
    if unfreeze == "all":
        set_requires_grad(backbone, True)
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
        set_requires_grad(mod, True)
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
        _sanitize_sys_modules()
        init_wandb(args.config, run_name=f"{tag}-finetune-{args.unfreeze}", args=args)

    backbone, _ = get_anatcl_weights(
        descriptor=args.descriptor,
        fold=args.fold,
        ckpt_dir=ckpt_dir,
        device=str(device),
    )

    if args.mode == "extract":
        extract_and_save_features(
            dataset=AnatCLDataset(df),
            eval_module=backbone,
            feature_fn=backbone,
            df=df,
            out_path=out_dir / f"{tag}_features.npz",
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            log_tag=tag,
        )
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

    run_binary_finetune(
        model_parts={"backbone": backbone, "head": head},
        train_modules=[*unfrozen_modules, head],
        logits_fn=lambda imgs: head(backbone(imgs)).squeeze(-1),
        train_ds=AnatCLDataset(df[df["split"] == "train"]),
        val_ds=AnatCLDataset(df[df["split"] == "val"]),
        test_ds=AnatCLDataset(df[df["split"] == "test"]),
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        out_path=out_dir / f"{tag}_finetune_preds.npz",
        log_tag=tag,
        epoch_width=2,
    )


if __name__ == "__main__":
    main()
