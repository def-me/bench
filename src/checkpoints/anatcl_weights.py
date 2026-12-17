import argparse
import os
import sys
from pathlib import Path
from types import ModuleType
import yaml
import torch

CKPT_DIR = Path(__file__).resolve().parent


def _find_project_root(start: Path) -> Path:
    for parent in [start, *start.parents]:
        if (parent / "config.yaml").exists():
            return parent
    return start.parents[1]


PROJECT_ROOT = _find_project_root(CKPT_DIR)


def _resolve_paths():
    cfg_file = PROJECT_ROOT / "config.yaml"
    if cfg_file.exists():
        cfg = yaml.safe_load(cfg_file.read_text()) or {}
        anatcl_repo = Path(cfg.get("repos", {}).get("anatcl", "external/AnatCL"))
        ckpt_dir = Path(cfg.get("checkpoints", {}).get("dir", "src/checkpoints"))
        if not anatcl_repo.is_absolute():
            anatcl_repo = PROJECT_ROOT / anatcl_repo
        if not ckpt_dir.is_absolute():
            ckpt_dir = PROJECT_ROOT / ckpt_dir
        return anatcl_repo, ckpt_dir
    return PROJECT_ROOT / "external" / "AnatCL", CKPT_DIR


ANATCL_REPO, DEFAULT_CKPT_DIR = _resolve_paths()

for candidate in (ANATCL_REPO, ANATCL_REPO / "src"):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from anatcl import AnatCL  # noqa: E402
import anatcl.models  # noqa: E402
import anatcl.models.resnet3d  # noqa: E402


class _UnpickleStub:
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)


_estimators_stub = ModuleType("models.estimators")
_estimators_stub.__getattr__ = lambda name: type(name, (_UnpickleStub,), {})

sys.modules.setdefault("models", anatcl.models)
sys.modules.setdefault("models.resnet3d", anatcl.models.resnet3d)
sys.modules.setdefault("models.estimators", _estimators_stub)


def get_anatcl_weights(
    descriptor: str = "local",
    fold: int = 0,
    ckpt_dir: str | os.PathLike = DEFAULT_CKPT_DIR,
    device: str = "cpu",
):
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    local_file = ckpt_path / f"anatcl_{descriptor}_fold{fold}.pth"

    if local_file.exists():
        model = AnatCL(descriptor=descriptor, fold=fold, pretrained=False).to(device)
        model.load_state_dict(torch.load(local_file, map_location=device, weights_only=True))
        return model, model.state_dict()

    # Clear shared torch.hub filename so different descriptors/folds never collide
    hub_cache = ckpt_path / "weights.pth"
    if hub_cache.exists():
        hub_cache.unlink()

    # torch.hub appends "/checkpoints" to hub_dir, so point hub_dir to ckpt_path.parent
    torch.hub.set_dir(str(ckpt_path.parent))
    model = AnatCL(descriptor=descriptor, fold=fold, pretrained=True).to(device)
    torch.save(model.state_dict(), local_file)

    if hub_cache.exists():
        hub_cache.unlink()

    return model, model.state_dict()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--descriptor", choices=["local", "global", "all"], default="local")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    descriptors = ["local", "global"] if args.descriptor == "all" else [args.descriptor]
    for desc in descriptors:
        _, sd = get_anatcl_weights(descriptor=desc, fold=args.fold)
        print(f"Loaded AnatCL {desc} fold {args.fold} with {len(sd)} parameter tensors.")