import os
import sys
from pathlib import Path
import torch

CKPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CKPT_DIR.parent.parent
ANATCL_REPO = REPO_ROOT/"external"/"AnatCL"

if ANATCL_REPO.exists() and str(ANATCL_REPO) not in sys.path:
    sys.path.insert(0, str(ANATCL_REPO))

from anatcl import AnatCL
import anatcl.models
import anatcl.models.resnet3d
from types import ModuleType

class _UnpickleStub:
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)


_estimators_stub = ModuleType("models.estimators")
_estimators_stub.__getattr__ = lambda name: type(name, (_UnpickleStub,), {})

sys.modules.setdefault("models", anatcl.models)
sys.modules.setdefault("models.resnet3d", anatcl.models.resnet3d)
sys.modules.setdefault("models.estimators", _estimators_stub)

def get_anatcl_weights(
        descriptor: str = "global",
        fold: int = 0,
        ckpt_dir: str | os.PathLike = CKPT_DIR,
        device: str = "cuda"
):
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)

    model = AnatCL(descriptor=descriptor,
                   fold=fold,
                   pretrained=True)

    model = model.to(device)

    local_file = ckpt_path/f"anatcl_{descriptor}_fold{fold}.pth"
    if not local_file.exists():
        torch.save(model.state_dict(), local_file)

    return model, model.state_dict()

if __name__=="__main__":
    m, sd = get_anatcl_weights(descriptor="global", fold=0)
    print(f"Loaded AnatCL global fold 0 with {len(sd)} parameter tensors.")