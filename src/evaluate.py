import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bench_utils import REPO_ROOT, init_wandb, load_work_paths, load_yaml  # noqa: E402


def metrics_dict(model_name: str, head_name: str, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "Backbone": model_name,
        "Classifier": head_name,
        "Test_AUROC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "Balanced_Acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "F1": round(float(f1_score(y_true, y_pred)), 4),
    }


def _select_best_clf(candidates, X_tr, y_tr, X_va, y_va):
    best_clf, best_auc = None, -1.0
    for clf in candidates:
        clf.fit(X_tr, y_tr)
        auc = roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1])
        if auc > best_auc:
            best_auc, best_clf = auc, clf
    return best_clf


def eval_feature_file(npz_path: Path) -> list[dict]:
    data = np.load(npz_path, allow_pickle=True)
    X, y, split = data["X"], data["y"], data["split"]
    backbone_name = npz_path.stem.replace("_features", "")

    tr, va, te = split == "train", split == "val", split == "test"
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr])
    X_va = scaler.transform(X[va])
    X_te = scaler.transform(X[te])
    y_tr, y_va, y_te = y[tr], y[va], y[te]

    lr_candidates = [
        LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=42)
        for c in [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    ]
    svm_candidates = [
        SVC(C=c, kernel="linear", probability=True, class_weight="balanced", random_state=42)
        for c in [1e-3, 1e-2, 1e-1, 1.0]
    ]
    mlp_candidates = [
        MLPClassifier(hidden_layer_sizes=(128,), alpha=alpha, max_iter=300, early_stopping=True, random_state=42)
        for alpha in [1e-3, 1e-2, 1e-1]
    ]

    results = []
    for head_name, candidates in [
        ("LogisticRegression", lr_candidates),
        ("LinearSVM", svm_candidates),
        ("MLP(128)", mlp_candidates),
    ]:
        clf = _select_best_clf(candidates, X_tr, y_tr, X_va, y_va)
        results.append(metrics_dict(backbone_name, head_name, y_te, clf.predict_proba(X_te)[:, 1]))

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--results_dir", type=Path, default=None)
    parser.add_argument("--only", choices=["all", "features", "finetune"], default="all")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    results_dir = args.results_dir or load_work_paths(cfg)[1]

    rows = []
    if args.only in ("all", "features"):
        for f in sorted(results_dir.glob("*_features.npz")):
            rows.extend(eval_feature_file(f))

    if args.only in ("all", "finetune"):
        for f in sorted(results_dir.glob("*_finetune_preds.npz")):
            d = np.load(f)
            name = f.stem.replace("_finetune_preds", "")
            rows.append(metrics_dict(name, "EndToEnd_Finetune", d["y_true"], d["y_prob"]))

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    out_csv = "benchmark_summary.csv" if args.only == "all" else f"{args.only}_summary.csv"
    summary.to_csv(results_dir / out_csv, index=False)

    import wandb

    run_name = "probe-evaluation" if args.only == "all" else f"{args.only}-evaluation"
    init_wandb(cfg, run_name=run_name)
    wandb.log({"benchmark_summary": wandb.Table(dataframe=summary)})
    for _, r in summary.iterrows():
        prefix = f"{r['Backbone']}/{r['Classifier']}"
        wandb.log({
            f"{prefix}/test_auroc": r["Test_AUROC"],
            f"{prefix}/balanced_acc": r["Balanced_Acc"],
            f"{prefix}/f1": r["F1"],
        })
    wandb.finish()


if __name__ == "__main__":
    main()
