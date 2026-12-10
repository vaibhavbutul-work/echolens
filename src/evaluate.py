"""Shared evaluation for all ESC-50 experiments (5-fold CV, official folds)."""
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             recall_score)

KPI = {"macro_f1": 0.85, "acc": 0.87, "min_recall": 0.75}


def compute_metrics(y_true, y_pred, class_names):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(class_names)))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    order = np.argsort(recalls)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "min_recall": float(recalls.min()),
        "per_class_recall": {class_names[i]: float(recalls[i]) for i in labels},
        "worst_5_classes": {class_names[i]: float(recalls[i]) for i in order[:5]},
        "n_classes_below_75": int((recalls < KPI["min_recall"]).sum()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def cv_summary(fold_preds, class_names):
    """fold_preds: {fold_number: (y_true, y_pred)} for folds 1..5."""
    per_fold = {f: compute_metrics(t, p, class_names) for f, (t, p) in fold_preds.items()}
    y_true = np.concatenate([np.asarray(t) for t, _ in fold_preds.values()])
    y_pred = np.concatenate([np.asarray(p) for _, p in fold_preds.values()])
    pooled = compute_metrics(y_true, y_pred, class_names)
    accs = [m["acc"] for m in per_fold.values()]
    f1s = [m["macro_f1"] for m in per_fold.values()]
    pooled["acc_per_fold"] = accs
    pooled["macro_f1_per_fold"] = f1s
    pooled["acc_mean_std"] = [float(np.mean(accs)), float(np.std(accs))]
    pooled["macro_f1_mean_std"] = [float(np.mean(f1s)), float(np.std(f1s))]
    return pooled


def kpi_report(m):
    checks = {
        "macro_f1 >= 0.85": m["macro_f1"] >= KPI["macro_f1"],
        "acc >= 0.87": m["acc"] >= KPI["acc"],
        "min per-class recall >= 0.75": m["min_recall"] >= KPI["min_recall"],
    }
    print(f"acc={m['acc']:.4f}  macro_f1={m['macro_f1']:.4f}  min_recall={m['min_recall']:.4f}")
    if "acc_mean_std" in m:
        print("acc per fold: mean {:.4f} +- {:.4f}".format(*m["acc_mean_std"]))
    print("worst classes:", {k: round(v, 3) for k, v in m["worst_5_classes"].items()})
    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    return checks


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def save_results(name, metrics, extra=None, out_dir="results"):
    out = {"experiment": name, "commit": _commit(), **(extra or {}), **metrics}
    path = Path(out_dir) / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print("saved", path)


def plot_confusion(cm, class_names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm, dtype=float)
    cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    # self-test with fake predictions (about 80% correct) on 5 folds
    rng = np.random.default_rng(0)
    names = [f"c{i}" for i in range(50)]
    fp = {}
    for f in range(1, 6):
        t = np.repeat(np.arange(50), 8)
        p = np.where(rng.random(len(t)) < 0.8, t, rng.integers(0, 50, len(t)))
        fp[f] = (t, p)
    m = cv_summary(fp, names)
    kpi_report(m)