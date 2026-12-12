"""Ensembles of saved out-of-fold probabilities: equal-weight mean of class probabilities, no retraining.

Usage:
  python -m src.ensemble                              # table of all singles / pairs / triples
  python -m src.ensemble --save cnn14 clap_linear     # save one combination (json + confusion matrix)
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from src.data.cache_audio import load_cache
from src.evaluate import cv_summary, kpi_report, plot_confusion, save_results

CANDIDATES = ["cnn14", "mobilenetv2", "cnn_light", "clap_linear", "clap_zeroshot"]
LAT_KEY = {"clap_zeroshot": "clap_linear"}      # same audio pipeline, text prompts are precomputed
LAT_JSON = Path("results/latency.json")


def load_oof(y, fold):
    probs = {}
    for n in CANDIDATES:
        p = Path(f"results/oof_{n}.npz")
        if not p.exists():
            print(f"skip {n}: {p} not found")
            continue
        d = np.load(p)
        assert np.array_equal(d["y"], y) and np.array_equal(d["fold"], fold), f"{n}: labels/folds differ"
        probs[n] = d["probs"].astype(np.float64)
    return probs


def metrics(P, y, fold, n_cls):
    pred = P.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(n_cls)))
    rec = np.diag(cm) / cm.sum(1)
    fold_acc = [float(np.mean(pred[fold == k] == y[fold == k])) for k in range(1, 6)]
    return {"acc": float(np.mean(pred == y)), "f1": float(f1_score(y, pred, average="macro")),
            "min_rec": float(rec.min()), "worst": int(rec.argmin()),
            "n_bad": int((rec < 0.75).sum()), "fold_std": float(np.std(fold_acc))}


def est_latency(names, lat, dev):
    try:
        return sum(lat[LAT_KEY.get(n, n)][dev]["from_file"]["median_ms"] for n in names)
    except KeyError:
        return None


def fmt(v):
    return f"{v:.0f}" if v is not None else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", nargs="+", default=None, choices=CANDIDATES)
    args = ap.parse_args()

    X, y, fold, classes = load_cache()
    del X
    n_cls = len(classes)
    lat = json.loads(LAT_JSON.read_text()) if LAT_JSON.exists() else {}
    probs = load_oof(y, fold)
    names = list(probs)

    rows = []
    for r in (1, 2, 3):
        for combo in itertools.combinations(names, r):
            P = np.mean([probs[n] for n in combo], axis=0)
            rows.append((combo, metrics(P, y, fold, n_cls)))
    rows.sort(key=lambda t: -t[1]["acc"])

    print(f"{'models':<44}{'acc%':>6}{'F1%':>6}{'minrec%':>8}  {'worst class':<16}{'<75%':>5}"
          f"{'GPUms*':>7}{'CPUms*':>7}")
    for combo, m in rows:
        print(f"{'+'.join(combo):<44}{100 * m['acc']:>6.1f}{100 * m['f1']:>6.1f}{100 * m['min_rec']:>8.1f}  "
              f"{classes[m['worst']]:<16}{m['n_bad']:>5}"
              f"{fmt(est_latency(combo, lat, 'gpu')):>7}{fmt(est_latency(combo, lat, 'cpu')):>7}")
    print("* estimated latency = sum of the parts' measured from_file medians (ms). Not a measurement.")
    print(f"{len(rows)} combinations were compared on the same CV folds, so picking the best one "
          "is optimistic.")

    if args.save:
        combo = args.save
        name = "ens_" + "_".join(combo)
        P = np.mean([probs[n] for n in combo], axis=0)
        pred = P.argmax(1)
        fold_preds = {k: (y[fold == k], pred[fold == k]) for k in range(1, 6)}
        m = cv_summary(fold_preds, classes)
        print(f"\n=== {name} ===")
        kpi_report(m)
        save_results(name, m, extra={
            "model": "Ensemble (mean of class probabilities): " + ", ".join(combo),
            "components": combo,
            "est_latency_ms_gpu_from_file": est_latency(combo, lat, "gpu"),
            "est_latency_ms_cpu_from_file": est_latency(combo, lat, "cpu")})
        plot_confusion(m["confusion_matrix"], classes, f"figures/cm_{name}.png")


if __name__ == "__main__":
    main()