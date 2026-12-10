"""Baseline 1: MFCC statistics + RBF-SVM, official 5-fold CV on ESC-50."""
from pathlib import Path

import librosa
import numpy as np
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.cache_audio import load_cache, SR
from src.evaluate import cv_summary, kpi_report, plot_confusion, save_results

FEAT = Path("cache/mfcc_feats.npy")


def extract(y):
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40, n_fft=1024,
                             hop_length=320, n_mels=64)
    d = librosa.feature.delta(m)
    return np.concatenate([m.mean(1), m.std(1), m.min(1), m.max(1),
                           d.mean(1), d.std(1)]).astype(np.float32)


def main():
    X, y, fold, classes = load_cache()
    if FEAT.exists():
        F = np.load(FEAT)
    else:
        print("extracting MFCC features (about 1-2 min)...")
        F = np.stack(Parallel(n_jobs=-1)(delayed(extract)(w) for w in X))
        np.save(FEAT, F)
    print("feature matrix:", F.shape)

    fold_preds = {}
    for k in range(1, 6):
        tr, te = fold != k, fold == k
        clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))
        clf.fit(F[tr], y[tr])
        pred = clf.predict(F[te])
        fold_preds[k] = (y[te], pred)
        print(f"fold {k}: acc={np.mean(pred == y[te]):.4f}")

    m = cv_summary(fold_preds, classes)
    kpi_report(m)
    save_results("mfcc_svm", m, extra={"model": "MFCC stats + SVM(rbf, C=10)"})
    plot_confusion(m["confusion_matrix"], classes, "figures/cm_mfcc_svm.png")


if __name__ == "__main__":
    main()