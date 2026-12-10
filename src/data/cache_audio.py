"""Load ESC-50 once, resample to 32 kHz mono, pad/crop to 5 s, cache to disk."""
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

SR = 32000
LEN = SR * 5
ROOT = Path("data/ESC-50")
OUT = Path("cache")


def build():
    df = pd.read_csv(ROOT / "meta" / "esc50.csv")
    X = np.zeros((len(df), LEN), dtype=np.float32)
    for i, f in enumerate(tqdm(df["filename"])):
        y, sr = sf.read(ROOT / "audio" / f, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        y = y[:LEN]
        X[i, :len(y)] = y
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "wave_32k.npy", X)
    classes = (df.drop_duplicates("target").sort_values("target")["category"].tolist())
    np.savez(OUT / "meta.npz",
             fold=df["fold"].values,
             target=df["target"].values,
             filename=df["filename"].astype(str).values,
             classes=np.array(classes))
    print("saved", X.shape, X.dtype)


def load_cache(cache_dir="cache"):
    """Returns waveforms (N, 160000), targets, folds, class_names."""
    cache_dir = Path(cache_dir)
    X = np.load(cache_dir / "wave_32k.npy")
    m = np.load(cache_dir / "meta.npz")
    return X, m["target"], m["fold"], m["classes"].tolist()


if __name__ == "__main__":
    build()
    X, y, fold, classes = load_cache()
    print("waveforms:", X.shape, "| classes:", len(classes), "| first 3:", classes[:3])
    print("clips per fold:", {int(f): int((fold == f).sum()) for f in np.unique(fold)})
    print("peak amplitude max:", float(np.abs(X).max()),
          "| all-silent clips:", int((np.abs(X).max(axis=1) == 0).sum()))