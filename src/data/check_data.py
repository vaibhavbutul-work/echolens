import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import soundfile as sf

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/ESC-50")
df = pd.read_csv(root / "meta" / "esc50.csv")

print("Total clips:", len(df))                                   # expect 2000
print("Classes:", df["category"].nunique())                      # expect 50
print("Folds:", sorted(df["fold"].unique()))                     # expect [1, 2, 3, 4, 5]
print("Clips per fold:", df.groupby("fold").size().to_dict())    # expect 400 each
counts = df["category"].value_counts()
print("Clips per class (min/max):", counts.min(), counts.max())  # expect 40 / 40
print("ESC-10 subset clips:", int(df["esc10"].sum()))            # expect 400

missing = [f for f in df["filename"] if not (root / "audio" / f).exists()]
print("Missing files:", len(missing))                            # expect 0

fmt = Counter()
for f in df["filename"]:
    info = sf.info(root / "audio" / f)
    fmt[(info.samplerate, info.channels, round(info.duration, 1))] += 1
print("(sample_rate, channels, duration_s) -> count:", dict(fmt))
# expect {(44100, 1, 5.0): 2000}