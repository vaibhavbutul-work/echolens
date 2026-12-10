"""For every class with recall < 0.75, print the classes it is most confused with."""
import json
import sys

import numpy as np

name = sys.argv[1] if len(sys.argv) > 1 else "cnn_small"
m = json.load(open(f"results/{name}.json"))
cm = np.array(m["confusion_matrix"])
classes = list(m["per_class_recall"].keys())
for i, c in enumerate(classes):
    r = m["per_class_recall"][c]
    if r < 0.75:
        row = cm[i].copy()
        row[i] = 0
        top = np.argsort(row)[::-1][:3]
        print(f"{c} (recall {r:.3f}): " + ", ".join(f"{classes[j]} x{row[j]}" for j in top if row[j] > 0))