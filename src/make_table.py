"""Build the results table from results/*.json and insert it into README.md."""
import json
from pathlib import Path

rows = []
for p in sorted(Path("results").glob("*.json")):
    m = json.load(open(p))
    if "acc" not in m:
        continue
    met = m["acc"] >= 0.87 and m["macro_f1"] >= 0.85 and m["min_recall"] >= 0.75
    std = m["acc_mean_std"][1] * 100 if "acc_mean_std" in m else 0.0
    rows.append(
        f"| {m.get('model', m['experiment'])} | {m['acc']*100:.1f} (+-{std:.1f}) "
        f"| {m['macro_f1']*100:.1f} | {m['min_recall']*100:.1f} "
        f"| {m['n_classes_below_75']} | {'yes' if met else 'no'} |")

head = ("| Model | Acc % (std over folds) | Macro-F1 % | Min class recall % "
        "| Classes < 75% recall | All KPIs met |\n|---|---|---|---|---|---|\n")
table = head + "\n".join(rows)
Path("results/results_table.md").write_text(table + "\n", encoding="utf-8")
print(table)

readme = Path("README.md")
if readme.exists():
    t = readme.read_text(encoding="utf-8")
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a in t and b in t:
        readme.write_text(t.split(a)[0] + a + "\n" + table + "\n" + b + t.split(b)[1],
                          encoding="utf-8")
        print("README.md updated")
