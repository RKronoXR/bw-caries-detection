from pathlib import Path
import pandas as pd

ROOT = Path("models/trained")

rows = []

for exp in sorted(ROOT.iterdir()):
    if not exp.is_dir():
        continue

    csv = exp / "results.csv"
    if not csv.exists():
        continue

    df = pd.read_csv(csv)

    best = df.loc[df["metrics/mAP50(B)"].idxmax()]

    rows.append({
        "experiment": exp.name,
        "epoch": int(best["epoch"]),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "mAP50": float(best["metrics/mAP50(B)"]),
        "mAP50_95": float(best["metrics/mAP50-95(B)"])
    })

leaderboard = (
    pd.DataFrame(rows)
      .sort_values("mAP50", ascending=False)
      .reset_index(drop=True)
)

leaderboard.insert(0, "rank", leaderboard.index + 1)

output = Path("reports")
output.mkdir(exist_ok=True)

leaderboard.to_csv(output / "leaderboard.csv", index=False)

print()
print(leaderboard)
print()
print("Saved:", output / "leaderboard.csv")
