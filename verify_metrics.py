"""Check published macro means and optionally recompute from a private eval directory."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

COLUMNS = ("A_AUROC", "B_AUROC", "A_AP", "B_AP")


def check(actual, expected, label, tolerance=1e-6):
    if not math.isclose(actual, float(expected), abs_tol=tolerance, rel_tol=0):
        raise ValueError(f"{label}: expected {expected}, computed {actual}")


def validate_predictions(folder, model, rows):
    import json
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    classes = json.loads((folder / "metrics.json").read_text())["classes"]
    if classes != [r["Label"] for r in rows]:
        raise ValueError(f"Unexpected label order in {folder}")
    with np.load(folder / "test_preds.npz", allow_pickle=False) as data:
        labels, probs = data["labels"], data["probs"]
    if labels.shape != (25596, 14) or probs.shape != labels.shape:
        raise ValueError("Expected 25,596 test images and 14 labels")
    for metric, func in (("AUROC", roc_auc_score), ("AP", average_precision_score)):
        key = f"{model}_{metric}"
        for row, value in zip(rows, func(labels, probs, average=None)):
            check(value, row[key], f"{key} {row['Label']}")
    print(f"{model}: all per-label scores match the saved predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, help="Private directory with A and B evaluations")
    args = parser.parse_args()
    with (Path(__file__).parent / "results/test_metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    summary = rows.pop()
    if summary["Label"] != "Macro mean" or len(rows) != 14 or len({r["Label"] for r in rows}) != 14:
        raise ValueError("Expected 14 distinct findings followed by the macro mean")
    for row in rows + [summary]:
        for key in COLUMNS:
            if not 0 <= float(row[key]) <= 1:
                raise ValueError(f"Invalid {key} for {row['Label']}")
        delta = float(row["B_AUROC"]) - float(row["A_AUROC"])
        check(delta, row["AUROC_B_minus_A"], row["Label"], 1.51e-6)
    for key in COLUMNS:
        value = mean(float(r[key]) for r in rows)
        check(value, summary[key], key)
        print(f"{key} mean: {value:.4f}")
    print("CSV arithmetic verified for 14 findings.")
    if args.eval_dir:
        validate_predictions(args.eval_dir / "A_densenet121", "A", rows)
        validate_predictions(args.eval_dir / "B_gwsa_lcd", "B", rows)


if __name__ == "__main__":
    main()
