"""Compare predictions on the same validation examples with Python alone."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def load(path: Path) -> dict[str, tuple[str, str]]:
    """The ID makes comparisons safe when the two CSV files have different orders."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if sorted(reader.fieldnames or []) != ["id", "prediction", "truth"]:
            raise ValueError(f"{path.name} must have id,truth,prediction columns")
        data = {}
        for row in reader:
            if None in row or not all((value or "").strip() for value in row.values()):
                raise ValueError(f"{path.name} has an invalid row at line {reader.line_num}")
            key = row["id"].strip()
            if key in data:
                raise ValueError(f"{path.name} has duplicate IDs at line {reader.line_num}")
            data[key] = (row["truth"].strip(), row["prediction"].strip())
    if not data:
        raise ValueError("At least one prediction is required")
    return data


def compare(baseline: dict, candidate: dict) -> dict:
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("The two files must cover exactly the same non-empty set of IDs")
    labels = {truth for truth, _ in baseline.values()}
    paired = Counter()
    totals = Counter()
    base_hits, candidate_hits = Counter(), Counter()
    transitions = Counter()
    for key, (truth, first) in baseline.items():
        second_truth, second = candidate[key]
        if second_truth != truth:
            raise ValueError("Ground truth differs for one or more matching IDs")
        base_ok, candidate_ok = first == truth, second == truth
        outcome = {
            (True, True): "both_correct", (False, False): "both_wrong",
            (True, False): "baseline_only", (False, True): "candidate_only",
        }[base_ok, candidate_ok]
        paired[outcome] += 1
        totals[truth] += 1
        base_hits[truth] += base_ok
        candidate_hits[truth] += candidate_ok
        if first != second:
            transitions[truth, first, second] += 1

    n = len(baseline)
    rows = [
        dict(label=c, count=totals[c], baseline_recall=base_hits[c] / totals[c],
             candidate_recall=candidate_hits[c] / totals[c])
        for c in sorted(labels)
    ]
    return {
        "examples": n,
        "paired": {k: paired[k] for k in ("both_correct", "baseline_only", "candidate_only", "both_wrong")},
        "baseline_accuracy": sum(base_hits.values()) / n,
        "candidate_accuracy": sum(candidate_hits.values()) / n,
        "delta_percentage_points": 100 * (paired["candidate_only"] - paired["baseline_only"]) / n,
        "baseline_macro_recall": sum(r["baseline_recall"] for r in rows) / len(rows),
        "candidate_macro_recall": sum(r["candidate_recall"] for r in rows) / len(rows),
        "by_class": rows,
        "changed_predictions": [
            dict(truth=t, baseline=a, candidate=b, count=count)
            for (t, a, b), count in sorted(transitions.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


def write_predictions(path: Path, truth, predicted) -> None:
    """Write positional IDs only for arrays from the same evaluation pass."""
    if not len(truth) or len(truth) != len(predicted):
        raise ValueError("Expected equal non-zero lengths")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "truth", "prediction"])
        for i, (label, guess) in enumerate(zip(truth, predicted)):
            writer.writerow([f"row-{i:05d}", int(label), int(guess)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json", action="store_true", help="Include class recall and changed labels")
    args = parser.parse_args()
    try:
        result = compare(load(args.baseline), load(args.candidate))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"Matched examples     {result['examples']}")
    print("                    Accuracy   Macro recall")
    for name in ("baseline", "candidate"):
        print(f"{name:19s} {result[name + '_accuracy']:8.2%}   {result[name + '_macro_recall']:12.2%}")
    print(f"Change in accuracy  {result['delta_percentage_points']:+.2f} pp")
    for key, value in result["paired"].items():
        print(f"{key.replace('_', ' '):19s} {value}")


if __name__ == "__main__":
    main()
