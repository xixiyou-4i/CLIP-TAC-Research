"""Compare aligned CIFAR-10 predictions at epoch 20 for batches 64 and 512."""
import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 2026)


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 10000 or any(int(r["test_index"]) != i for i, r in enumerate(rows)):
        raise ValueError(f"Expected 10,000 ordered test indices in {path}")
    y = [int(r["true_label"]) for r in rows]
    pred = [int(r["aligned_label"]) for r in rows]
    if any(k not in range(10) for k in y + pred):
        raise ValueError(f"Invalid class in {path}")
    return y, pred


def compare(y, small, large):
    gained = sum(a != t and b == t for t, a, b in zip(y, small, large))
    lost = sum(a == t and b != t for t, a, b in zip(y, small, large))
    switched = sum(a != b and t not in (a, b) for t, a, b in zip(y, small, large))
    changed = {i for i, (a, b) in enumerate(zip(small, large)) if a != b}
    if gained + lost + switched != len(changed):
        raise ValueError("Transition counts disagree")
    return gained, lost, switched, changed


def evaluate(folder):
    counts = Counter()
    result = []
    labels = None
    for seed in SEEDS:
        y, small = load(folder / f"b64_s{seed}/predictions.csv")
        other, large = load(folder / f"b512_s{seed}/predictions.csv")
        if y != other or (labels is not None and y != labels):
            raise ValueError("Test labels differ")
        labels = y
        gained, lost, switched, changed = compare(y, small, large)
        counts.update(changed)
        c64 = sum(t == a for t, a in zip(y, small))
        c512 = sum(t == b for t, b in zip(y, large))
        if c512 - c64 != gained - lost:
            raise ValueError("Net change disagrees with accuracy")
        result.append(dict(seed=seed, correct64=c64, correct512=c512,
                           gained=gained, lost=lost, switched=switched,
                           changed=len(changed), net=gained-lost))
    return result, Counter(counts.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Training directory relative to project root")
    args = parser.parse_args()
    folder = ROOT / args.run if args.run else max(
        (p for p in (ROOT / "results").glob("heads_*") if (p / "scores.csv").is_file()),
        default=None)
    if folder is None:
        parser.error("No completed training run found. Supply --run results/heads_...")
    rows, frequency = evaluate(folder)
    for row in rows:
        print(row)
    print("Images changed for exactly 1, 2, 3 seeds:", *(frequency[i] for i in (1, 2, 3)))
