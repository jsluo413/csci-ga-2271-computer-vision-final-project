"""Recompute the five-fold comparison and independent candidate coverage from saved outcomes."""

import argparse
import csv
from pathlib import Path

import numpy as np

MODELS = ("S1", "S1r", "joint")


def read_table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows):
    groups = {}
    counts = {m: [] for m in MODELS}
    total = partner = hits = 0
    for record in rows:
        row = {k: int(v) for k, v in record.items()}
        fold = row["fold"]
        if groups.setdefault(row["type_group"], fold) != fold:
            raise ValueError("cell type assigned to multiple folds")
        n, p, h = row["edges"], row["partner"], row["heal"]
        if not 0 <= h <= p <= n or n == 0:
            raise ValueError("invalid reference counts")
        total += n
        partner += p
        hits += h
        for m in MODELS:
            fixed, broke, correct = [row[m + "_" + field] for field in ("fixed", "broke", "hits")]
            if not 0 <= broke <= h or not 0 <= fixed <= n - h or h + fixed - broke != correct:
                raise ValueError(f"{m}: inconsistent paired outcomes")
            counts[m].append((correct, fixed, broke, fixed - broke))
    if set(groups.values()) != set(range(5)):
        raise ValueError("expected all five folds")
    results = {m: tuple(np.sum(table, axis=0).tolist()) for m, table in counts.items()}
    return total, partner, hits, results


def coverage(rows, tolerance=1.0):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid tolerance")
    errors = np.asarray([[float(r["nearest_um"]), float(r["all_nodes_um"])] for r in rows])
    if (
        not len(rows)
        or np.isnan(errors).any()
        or (errors < 0).any()
        or (errors[:, 1] > errors[:, 0] + 1e-8).any()
    ):
        raise ValueError("invalid nearest/all-node errors")
    return (errors <= tolerance).sum(axis=0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    rows = read_table(args.data / "flywire_folds.csv")
    probe = read_table(args.data / "candidate_errors.csv")
    total, partner, heal, counts = summarize(rows)
    print(f"FlyWire | 5 folds | {len(rows)} neurons with labels | {total} reference edges")
    print(
        f"Baseline: {heal} sites hit, {partner - heal} wrong sites, {total - partner} partner misses"
    )
    print(f"{'model':10s} {'hits':>6s} {'fixed':>6s} {'broke':>6s} {'net':>6s} {'delta (pp)':>11s}")
    for name, (hits, fixed, broke, net) in counts.items():
        print(f"{name:10s} {hits:6d} {fixed:6d} {broke:6d} {net:+6d} {100 * net / total:+11.2f}")
    near, all_nodes = coverage(probe)
    print(
        f"Candidate sample | {len({r['neuron'] for r in probe})} neurons | {len(probe)} references"
    )
    print(f"Within 1 um of both sites: nearest {near}, all nodes {all_nodes}")


if __name__ == "__main__":
    main()
