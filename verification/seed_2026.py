"""Replay the six cached benchmarks against the original seed-2026 pilot."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.benchmarks import load_benchmark
from src.model import assign, kmeans_plusplus, lloyd, msls_g


SEED = 2026
MULTI_SWAP_SIZE = {"a1": 7, "a2": 7, "a3": 7, "unbalance": 7, "segmentation": 4, "optdigits": 7}
METRICS = ("cost_before_lloyd", "cost_after_10", "ari_after_10")


def replay(dataset, multi_p):
    """Yield each method's name, two costs and final ARI for one benchmark."""
    X, y, info = load_benchmark(dataset)
    k = info["k"]
    rng = np.random.default_rng(SEED)
    initial = kmeans_plusplus(X, k, seed=SEED)
    starts = {"random": X[rng.choice(len(X), k, replace=False)], "kmpp": initial}
    for p in (1, multi_p):
        seed = np.random.SeedSequence([SEED, p])
        starts[f"p={p}"] = msls_g(X, initial, p, rounds=15, seed=seed, sampling="d2").centers

    for method, centers in starts.items():
        run = lloyd(X, centers, rounds=10)
        predicted, _ = assign(X, run.centers)
        yield method, np.array([run.costs[0], run.costs[-1], adjusted_rand_score(y, predicted)])


def main():
    """Check all pilot rows and exit with an error on missing or mismatched results."""
    reference = {}
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["dataset"], row["method"]
            if key in reference:
                raise ValueError(f"Duplicate pilot row for {key}")
            reference[key] = np.array([float(row[name]) for name in METRICS])

    errors = []
    for dataset, multi_p in MULTI_SWAP_SIZE.items():
        for method, actual in replay(dataset, multi_p):
            expected = reference.pop((dataset, method))
            np.testing.assert_allclose(
                actual, expected, rtol=1e-11, atol=0, equal_nan=False,
                err_msg=f"{dataset} {method} {METRICS}",
            )
            errors.append(np.abs(actual - expected))
    if reference:
        raise ValueError(f"Unexpected pilot rows: {list(reference)}")

    print(f"Matched {len(errors)} dataset-method pairs (rtol=1e-11, atol=0).")
    for metric, error in zip(METRICS, np.max(errors, axis=0)):
        print(f"{metric}: maximum absolute difference {error:.6g}")


if __name__ == "__main__":
    main()
