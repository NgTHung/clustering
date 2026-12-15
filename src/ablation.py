"""Paired sampling and evaluation experiments. Run with python -m src.ablation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits

from src.benchmarks import BENCHMARKS, load_benchmark
from src.data import PAPER_DATASETS, download_data, load_features
from src.model import _distances, _greedy_survivors, assign, kmeans_plusplus, lloyd
from src.reproduction import EVALUATION_SEED, _cluster_quality

DATASETS = dict.fromkeys(PAPER_DATASETS, 25)
DATASETS.update({name: shape[2] for name, shape in BENCHMARKS.items()})
VARIANTS = ("DJ", "DS", "UJ", "US")
SEEDS = (2026, 2027, 2028)
P = 7


def propose(points, nearest, uniforms, sampling):
    """Map shared uniforms to a frozen distribution of squared distances or positive rows."""
    if sampling not in ("D", "U"):
        raise ValueError(sampling)
    weights = nearest if sampling == "D" else nearest > 0
    cdf = np.cumsum(weights, dtype=float)
    if not cdf[-1]:
        return points[:0]
    cdf /= cdf[-1]
    batch = points[np.searchsorted(cdf, uniforms, side="right")]
    _, first = np.unique(batch, axis=0, return_index=True)
    return batch[np.sort(first)]


def evaluate(points, centers, distances, batch, strategy):
    """Evaluate a frozen batch without mutating inputs. Return centers, distances and accepts."""
    return _evaluate_batch(points, centers, distances, batch, strategy)[:3]


def _evaluate_batch(points, centers, distances, batch, strategy):
    """Track which final columns entered during this batch, including sequential evictions."""
    if strategy not in ("J", "S"):
        raise ValueError(strategy)
    accepted = 0
    incoming_mask = np.zeros(len(centers), dtype=bool)
    cost = distances.min(axis=1).sum()
    width = max(1, len(batch)) if strategy == "J" else 1
    for offset in range(0, len(batch), width):
        incoming = batch[offset:offset + width]
        pool = np.vstack((centers, incoming))
        matrix = np.column_stack((distances, _distances(points, incoming)))
        keep = _greedy_survivors(matrix, len(incoming))
        trial = np.ascontiguousarray(matrix.T[keep].T)
        new_cost = trial.min(axis=1).sum()
        if new_cost < cost:
            incoming_mask = np.concatenate((incoming_mask, np.ones(len(incoming), dtype=bool)))[keep]
            centers, distances, cost = pool[keep], trial, new_cost
            accepted += 1
    return centers, distances, accepted, int(incoming_mask.sum())


def search(points, initial, draws, variant, checkpoints):
    """Run a trajectory and replay each selected pre-round state with the other evaluator."""
    centers = initial.copy()
    distances = _distances(points, centers)
    nearest = distances.min(axis=1)
    initial_cost = nearest.sum()
    elapsed = 0.0
    rows, matched = [], []
    for t, uniforms in enumerate(draws):
        before = nearest.sum()
        start = perf_counter()
        batch = propose(points, nearest, uniforms, variant[0])
        new, matrix, accepts, effective = _evaluate_batch(points, centers, distances, batch, variant[1])
        nearest = matrix.min(axis=1)
        cost = nearest.sum()
        elapsed += perf_counter() - start
        if t in checkpoints:
            other = "S" if variant[1] == "J" else "J"
            _, alternate, _ = evaluate(points, centers, distances, batch, other)
            costs = {variant[1]: cost, other: alternate.min(axis=1).sum()}
            matched.append(dict(state=t, joint=costs["J"], sequential=costs["S"],
                                delta=(costs["S"] - costs["J"]) / before if before else np.nan))
        rows.append(dict(step=t + 1, draws=(t + 1) * len(uniforms), unique=len(batch),
                         cost=cost, normalized=cost / initial_cost if initial_cost else np.nan,
                         seconds=elapsed, accepts=accepts, effective=effective,
                         survival=effective / len(uniforms), improved=cost < before))
        centers, distances = new, matrix
    return centers, rows, matched


def quality(points, centers, sample, labels):
    """Compute internal scores and, for labeled benchmarks, permutation-invariant agreement."""
    result = _cluster_quality(points, centers, sample)
    if labels is not None:
        predicted, _ = assign(points, centers)
        counts = contingency_matrix(labels, predicted)
        matched = linear_sum_assignment(counts, maximize=True)
        result.update(acc=counts[matched].sum() / len(points),
                      ari=adjusted_rand_score(labels, predicted),
                      nmi=normalized_mutual_info_score(labels, predicted))
    return result


def effects(values):
    """Return paired sampling, joint and interaction effects for one seed."""
    dj, ds, uj, us = (values[v] for v in VARIANTS)
    return dict(sampling=(uj - dj + us - ds) / 2, joint=(ds - dj + us - uj) / 2,
                interaction=(ds - dj) - (us - uj))


def run_seed(points, labels, sample, k, seed, rounds, updates, checkpoints, *, dataset_index=0):
    """Pair all four variants on one KM++ state and stream of uniform variates."""
    initial = kmeans_plusplus(points, k, seed=seed)
    baseline = lloyd(points, initial, updates)
    start, reference = baseline.costs[[0, -1]]
    draws = np.random.default_rng([seed, P]).random((rounds, P))
    order = np.random.default_rng([seed, dataset_index, 101]).permutation(VARIANTS)
    traces, matched, endpoints = [], [], []
    endpoints.append(dict(variant="KM++", phase="lloyd", cost=reference, initial=start,
                          **quality(points, baseline.centers, sample, labels)))
    for variant in order:
        centers, rows, pairs = search(points, initial, draws, variant, checkpoints)
        traces.extend(dict(variant=variant, **row) for row in rows)
        matched.extend(dict(variant=variant, **pair) for pair in pairs)
        refined = lloyd(points, centers, updates)
        improvement = start - rows[-1]["cost"]
        retention = (reference - refined.costs[-1]) / improvement if improvement > 1e-12 * start else np.nan
        for phase, state, cost in (("search", centers, rows[-1]["cost"]),
                                   ("lloyd", refined.centers, refined.costs[-1])):
            endpoints.append(dict(variant=variant, phase=phase, cost=cost, initial=start,
                                  retention=retention if phase == "lloyd" else np.nan,
                                  **quality(points, state, sample, labels)))
    trajectory = pd.DataFrame(traces)
    last = trajectory.groupby("variant").tail(1).set_index("variant")
    budget = last.seconds.min()
    at_time = trajectory[trajectory.seconds <= budget].groupby("variant").normalized.last()
    for row in endpoints:
        if row["phase"] == "search":
            v = row["variant"]
            row.update(seconds=last.loc[v, "seconds"], budget=budget,
                       equal_time_cost=at_time.get(v, 1.0),
                       gain_per_second=(1 - last.loc[v, "normalized"]) / last.loc[v, "seconds"])
    return dict(trajectory=trajectory, matched=pd.DataFrame(matched),
                endpoints=pd.DataFrame(endpoints), effects=pd.DataFrame([effects(last.normalized)]))


def run(profile, data_dir, output_dir):
    """Run eight real datasets and write a completion manifest after all tables succeed."""
    if profile not in ("smoke", "paper"):
        raise ValueError(profile)
    smoke = profile == "smoke"
    rounds, updates, checkpoints = (3, 2, [0, 2]) if smoke else (50, 10, [0, 10, 25, 40])
    download_data(data_dir, DATASETS)
    target = Path(output_dir) / "ablation" / profile
    target.mkdir(parents=True, exist_ok=True)
    config = dict(profile=profile, seeds=SEEDS, p=P, rounds=rounds, updates=updates,
                  checkpoints=checkpoints, evaluation_seed=EVALUATION_SEED, datasets={})
    tables = {}
    with threadpool_limits(limits=1):
        for dataset_index, (name, k) in enumerate(DATASETS.items()):
            if name in BENCHMARKS:
                points, labels, info = load_benchmark(name, data_dir)
            else:
                points, info = load_features(name, data_dir)
                labels = None
            if smoke:
                idx = np.random.default_rng(718).choice(len(points), 512, replace=False)
                points = points[idx]
                if labels is not None:
                    labels = labels[idx]
            sample = np.random.default_rng(EVALUATION_SEED).choice(len(points), min(2000, len(points)), replace=False)
            config["datasets"][name] = {**info, "k": k, "used_rows": len(points)}
            for seed in SEEDS:
                result = run_seed(points, labels, sample, k, seed, rounds, updates, checkpoints,
                                  dataset_index=dataset_index)
                for key, frame in result.items():
                    tables.setdefault(key, []).append(frame.assign(dataset=name, seed=seed))
                print(name, seed, "complete", flush=True)
    with TemporaryDirectory(dir=target) as tmp:
        for key, frames in tables.items():
            pd.concat(frames, ignore_index=True).to_csv(Path(tmp) / f"{key}.csv", index=False)
        manifest = target / "run.json"
        manifest.unlink(missing_ok=True)
        for derived in ("summary.csv", "convergence.png"):
            (target / derived).unlink(missing_ok=True)
        for path in Path(tmp).glob("*.csv"):
            path.replace(target / path.name)
        manifest.write_text(json.dumps(config, indent=2), encoding="utf8")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "paper"), default="smoke")
    args = parser.parse_args()
    run(args.profile, "data", "results")
