"""Paired single-swap and multi-swap comparisons on UCI Optdigits."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.ablation import quality
from src.benchmarks import download_benchmark, load_benchmark
from src.model import kmeans_plusplus, lloyd, msls_g
from src.reproduction import EVALUATION_SEED, SILHOUETTE_SAMPLE_SIZE


def compare_seed(points, labels, sample, k, seed, rounds, updates):
    """Return four endpoint records for one paired start.

    Fit k centers on points using seed. Compare one and seven proposals
    per round at equal rounds and equal draws, then run updates Lloyd steps.
    Use labels only to score final partitions and sample for Silhouette.
    """
    initial = kmeans_plusplus(points, k, seed=seed)
    single = msls_g(points, initial, 1, 7 * rounds, seed=np.random.SeedSequence([seed, 1]),
                    checkpoint_steps=(rounds,))
    multi = msls_g(points, initial, 7, rounds, seed=np.random.SeedSequence([seed, 7]))
    rows = []
    for method, p, steps, centers in (
        ("KM++", 0, 0, initial),
        ("SSLS-rounds", 1, rounds, single.checkpoints[rounds]),
        ("SSLS-draws", 1, 7 * rounds, single.centers),
        ("MSLS-G", 7, rounds, multi.centers),
    ):
        refined = lloyd(points, centers, updates)
        rows.append(dict(seed=seed, method=method, p=p, rounds=steps, draws=p * steps,
                         initial=single.costs[0], before_lloyd=refined.costs[0],
                         cost=refined.costs[-1], **quality(points, refined.centers, sample, labels)))
    return rows


def run(profile, data_dir, output_dir):
    """Cache Optdigits in data_dir and return the directory of paired results.

    The paper profile uses 30 seeds and full budgets. Smoke exercises the
    same data and all four arms with two seeds and short trajectories.
    Each profile writes to its own subdirectory under output_dir.
    """
    if profile not in ("smoke", "paper"):
        raise ValueError(profile)
    n_seeds, rounds, updates = (30, 50, 10) if profile == "paper" else (2, 3, 2)
    seeds = list(range(2026, 2026 + n_seeds))
    download_benchmark("optdigits", data_dir)
    points, labels, info = load_benchmark("optdigits", data_dir)
    sample = np.random.default_rng(EVALUATION_SEED).choice(
        len(points), SILHOUETTE_SAMPLE_SIZE, replace=False
    )
    rows = []
    with threadpool_limits(limits=1):
        for seed in seeds:
            rows.extend(compare_seed(points, labels, sample, info["k"], seed, rounds, updates))
    table = pd.DataFrame(rows)
    config = dict(**info, profile=profile, seeds=seeds, rounds=rounds, updates=updates,
                  evaluation_seed=EVALUATION_SEED, silhouette_sample_size=len(sample),
                  threads=1, swap_sizes=[1, 7], matched_draws=7 * rounds)
    target = Path(output_dir) / "optdigits" / profile
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as temp:
        staging = Path(temp)
        table.to_csv(staging / "endpoints.csv", index=False)
        (staging / "run.json").write_text(json.dumps(config, indent=2), encoding="utf8")
        (target / "run.json").unlink(missing_ok=True)
        (staging / "endpoints.csv").replace(target / "endpoints.csv")
        (staging / "run.json").replace(target / "run.json")
    return target
