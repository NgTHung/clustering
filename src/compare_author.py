"""Run the authors' unmodified kernels and ours on the same inputs and draws."""

import argparse
import importlib.util
import json
import os
import platform
import subprocess
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import PAPER_DATASETS, download_data, load_features
from src.model import assign, kmeans_plusplus, lloyd, msls_g


AUTHOR_URL = "https://github.com/lorenzo2beretta/multi-swap-k-means-pp.git"
AUTHOR_COMMIT = "d1b2c67be0501c68d90c8e3c87779086cf124219"


def _timed(function, *args, **kwargs):
    """Call function and return its result with the elapsed wall-clock seconds."""
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, perf_counter() - start


def _rng(seed, p):
    """Return the candidate-draw generator shared by both runs for one seed and p."""
    return np.random.default_rng(np.random.SeedSequence([seed, p]))


def _reverse_uniform(rng):
    """Return a random.uniform replacement that feeds our draws to the upstream sampler."""
    # The upstream sampler walks the cumulative distribution from the total down.
    return lambda a, b: b - rng.random() * (b - a)


def _run_author(author, points, k, seed, sizes, swaps, checkpoint, updates):
    """Run the upstream kernels and return {(phase, p): (costs, seconds)}."""
    rows = list(points)
    rng = np.random.default_rng(seed)
    first_index = int(rng.integers(len(rows)))
    # Supply the first index and uniforms that the independent initializer uses.
    with patch.object(author.random, "randint", lambda a, b: first_index), patch.object(
        author.random, "uniform", _reverse_uniform(rng)
    ):
        (distances, initial), duration = _timed(author.kmpp, rows, k)
    stages = {("kmpp", 0): ([sum(row[0][0] for row in distances)], duration)}
    for p in (0, *sizes):
        lloyd_initial = initial
        if p:
            table = [row.copy() for row in distances]
            with patch.object(author.random, "uniform", _reverse_uniform(_rng(seed, p))):
                (costs, centers), duration = _timed(author.greedy_msls, rows, table, initial, k, p, swaps)
            stages[("swap", p)] = costs, duration
            lloyd_initial = centers[checkpoint]
        (costs, _), duration = _timed(author.lloyd, rows, lloyd_initial, updates)
        stages[("lloyd", p)] = costs, duration
    return stages


def _run_group(points, k, seed, sizes, swaps, checkpoint, updates):
    """Run the group kernels and return {(phase, p): (costs, seconds)}."""
    initial, duration = _timed(kmeans_plusplus, points, k, seed=seed)
    stages = {("kmpp", 0): ([assign(points, initial)[1].sum()], duration)}
    for p in (0, *sizes):
        lloyd_initial = initial
        if p:
            run, duration = _timed(
                msls_g, points, initial, p, swaps, seed=_rng(seed, p), checkpoint_steps=(checkpoint,)
            )
            stages[("swap", p)] = run.costs, duration
            lloyd_initial = run.checkpoints[checkpoint]
        run, duration = _timed(lloyd, points, lloyd_initial, updates)
        stages[("lloyd", p)] = run.costs, duration
    return stages


def _write_results(output, comparisons, timings):
    """Write per-step, timing and summary CSV files and return the summary."""
    steps = pd.DataFrame(comparisons)
    phase_times = pd.DataFrame(timings)
    keys = ["dataset", "phase", "p"]
    step_keys = [*keys, "step"]
    endpoints = steps.groupby([*keys, "seed"], sort=False).tail(1)
    summary = endpoints.groupby(step_keys, sort=False).agg(
        repetitions=("seed", "size"),
        author_mean_cost=("author_cost", "mean"),
        group_mean_cost=("group_cost", "mean"),
        max_paired_endpoint_difference=("absolute_cost_difference", "max"),
    )
    summary["mean_cost_relative_error_pct"] = (
        100 * abs(summary.group_mean_cost - summary.author_mean_cost) /
        summary.author_mean_cost.abs().replace(0, np.nan)
    )
    extremes = steps.groupby(keys)["absolute_cost_difference"].max().rename("max_step_difference")
    means = phase_times.groupby(keys)[["author_seconds", "group_seconds"]].mean()
    summary = summary.reset_index().join(extremes, on=keys).join(means, on=keys)
    for name, frame in (
        ("trajectory.csv", steps), ("timings.csv", phase_times), ("comparison.csv", summary)
    ):
        partial = output / f"{name}.part"
        frame.to_csv(partial, index=False)
        partial.replace(output / name)
    return summary


def load_author_code(author_repo, clone=True):
    """Import the authors' unmodified multi_swap_kmpp module from a checkout.

    Parameters
    ----------
    author_repo : str or pathlib.Path
        Folder of the upstream repository.
    clone : bool
        Clone AUTHOR_URL at AUTHOR_COMMIT when the folder is missing.

    Returns
    -------
    module : types.ModuleType
        The imported upstream module. Its source files are not modified.
    commit : str
        The checked-out commit hash.
    """
    author_repo = Path(author_repo)
    if not author_repo.is_dir():
        if not clone:
            raise FileNotFoundError(author_repo)
        author_repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", AUTHOR_URL, str(author_repo)], check=True)
        subprocess.run(
            ["git", "-C", str(author_repo), "checkout", "--quiet", "--detach", AUTHOR_COMMIT], check=True
        )
    commit = subprocess.check_output(["git", "-C", str(author_repo), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(author_repo), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if changes:
        raise ValueError("The upstream checkout must have no tracked changes.")
    spec = importlib.util.spec_from_file_location("original_msls", author_repo / "multi_swap_kmpp.py")
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    return author, commit


def compare_with_author(
    author, commit, *, data_dir, output, datasets=PAPER_DATASETS, fraction=0.01,
    seeds=(2026, 2027, 2028, 2029, 2030), k=25, swap_sizes=(1, 4, 7, 10), swap_rounds=50,
    swaps_before_lloyd=15, lloyd_rounds=10, wandb_mode="disabled",
):
    """Run both implementations on identical inputs and random draws.

    For each dataset and seed, the authors' kmpp, greedy_msls and lloyd run
    first, then the group's kmeans_plusplus, msls_g and lloyd. Both receive
    the same rows, the same first center and the same uniform draws, so
    their cost trajectories should agree up to floating-point rounding.

    Parameters
    ----------
    author, commit
        Output of ``load_author_code``.
    data_dir, output : pathlib.Path
        Raw-data folder and result folder.
    datasets : sequence of str
        Paper datasets to compare.
    fraction : float
        Share of rows in a fixed uniform subsample (seed 718), 0 < fraction <= 1.
        At 1, every row is used in its original order.
    seeds : sequence of int
        Distinct nonnegative experiment seeds.
    k, swap_sizes, swap_rounds, swaps_before_lloyd, lloyd_rounds : int or sequence of int
        Number of centers, swap sizes p, local-search rounds, round whose
        centers start Lloyd, and number of Lloyd updates.
    wandb_mode : str
        'disabled', 'offline' or 'online'.

    Returns
    -------
    pandas.DataFrame
        One row per dataset, phase and p, with both mean costs, the largest
        per-step difference and the mean phase times.
    """
    output = Path(output)
    seeds, swap_sizes = list(seeds), list(swap_sizes)
    if not (
        0 < fraction <= 1 and 1 <= k and 1 <= lloyd_rounds and 1 <= swaps_before_lloyd <= swap_rounds
        and all(seed >= 0 for seed in seeds) and all(1 <= p <= k for p in swap_sizes)
        and len(set(seeds)) == len(seeds) and len(set(swap_sizes)) == len(swap_sizes)
    ):
        raise ValueError("Require valid fractions, distinct seeds and swap sizes, and a valid Lloyd checkpoint.")
    comparison, timings = [], []
    metadata = {
        "author_commit": commit, "k": k, "fraction": fraction,
        "requested_seeds": seeds, "completed": [], "swap_sizes": swap_sizes,
        "swap_rounds": swap_rounds, "swaps_before_lloyd": swaps_before_lloyd,
        "lloyd_rounds": lloyd_rounds, "subsample_seed": 718,
        "platform": platform.platform(), "cpu": platform.processor(),
        "python": platform.python_version(), "numpy": np.__version__,
        "numeric_library_threads": 1, "datasets": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    download_data(data_dir, datasets)
    with threadpool_limits(limits=1):
        for dataset in datasets:
            points, provenance = load_features(dataset, data_dir)
            n = int(len(points) * fraction)
            if n < k:
                raise ValueError(f"{dataset}: sample has {n} rows, fewer than k={k}")
            indices = (
                np.arange(n) if fraction == 1 else
                np.sort(np.random.default_rng(718).choice(len(points), n, replace=False))
            )
            points = points[indices]
            metadata["datasets"][dataset] = {
                **provenance, "sample_rows": n,
                "sample_indices_sha256": sha256(indices.astype("<i8").tobytes()).hexdigest(),
            }
            budgets = (swap_sizes, swap_rounds, swaps_before_lloyd, lloyd_rounds)
            for seed in seeds:
                print(f"{dataset} ({n} rows), seed={seed}: upstream first", flush=True)
                original = _run_author(author, points, k, seed, *budgets)
                group = _run_group(points, k, seed, *budgets)
                for (phase, p), (author_costs, author_time) in original.items():
                    group_costs, group_time = group[(phase, p)]
                    if len(author_costs) != len(group_costs):
                        raise ValueError(f"{dataset} {phase} p={p}: mismatched trajectory lengths")
                    key = {"dataset": dataset, "sample_rows": n, "seed": seed, "phase": phase, "p": p}
                    timings.append({**key, "author_seconds": author_time, "group_seconds": group_time})
                    for step, (author_cost, group_cost) in enumerate(zip(author_costs, group_costs)):
                        comparison.append({
                            **key, "step": step, "author_cost": author_cost, "group_cost": group_cost,
                            "absolute_cost_difference": abs(group_cost - author_cost),
                        })
                summary = _write_results(output, comparison, timings)
                metadata["completed"].append({"dataset": dataset, "seed": seed})
                (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                print(f"{dataset} seed={seed}: completed", flush=True)
    _track(output, metadata, summary, wandb_mode)
    return summary


def _track(output, metadata, summary, mode):
    """Log the matched comparison table and its files to W&B."""
    if mode == "disabled":
        return

    import wandb

    with wandb.init(
        name=f"author-comparison-fraction-{metadata['fraction']:g}",
        project=os.environ.get("WANDB_PROJECT", "multi-swap-kmeans-reproduction"),
        mode=mode, config=metadata, dir=str(output.resolve()),
    ) as run:
        run.log({"comparison": wandb.Table(dataframe=summary)})
        run.summary["max_step_difference"] = float(summary["max_step_difference"].max())
        for filename in ("trajectory.csv", "timings.csv", "comparison.csv", "run.json"):
            run.save(str((output / filename).resolve()), base_path=str(output.resolve()))


def main():
    """Command-line entry point. Run ``python -m src.compare_author --help``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("author_repo", type=Path, help="Upstream checkout, cloned when missing")
    parser.add_argument("--data-dir", default=Path("data"), type=Path)
    parser.add_argument("--output", default=Path("results/author-matched"), type=Path)
    parser.add_argument("--dataset", choices=(*PAPER_DATASETS, "all"), default="all")
    parser.add_argument("--fraction", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--swap-sizes", type=int, nargs="+", default=[1, 4, 7, 10])
    parser.add_argument("--swap-rounds", type=int, default=50)
    parser.add_argument("--swaps-before-lloyd", type=int, default=15)
    parser.add_argument("--lloyd-rounds", type=int, default=10)
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    args = parser.parse_args()
    author, commit = load_author_code(args.author_repo)
    try:
        summary = compare_with_author(
            author, commit, data_dir=args.data_dir, output=args.output,
            datasets=PAPER_DATASETS if args.dataset == "all" else (args.dataset,),
            fraction=args.fraction, seeds=args.seeds, k=args.k, swap_sizes=args.swap_sizes,
            swap_rounds=args.swap_rounds, swaps_before_lloyd=args.swaps_before_lloyd,
            lloyd_rounds=args.lloyd_rounds, wandb_mode=args.wandb_mode,
        )
    except ValueError as error:
        parser.error(str(error))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
