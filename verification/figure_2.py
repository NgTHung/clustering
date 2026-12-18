"""Check complete Figure 2 runs and export paired comparisons and a report plot."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.model import kmeans_plusplus
from src.reproduction import METHODS, PAPER_SEEDS, QUALITY_METRICS, _comparison
from src.compare_author import AUTHOR_COMMIT
from src.data import EXPECTED_SHAPES, load_features
from verification.tracking import log_run

RAW_SHA256 = {
    "kdd-bio": "d36e01999cdb8e3f5005ad909c23060edc28363f590fa7ed664b56f9d6c06a6f",
    "rna": "75b1bfbe14807922822d74265fa8a4418f87bc18a449cf123973373219f22ada",
}


def verify_run(folder, dataset, variant, experiment):
    """Recompute the five-seed summary and check all recorded cost checkpoints."""
    config = json.loads((folder / "run.json").read_text(encoding="utf8"))
    steps = 50 if experiment == "swaps" else 10
    expected = dict(dataset=dataset, preprocessing=variant, k=25, profile="paper",
                    experiment=experiment, seeds=list(PAPER_SEEDS),
                    swap_rounds=50 if experiment == "swaps" else 15,
                    lloyd_rounds=0 if experiment == "swaps" else 10)
    expected["rows"], expected["features"] = EXPECTED_SHAPES[dataset, variant]
    expected["sha256"] = RAW_SHA256[dataset]
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"{folder}: unexpected {key}")
    trajectory = pd.read_csv(folder / "trajectory.csv")
    endpoints = pd.read_csv(folder / "endpoints.csv")
    keys = ["seed", "method"]
    index = pd.MultiIndex.from_product([PAPER_SEEDS, METHODS], names=keys)
    costs = trajectory.pivot(index=keys, columns="step", values="cost").sort_index()
    final = endpoints.set_index(keys).sort_index()
    pd.testing.assert_index_equal(costs.index, index.sort_values())
    pd.testing.assert_index_equal(final.index, costs.index)
    np.testing.assert_array_equal(costs.columns, np.arange(steps + 1))
    if not np.isfinite(costs).all().all() or (costs.diff(axis=1) > 1e-8).any().any():
        raise ValueError(f"{folder}: invalid cost trajectory")
    if not np.isfinite(final[list(QUALITY_METRICS)]).all().all():
        raise ValueError(f"{folder}: missing quality scores")
    np.testing.assert_allclose(costs[steps], final.cost, rtol=1e-11)
    np.testing.assert_allclose(costs[0], final.phase_initial_cost, rtol=1e-11)
    if experiment == "swaps":
        np.testing.assert_allclose(costs[0], final.initial_kmpp_cost, rtol=1e-11)
    else:
        np.testing.assert_allclose(costs.xs("KM++", level="method")[0],
                                   final.xs("KM++", level="method").initial_kmpp_cost, rtol=1e-11)
    baseline = final.xs("KM++", level="method").initial_kmpp_cost
    np.testing.assert_allclose(final.initial_kmpp_cost, baseline.loc[final.index.get_level_values(0)])
    for frame in (trajectory, endpoints):
        np.testing.assert_allclose(frame.normalized_cost, frame.cost / baseline.mean(), rtol=1e-11)
    metric = "normalized_cost" if experiment == "swaps" else "cost"
    curves = trajectory.groupby(["method", "step"], sort=False)[metric].agg(
        mean="mean", std=lambda values: values.std(ddof=0)
    ).reset_index()
    pd.testing.assert_frame_equal(curves, pd.read_csv(folder / "curves.csv"), atol=1e-10)
    summary = _comparison(experiment, dataset, steps, trajectory, endpoints)
    recorded = pd.read_csv(folder / "comparison.csv")
    recorded["paper_source"] = recorded["paper_source"].fillna("")
    pd.testing.assert_frame_equal(summary, recorded,
                                  check_dtype=False, rtol=1e-9, atol=1e-10)
    summary.insert(1, "preprocessing", variant)
    summary.insert(2, "experiment", experiment)
    return costs, summary, config["sha256"]


def verify_author(folder, full):
    """Require every upstream phase, seed and intermediate cost at the pinned revision."""
    config = json.loads((folder / "run.json").read_text(encoding="utf8"))
    if config["author_commit"] != AUTHOR_COMMIT or config["fraction"] != (1 if full else 0.01):
        raise ValueError(f"{folder}: unexpected upstream revision or sample")
    frame = pd.read_csv(folder / "trajectory.csv")
    sizes = (10,) if full else (1, 4, 7, 10)
    seeds = (2026,) if full else PAPER_SEEDS
    expected = []
    for dataset in ("kdd-bio", "rna"):
        if config["datasets"][dataset]["sha256"] != RAW_SHA256[dataset]:
            raise ValueError(f"{folder}: {dataset} checksum mismatch")
        for seed in seeds:
            expected.append((dataset, seed, "kmpp", 0, 0))
            for phase, ps, steps in (("swap", sizes, 50), ("lloyd", (0, *sizes), 10)):
                for p in ps:
                    for step in range(2 if full else steps + 1):
                        expected.append((dataset, seed, phase, p, step))
    keys = ["dataset", "seed", "phase", "p", "step"]
    if sorted(frame[keys].itertuples(index=False, name=None)) != sorted(expected):
        raise ValueError(f"{folder}: incomplete or duplicate comparison steps")
    np.testing.assert_allclose(frame.group_cost, frame.author_cost, rtol=1e-10, equal_nan=False)
    difference = (frame.group_cost - frame.author_cost).abs()
    print(folder.name, difference.groupby(frame.dataset).max())


def log_offline(root):
    """Export one W&B run per notebook, retaining each configuration and seed."""
    for notebook, phase in (("01_swap_rounds", "swaps"), ("02_lloyd_refinement", "lloyd")):
        config = {}
        images = {}
        tables = {key: [] for key in ("comparison", "trajectory", "endpoints", "curves")}
        for dataset, variant in EXPECTED_SHAPES:
            folder = root / "paper" / phase / dataset / variant
            key = f"{dataset}-{variant}"
            config[key] = json.loads((folder / "run.json").read_text(encoding="utf8"))
            for filename, frames in tables.items():
                frame = pd.read_csv(folder / f"{filename}.csv")
                frames.append(frame.assign(dataset=dataset, preprocessing=variant))
            if (folder / "curves.png").exists():
                images[f"curves_{key}"] = folder / "curves.png"
        log_run(root, notebook, {"notebook": notebook, "configurations": config},
                {key: pd.concat(frames, ignore_index=True) for key, frames in tables.items()}, images)

    notebook = "03_author_comparison"
    config = {}
    tables = {key: [] for key in ("comparison", "trajectory", "timings")}
    for protocol in ("author-matched", "author-full-check"):
        folder = root / protocol
        config[protocol] = json.loads((folder / "run.json").read_text(encoding="utf8"))
        for filename, frames in tables.items():
            frame = pd.read_csv(folder / f"{filename}.csv")
            frames.append(frame.assign(protocol=protocol))
    log_run(root, notebook, {"notebook": notebook, "configurations": config},
            {key: pd.concat(frames, ignore_index=True) for key, frames in tables.items()})


def check_lloyd(dataset, data_dir, digest, costs):
    """Compare the ten-update KM++ baseline against sklearn for each starting set."""
    points, info = load_features(dataset, data_dir)
    if info["sha256"] != digest:
        raise ValueError(f"{dataset}: raw input has changed")
    with threadpool_limits(limits=1):
        for seed in PAPER_SEEDS:
            initial = kmeans_plusplus(points, 25, seed=seed)
            model = KMeans(n_clusters=25, init=initial, n_init=1, max_iter=10,
                           tol=0, algorithm="lloyd").fit(points)
            np.testing.assert_allclose(costs.loc[(seed, "KM++"), 10], model.inertia_, rtol=1e-10)


def export(root, data_dir):
    """Validate both protocols before publishing the combined table and plot."""
    summaries = []
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex="row")
    verify_author(root / "author-matched", False)
    verify_author(root / "author-full-check", True)
    for dataset, variant in EXPECTED_SHAPES:
        phases = {}
        for row, experiment in enumerate(("swaps", "lloyd")):
            folder = root / "paper" / experiment / dataset / variant
            costs, summary, digest = verify_run(folder, dataset, variant, experiment)
            phases[experiment] = costs, digest
            summaries.append(summary)
            if variant != "features":
                continue
            ax = axes[row, int(dataset == "rna")]
            if row == 0:
                costs = costs / costs.xs("KM++", level="method")[0].mean()
                ax.set_title(dataset.upper())
            for method in METHODS:
                samples = costs.xs(method, level="method")
                mean, std = samples.mean(), samples.std(ddof=0)
                ax.plot(mean.index, mean, label=method)
                ax.fill_between(mean.index, mean - std, mean + std, alpha=0.12)
            ax.set_xlabel("Swap round" if row == 0 else "Lloyd iteration")
            ax.set_ylabel("Normalized cost" if row == 0 else "Raw cost")
        swaps, first_hash = phases["swaps"]
        lloyd, second_hash = phases["lloyd"]
        if first_hash != second_hash:
            raise ValueError(f"{dataset}: input changed between runs")
        np.testing.assert_allclose(swaps[15], lloyd[0], rtol=1e-11)
        if variant == "features":
            check_lloyd(dataset, data_dir, first_hash, lloyd)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(root / "figure_2.png", dpi=250)
    plt.close(fig)
    pd.concat(summaries).to_csv(root / "figure_2.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args()
    export(args.root, args.data_dir)
    if args.wandb_offline:
        log_offline(args.root)
