"""Experiment protocols and outputs for the two rows of Figure 2."""

import importlib.metadata
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from threadpoolctl import threadpool_limits

from src.data import PAPER_DATASETS, PREPROCESSING, download_data, load_features
from src.model import assign, kmeans_plusplus, lloyd, msls_g


P_VALUES = (0, 1, 4, 7, 10)
METHODS = ("KM++", *(f"MSLS-G p={p}" for p in P_VALUES[1:]))
PAPER_SEEDS = (2026, 2027, 2028, 2029, 2030)
EVALUATION_SEED = 314159
SILHOUETTE_SAMPLE_SIZE = 2000
QUALITY_METRICS = ("silhouette", "davies_bouldin", "calinski_harabasz")

# Figure 2, page 10 of arXiv v2. Endpoint plots were read to 0.01
# (upper row) and about 50 cost units (lower row). Timings are printed values.
FIGURE_2 = {
    "kdd-bio": {
        "normalized_cost": (1.0, 0.89, 0.83, 0.82, 0.81),
        "lloyd_cost": (34900, 34800, 34700, 34700, 34650),
        "swap_seconds": (None, 0.03, 0.05, 0.08, 0.13),
        "lloyd_seconds": 0.19,
    },
    "rna": {
        "normalized_cost": (1.0, 0.80, 0.74, 0.72, 0.71),
        "lloyd_cost": (22550, 22000, 21550, 21450, 21500),
        "swap_seconds": (None, 0.12, 0.23, 0.32, 0.43),
        "lloyd_seconds": 0.56,
    },
}


def _cluster_quality(points, centers, sample):
    labels, _ = assign(points, centers)
    label_count = np.unique(labels).size
    if not 2 <= label_count < len(labels):
        return dict.fromkeys(QUALITY_METRICS, np.nan)

    sampled_labels = labels[sample]
    silhouette = np.nan
    if 2 <= np.unique(sampled_labels).size < len(sampled_labels):
        silhouette = silhouette_score(points[sample], sampled_labels)
    return {
        "silhouette": silhouette,
        "davies_bouldin": davies_bouldin_score(points, labels),
        "calinski_harabasz": calinski_harabasz_score(points, labels),
    }


def _comparison(experiment, dataset, steps, trajectory, endpoints):
    """Return group summaries and absolute relative deviations from Figure 2."""
    rows = []
    reference = FIGURE_2.get(dataset)
    for i, method in enumerate(METHODS):
        endpoint = endpoints[endpoints["method"] == method]
        method_steps = trajectory[trajectory["method"] == method]
        metrics = (
            {"normalized_cost": (endpoint["normalized_cost"], "normalized_cost", i)}
            if experiment == "swaps"
            else {"cost": (endpoint["cost"], "lloyd_cost", i)}
        )
        if experiment == "lloyd" or i > 0:
            time_by_seed = method_steps[method_steps["step"] > 0].groupby("seed")["step_seconds"].mean()
            reference_time = "swap_seconds" if experiment == "swaps" else "lloyd_seconds"
            metrics["seconds_per_step"] = (time_by_seed, reference_time, i)
        metrics.update({metric: (endpoint[metric], None, i) for metric in QUALITY_METRICS})
        for metric, (values, reference_key, index) in metrics.items():
            paper = np.nan
            source = ""
            if reference and reference_key:
                if reference_key == "lloyd_seconds":
                    # Figure 2 prints one Lloyd reference per dataset, not one per seeder.
                    if index == 0:
                        paper = reference[reference_key]
                        source = "Figure 2, printed mean Lloyd-iteration time"
                else:
                    paper = reference[reference_key][index]
                    source = (
                        "Figure 2, printed time" if metric == "seconds_per_step"
                        else "Figure 2, normalization baseline" if experiment == "swaps" and index == 0
                        else "Figure 2, approximate mean curve endpoint"
                    )
            mean = values.mean()
            rows.append({
                "dataset": dataset,
                "method": method,
                "checkpoint": steps,
                "metric": metric,
                "group_mean": mean,
                "group_std": values.std(ddof=0),
                "paper_value": paper,
                "relative_error_pct": 100 * abs(mean - paper) / abs(paper) if pd.notna(paper) and paper else np.nan,
                "absolute_error_if_paper_zero": abs(mean) if paper == 0 else np.nan,
                "paper_source": source,
            })
    return pd.DataFrame(rows)


def plot_curves(dataset, experiment, curves, preprocessing="features"):
    """Plot the mean cost curve with a one-standard-deviation band per method.

    Parameters
    ----------
    dataset, experiment, preprocessing : str
        Labels for the title and axes. experiment is 'swaps' or 'lloyd'.
    curves : pandas.DataFrame
        Columns method, step, mean and std, as returned by ``run_dataset``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. Jupyter and Colab display it inline.
    """
    fig, ax = plt.subplots(figsize=(7.4, 4.0), layout="constrained")
    _draw_curves(ax, curves, experiment, f"{dataset.upper()}, {preprocessing} preprocessing")
    return fig


def plot_grid(results, experiment):
    """Plot every (dataset, preprocessing) result in one grid of panels.

    Parameters
    ----------
    results : dict
        Output of ``run_notebook``.
    experiment : str
        'swaps' or 'lloyd'.

    Returns
    -------
    matplotlib.figure.Figure
        Rows are preprocessing variants and columns are datasets.
    """
    datasets = list(dict.fromkeys(dataset for dataset, _ in results))
    variants = list(dict.fromkeys(variant for _, variant in results))
    fig, axes = plt.subplots(
        len(variants), len(datasets), figsize=(6.4 * len(datasets), 3.8 * len(variants)),
        squeeze=False, layout="constrained",
    )
    for (dataset, variant), result in results.items():
        ax = axes[variants.index(variant), datasets.index(dataset)]
        _draw_curves(ax, result["curves"], experiment, f"{dataset.upper()}, {variant} preprocessing")
    # Closing avoids a second copy from Jupyter's inline backend. The figure still renders.
    plt.close(fig)
    return fig


def _draw_curves(ax, curves, experiment, title):
    """Draw the mean ± one standard deviation curve of every method on ax."""
    for method in METHODS:
        series = curves[curves["method"] == method]
        mean, std = series["mean"], series["std"]
        ax.plot(series["step"], mean, label=method)
        ax.fill_between(series["step"], mean - std, mean + std, alpha=0.12)
    ax.set(
        title=f"{title} · mean ± std over seeds",
        xlabel="Local-search rounds" if experiment == "swaps" else "Lloyd iterations",
        ylabel="Cost / mean initial KM++ cost" if experiment == "swaps" else "Squared-distance cost",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize="small")


def _track(directory, config, curves, comparison, mode):
    """Log one run's curves, endpoint summary and output files to W&B."""
    if mode == "disabled":
        return

    import wandb

    with wandb.init(
        name=f"{config['experiment']}-{config['dataset']}-{config['preprocessing']}",
        project=os.environ.get("WANDB_PROJECT", "multi-swap-kmeans-reproduction"),
        mode=mode,
        config=config,
        dir=str(directory.resolve()),
    ) as run:
        for step, block in curves.groupby("step"):
            run.log({
                f"{row.method}/{field}": getattr(row, field)
                for row in block.itertuples()
                for field in ("mean", "std")
            }, step=int(step))
        for row in comparison.itertuples():
            for field in ("group_mean", "relative_error_pct"):
                value = getattr(row, field)
                if np.isfinite(value):
                    run.summary[f"{row.method}/{row.metric}/{field}"] = value
        for filename in ("trajectory.csv", "endpoints.csv", "comparison.csv", "curves.csv", "run.json", "curves.png"):
            run.save(str((directory / filename).resolve()), base_path=str(directory.resolve()))
        run_url = run.url if mode == "online" else ""
        (directory / "wandb-run.txt").write_text(f"{run.id}\n{run_url}\n", encoding="utf-8")


def run_dataset(experiment, dataset, *, profile, data_dir, output_dir, wandb_mode, preprocessing="features"):
    """Run one Figure 2 protocol with paired seeds and write its results.

    Parameters
    ----------
    experiment : str
        'swaps' for the upper row of Figure 2, 'lloyd' for the lower row.
    dataset : str
        'kdd-bio', 'rna' or 'smoke'.
    profile : str
        'paper' for k = 25, five seeds and the paper budgets, or 'smoke'
        for a quick check with smaller budgets.
    data_dir, output_dir : pathlib.Path
        Folder with the raw files, and root folder for result files.
    wandb_mode : str
        'disabled', 'offline' or 'online'.
    preprocessing : str
        'features' or 'author'. See ``src.data.load_features``.

    Returns
    -------
    dict
        comparison (paper versus group table), curves (mean and std per
        step), endpoints (one row per seed and method), config (run
        settings) and directory (folder with the CSV files, plot and run.json).
    """
    if experiment not in {"swaps", "lloyd"} or profile not in {"paper", "smoke"}:
        raise ValueError("Use experiment 'swaps' or 'lloyd' and profile 'paper' or 'smoke'")
    k, seeds, swap_budget, lloyd_budget = (
        (25, PAPER_SEEDS, 50, 10) if profile == "paper" else (12, PAPER_SEEDS[:2], 6, 4)
    )
    steps = swap_budget if experiment == "swaps" else lloyd_budget
    swaps_before_lloyd = 15 if profile == "paper" else 3
    points, provenance = load_features(dataset, data_dir, preprocessing)
    sample = np.random.default_rng(EVALUATION_SEED).choice(
        len(points), size=min(SILHOUETTE_SAMPLE_SIZE, len(points)), replace=False
    )
    directory = Path(output_dir) / profile / experiment / dataset / preprocessing
    directory.mkdir(parents=True, exist_ok=True)
    trajectory_rows, endpoint_rows = [], []
    with threadpool_limits(limits=1):
        for seed in seeds:
            started = perf_counter()
            initial = kmeans_plusplus(points, k, seed=seed)
            seeding_seconds = perf_counter() - started
            _, initial_distances = assign(points, initial)
            initial_cost = initial_distances.sum()
            for p, method in zip(P_VALUES, METHODS):
                swap = None
                if p > 0:
                    rounds = swap_budget if experiment == "swaps" else swaps_before_lloyd
                    swap_rng = np.random.default_rng(np.random.SeedSequence([seed, p]))
                    swap = msls_g(points, initial, p, rounds, seed=swap_rng)
                centers = initial if swap is None else swap.centers
                run = lloyd(points, centers, lloyd_budget) if experiment == "lloyd" else swap
                costs = run.costs if run is not None else np.repeat(initial_cost, steps + 1)
                seconds = run.seconds if run is not None else np.full(steps, np.nan)
                flags = run.accepted if run is not None and run.accepted is not None else [None] * steps
                trial_metadata = {"dataset": dataset, "seed": seed, "method": method, "p": p}
                for step, (cost, duration, accepted) in enumerate(zip(costs, [np.nan, *seconds], [None, *flags])):
                    trajectory_rows.append({
                        **trial_metadata, "step": step, "cost": cost,
                        "step_seconds": duration, "accepted_swap": accepted,
                    })
                final_centers = initial if run is None else run.centers
                endpoint_rows.append({
                    **trial_metadata,
                    "initial_kmpp_cost": initial_cost,
                    "phase_initial_cost": costs[0],
                    "cost": costs[-1],
                    "kmpp_seconds": seeding_seconds,
                    "swap_seconds": 0 if swap is None else swap.seconds.sum(),
                    "lloyd_seconds": run.seconds.sum() if experiment == "lloyd" else 0,
                    "accepted_swaps": 0 if swap is None else int(swap.accepted.sum()),
                    **_cluster_quality(points, final_centers, sample),
                })
            print(f"{experiment} {dataset} seed={seed} completed in {perf_counter() - started:.1f}s", flush=True)

    trajectory = pd.DataFrame(trajectory_rows)
    endpoints = pd.DataFrame(endpoint_rows)
    denominator = endpoints.loc[endpoints["p"] == 0, "initial_kmpp_cost"].mean()
    for frame in (trajectory, endpoints):
        frame["normalized_cost"] = frame["cost"] / denominator
    metric = "normalized_cost" if experiment == "swaps" else "cost"
    curves = trajectory.groupby(["method", "step"], sort=False)[metric].agg(
        mean="mean", std=lambda values: values.std(ddof=0)
    ).reset_index()
    comparison = _comparison(experiment, dataset, steps, trajectory, endpoints)
    config = {
        **provenance,
        "experiment": experiment, "dataset": dataset, "profile": profile, "k": k,
        "preprocessing": preprocessing,
        "p_values": P_VALUES, "seeds": seeds, "swap_rounds": swap_budget if experiment == "swaps" else swaps_before_lloyd,
        "lloyd_rounds": lloyd_budget if experiment == "lloyd" else 0,
        "normalization_denominator": denominator, "silhouette_sample_size": len(sample),
        "silhouette_sample_seed": EVALUATION_SEED, "threads": 1, "wandb_mode": wandb_mode,
        "platform": platform.platform(), "cpu": platform.processor(), "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib")
        },
    }
    # Replacing files preserves the snapshots linked by older W&B runs.
    with TemporaryDirectory(dir=directory) as staging:
        staging = Path(staging)
        for name, frame in (
            ("trajectory", trajectory), ("endpoints", endpoints), ("comparison", comparison), ("curves", curves)
        ):
            frame.to_csv(staging / f"{name}.csv", index=False)
        (staging / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        figure = plot_curves(dataset, experiment, curves, preprocessing)
        figure.savefig(staging / "curves.png", dpi=180)
        plt.close(figure)
        for path in staging.iterdir():
            path.replace(directory / path.name)
    _track(directory, config, curves, comparison, wandb_mode)
    return {
        "comparison": comparison, "curves": curves, "endpoints": endpoints,
        "config": config, "directory": directory,
    }


def notebook_settings():
    """Return the notebook configuration after applying environment overrides.

    The defaults run the full paper protocol on both datasets with both
    preprocessing variants and record offline W&B runs. CLUSTERING_PROFILE
    ('paper' or 'smoke'), CLUSTERING_DATASET ('all', 'kdd-bio' or 'rna'),
    CLUSTERING_PREPROCESSING ('all', 'features' or 'author'), WANDB_MODE,
    CLUSTERING_DATA_DIR and CLUSTERING_OUTPUT_DIR replace the defaults.

    Returns
    -------
    dict
        profile, datasets, preprocessing, wandb_mode, data_dir and output_dir.
    """
    root = Path(__file__).resolve().parents[1]
    profile = os.environ.get("CLUSTERING_PROFILE", "paper")
    dataset = os.environ.get("CLUSTERING_DATASET", "all")
    variant = os.environ.get("CLUSTERING_PREPROCESSING", "all")
    if profile not in {"smoke", "paper"}:
        raise ValueError("CLUSTERING_PROFILE must be 'smoke' or 'paper'")
    if dataset not in {"all", *PAPER_DATASETS} or variant not in {"all", *PREPROCESSING}:
        raise ValueError("Unknown CLUSTERING_DATASET or CLUSTERING_PREPROCESSING")
    wandb_mode = os.environ.get("WANDB_MODE", "offline" if profile == "paper" else "disabled")
    if wandb_mode not in {"disabled", "offline", "online"}:
        raise ValueError("WANDB_MODE must be 'disabled', 'offline', or 'online'")
    smoke = profile == "smoke"
    return {
        "profile": profile,
        "datasets": ("smoke",) if smoke else PAPER_DATASETS if dataset == "all" else (dataset,),
        "preprocessing": ("features",) if smoke else PREPROCESSING if variant == "all" else (variant,),
        "wandb_mode": wandb_mode,
        "data_dir": Path(os.environ.get("CLUSTERING_DATA_DIR", root / "data")),
        "output_dir": Path(os.environ.get("CLUSTERING_OUTPUT_DIR", root / "results")),
    }


def run_notebook(experiment, settings):
    """Download missing inputs, then run one experiment for every configuration.

    Parameters
    ----------
    experiment : str
        'swaps' or 'lloyd'.
    settings : dict
        Output of ``notebook_settings``.

    Returns
    -------
    dict
        Maps (dataset, preprocessing) to the result of ``run_dataset``.
    """
    if settings["profile"] == "paper":
        download_data(settings["data_dir"], settings["datasets"])
    return {
        (dataset, preprocessing): run_dataset(
            experiment, dataset, profile=settings["profile"], data_dir=settings["data_dir"],
            output_dir=settings["output_dir"], wandb_mode=settings["wandb_mode"],
            preprocessing=preprocessing,
        )
        for dataset in settings["datasets"]
        for preprocessing in settings["preprocessing"]
    }


def summary_table(results, metrics):
    """Stack the paper-versus-group rows for the given metrics.

    Parameters
    ----------
    results : dict
        Output of ``run_notebook``.
    metrics : sequence of str
        Metric names to keep, such as ('cost',) or QUALITY_METRICS.

    Returns
    -------
    pandas.DataFrame
        One row per dataset, preprocessing, method and metric.
    """
    table = pd.concat(
        [result["comparison"].assign(preprocessing=key[1]) for key, result in results.items()],
        ignore_index=True,
    )
    columns = ["dataset", "preprocessing", "method", "metric", "group_mean", "group_std",
               "paper_value", "relative_error_pct"]
    return table.loc[table["metric"].isin(metrics), columns].reset_index(drop=True)
