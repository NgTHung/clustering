"""Verify the paper outputs of notebooks 04 and 05 before offline tracking."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ablation import DATASETS, SEEDS, VARIANTS
from src.benchmarks import BENCHMARKS, CHECKSUMS
from src.data import EXPECTED_SHAPES
from src.reproduction import QUALITY_METRICS
from verification.figure_2 import RAW_SHA256


def _coverage(frame, **levels):
    """Require exactly one row per combination of the supplied key columns."""
    expected = pd.MultiIndex.from_product(levels.values(), names=levels.keys())
    actual = frame.set_index(list(levels)).index
    pd.testing.assert_index_equal(actual.sort_values(), expected.sort_values())


def _finite(frame, columns):
    if not np.isfinite(frame[list(columns)]).all().all():
        raise ValueError(f"Missing or nonfinite values in {columns}")


def _check_input(info, name):
    if name in BENCHMARKS:
        n, d, k = BENCHMARKS[name]
        digests = {item["input_file"]: item["sha256"] for item in info["inputs"]}
        expected = {key: value for key, value in CHECKSUMS.items() if key.split(".")[0] == name}
        if digests != expected:
            raise ValueError(f"Unexpected input checksums for {name}")
    else:
        n, d = EXPECTED_SHAPES[name, "features"]
        k = 25
        if info["sha256"] != RAW_SHA256[name]:
            raise ValueError(f"Unexpected input checksum for {name}")
    if (info["rows"], info["features"], info["k"], info["preprocessing"]) != (n, d, k, "features"):
        raise ValueError(f"Unexpected dimensions or preprocessing for {name}")


def verify_digits(config, ends):
    """Validate the full Optdigits manifest, budgets and paired endpoint table."""
    seeds = list(range(2026, 2056))
    _check_input(config, "optdigits")
    if (config["profile"], config["seeds"], config["updates"], config["rounds"],
            config["evaluation_seed"], config["silhouette_sample_size"]) != (
        "paper", seeds, 10, 50, 314159, 2000
    ):
        raise ValueError("Expected the full Optdigits profile")
    arms = {"KM++": (0, 0), "SSLS-rounds": (1, 50), "SSLS-draws": (1, 350), "MSLS-G": (7, 50)}
    _coverage(ends, seed=seeds, method=arms.keys())
    _finite(ends, ["initial", "before_lloyd", "cost", "acc", "nmi", "ari", *QUALITY_METRICS])
    for method, (p, rounds) in arms.items():
        subset = ends[ends.method == method]
        if not subset[["p", "rounds", "draws"]].eq([p, rounds, p * rounds]).all().all():
            raise ValueError(f"Unexpected candidate budget for {method}")
    if not ends.groupby("seed").initial.nunique().eq(1).all():
        raise ValueError("Unpaired KM++ starts")
    if (ends.cost > ends.before_lloyd + 1e-8).any() or (ends.before_lloyd > ends.initial + 1e-8).any():
        raise ValueError("Cost increased")
    costs = ends.pivot(index="seed", columns="method", values="before_lloyd")
    np.testing.assert_allclose(costs["KM++"], ends.groupby("seed").initial.first())
    if (costs["SSLS-draws"] > costs["SSLS-rounds"] + 1e-8).any():
        raise ValueError("Extending SSLS increased cost")


def verify_ablation(config, ends, trajectory, matched, effects):
    """Verify full inputs, paired effects, checkpoints and equal-time endpoints.

    Accept the run manifest and four CSV tables. Return a per-seed table
    of normalized round-50 costs and independently recomputed effects.
    """
    checkpoints = [0, 10, 25, 40]
    if (config["profile"], config["seeds"], config["p"], config["rounds"],
            config["updates"], config["checkpoints"], config["evaluation_seed"]) != (
        "paper", list(SEEDS), 7, 50, 10, checkpoints, 314159
    ):
        raise ValueError("Expected the full ablation profile")
    for name in DATASETS:
        info = config["datasets"][name]
        _check_input(info, name)
        if info["used_rows"] != info["rows"]:
            raise ValueError(f"Subsampled input for {name}")
    paired = dict(dataset=DATASETS.keys(), seed=SEEDS)
    keys = [*paired, "variant"]
    _coverage(trajectory, **paired, variant=VARIANTS, step=range(1, 51))
    _coverage(matched, **paired, variant=VARIANTS, state=checkpoints)
    _coverage(effects, **paired)
    search = ends[ends.phase == "search"]
    final = ends[ends.phase == "lloyd"]
    _coverage(search, **paired, variant=VARIANTS)
    _coverage(final, **paired, variant=(*VARIANTS, "KM++"))
    if len(ends) != 216 or not ends.groupby(list(paired)).initial.nunique().eq(1).all():
        raise ValueError("Unexpected endpoints or unpaired starts")
    _finite(ends, ["cost", "initial", *QUALITY_METRICS])
    _finite(ends[ends.dataset.isin(BENCHMARKS)], ["acc", "ari", "nmi"])
    _finite(trajectory, ["cost", "normalized", "seconds", "effective", "unique"])
    _finite(matched, ["joint", "sequential", "delta"])
    trace = trajectory.sort_values(keys + ["step"])
    grouped = trace.groupby(keys)
    if ((grouped.cost.diff() > 1e-8).any() or (grouped.seconds.diff() < 0).any()
            or not trace.draws.eq(7 * trace.step).all()
            or not trace.unique.between(0, 7).all()
            or not trace.effective.between(0, trace.unique).all()):
        raise ValueError("Invalid ablation trajectory")
    last = search.set_index(keys).sort_index()
    np.testing.assert_allclose(grouped.cost.last(), last.cost)
    np.testing.assert_allclose(grouped.seconds.last(), last.seconds)
    trace = trace.join(last[["initial", "budget"]], on=keys)
    np.testing.assert_allclose(trace.normalized, trace.cost / trace.initial)
    if (trace.normalized > 1 + 1e-10).any():
        raise ValueError("Search cost exceeds KM++")
    trace["before"] = trace.groupby(keys).cost.shift().fillna(trace.initial)
    replay = matched.assign(step=matched.state + 1).merge(
        trace, on=keys + ["step"], validate="one_to_one"
    )
    np.testing.assert_allclose(replay.cost, np.where(replay.variant.str.endswith("J"),
                                                     replay.joint, replay.sequential))
    np.testing.assert_allclose(replay.delta, (replay.sequential - replay.joint) / replay.before,
                               atol=1e-12)
    refined = final.set_index(keys).cost
    baseline = refined.xs("KM++", level="variant")
    aligned = last.join(baseline.rename("baseline"), on=list(paired))
    gain = last.initial - last.cost
    ratio = (aligned.baseline - refined.reindex(last.index)) / gain.where(gain > 1e-12 * last.initial)
    if (refined.reindex(last.index) > last.cost + 1e-8).any():
        raise ValueError("Lloyd increased a search endpoint cost")
    np.testing.assert_allclose(final.set_index(keys).retention.reindex(last.index), ratio,
                               atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(last.budget, last.groupby(level=[0, 1]).seconds.transform("min"))
    at_time = trace[trace.seconds <= trace.budget].groupby(keys).normalized.last()
    np.testing.assert_allclose(last.equal_time_cost, at_time.reindex(last.index, fill_value=1.0))
    costs = (last.cost / last.initial).unstack()
    d, s, u, v = (costs[key] for key in VARIANTS)
    costs["sampling"] = (u + v - d - s) / 2
    costs["joint"] = (s + v - d - u) / 2
    costs["interaction"] = (s - d) - (v - u)
    cols = ["sampling", "joint", "interaction"]
    np.testing.assert_allclose(costs[cols], effects.set_index(list(paired)).sort_index()[cols], atol=1e-12)
    return costs.reset_index()


def verify(root):
    """Read full experiment files from root and return checked tables by experiment."""
    tables = {}
    for name in ("ablation", "optdigits"):
        folder = root / name / "paper"
        config = json.loads((folder / "run.json").read_text(encoding="utf8"))
        names = ["endpoints"]
        if name == "ablation":
            names.extend(["trajectory", "matched", "effects"])
        frames = {key: pd.read_csv(folder / f"{key}.csv") for key in names}
        if name == "ablation":
            frames["paired"] = verify_ablation(config, frames["endpoints"], frames["trajectory"],
                                               frames["matched"], frames["effects"])
        else:
            verify_digits(config, frames["endpoints"])
        tables[name] = config, frames
    digits = tables["optdigits"][1]["endpoints"]
    ablation = tables["ablation"][1]["endpoints"]
    for method, variant in (("KM++", "KM++"), ("MSLS-G", "DJ")):
        a = ablation[(ablation.dataset == "optdigits") & (ablation.variant == variant)
                     & (ablation.phase == "lloyd")].set_index("seed").sort_index()
        b = digits[(digits.method == method) & digits.seed.isin(SEEDS)].set_index("seed").sort_index()
        cols = ["initial", "cost", "acc", "ari", "nmi", *QUALITY_METRICS]
        np.testing.assert_allclose(a[cols], b[cols], rtol=1e-10)
    return tables


def log_offline(root, tables):
    """Write verified tables to two local W&B runs under root without publishing."""
    import wandb

    for name, (config, frames) in tables.items():
        with wandb.init(project="clustering-reproduction", mode="offline", dir=str(root.resolve()),
                        name=name, config=config, save_code=False) as run:
            for key, frame in frames.items():
                run.log({key: wandb.Table(dataframe=frame.astype(object).where(frame.notna(), None))})
            if name == "ablation":
                plot = root / name / "paper" / "convergence.png"
                if plot.exists():
                    run.log({"convergence": wandb.Image(str(plot))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args()
    verified = verify(args.root)
    verified["ablation"][1]["paired"].to_csv(args.root / "ablation_paired.csv", index=False)
    trace = verified["ablation"][1]["trajectory"]
    curve = trace.groupby(["step", trace.variant.str[0]]).normalized.mean().unstack()
    curve.loc[0] = 1.0
    curve.sort_index().to_csv(args.root / "sampling_curve.csv", float_format="%.8f")
    print("Verified 96 searches, 24 paired starts and 120 Optdigits endpoints.")
    if args.wandb_offline:
        log_offline(args.root, verified)
