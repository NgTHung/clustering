"""Labeled benchmarks for the ablation and new-dataset experiments."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.preprocessing import MinMaxScaler


SIPU = (
    "https://raw.githubusercontent.com/gagolews/clustering-data-v1/"
    "1f187014a812470156d0c7443c33adc077b8c130/sipu/"
)
UCI = "https://archive.ics.uci.edu/static/public/"
UCI_ARCHIVES = {
    "segmentation": (
        UCI + "50/image+segmentation.zip", ("segmentation.data", "segmentation.test"),
    ),
    "optdigits": (
        UCI + "80/optical+recognition+of+handwritten+digits.zip", ("optdigits.tra", "optdigits.tes"),
    ),
}
# Expected rows, feature count and number of reference groups.
BENCHMARKS = {
    "a1": (3000, 2, 20),
    "a2": (5250, 2, 35),
    "a3": (7500, 2, 50),
    "unbalance": (6500, 2, 8),
    "segmentation": (2310, 19, 7),
    "optdigits": (5620, 64, 10),
}
CHECKSUMS = {
    "a1.data.gz": "78fa5df93f95249e58e3ec7408c9889d738da4d1da89813ed2dee3c7b5a713c4",
    "a1.labels0.gz": "991542b1d7753c070b868b682227c50fe7c7d1cb37fd692e04beaeebb8dc3281",
    "a2.data.gz": "cd2c541fa80064119e59d3a386fbb46c8c5e290da1b54be5471a08695a2179f7",
    "a2.labels0.gz": "9c4857d21c7f97d7b05d5d93fbb24e91c60712c1c5e26cc2e960d2416844f393",
    "a3.data.gz": "f6f9d0fc400876d11e495b80f2e4be9a030a89425ddd7437a83d7274d40dd3da",
    "a3.labels0.gz": "8f5c7bfca7c7de8d296563f41778f6ec828585e22ac8bb92ed92be4f53922afa",
    "unbalance.data.gz": "8fbc2ea0b2a7e569918d6083790838080671fbd00b51f8fb90c0fd43044284bb",
    "unbalance.labels0.gz": "3f2f56e71f0037c2d6fa3c65974d49532909bf588e471bbc4bd1c71119f6ffd6",
    "segmentation.zip": "db4297f9a7d6acfe63495452118bdeff9c0d0eab14c75bd0ee7678f79f488914",
    "optdigits.zip": "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
}


def _sources(dataset):
    """Map local filenames to the original data and reference label URLs."""
    if dataset not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {dataset}")
    if dataset in UCI_ARCHIVES:
        return {f"{dataset}.zip": UCI_ARCHIVES[dataset][0]}
    return {f"{dataset}.{ext}.gz": f"{SIPU}{dataset}.{ext}.gz" for ext in ("data", "labels0")}


def _verify(path, contents):
    """Reject damaged cached inputs or changed upstream files."""
    if sha256(contents).hexdigest() != CHECKSUMS[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the source or remove a corrupt cached file.")


def download_benchmark(dataset, directory):
    """Cache one benchmark's verified raw files in directory, returning None."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, url in _sources(dataset).items():
        path = directory / name
        if path.is_file():
            _verify(path, path.read_bytes())
            continue
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=90) as response:
            contents = response.read()
        _verify(path, contents)
        with TemporaryDirectory(dir=directory) as staging:
            temp = Path(staging) / name
            temp.write_bytes(contents)
            temp.replace(path)


def _read_uci(dataset, path):
    """Join train then test for unsupervised analysis, keeping labels separate."""
    segmentation = dataset == "segmentation"
    parts = []
    with ZipFile(path) as archive:
        for name in UCI_ARCHIVES[dataset][1]:
            with archive.open(name) as stream:
                parts.append(np.loadtxt(stream, delimiter=",", dtype=str, skiprows=5 if segmentation else 0))
    rows = np.vstack(parts)
    if segmentation:
        return rows[:, 1:].astype(float), rows[:, 0]
    return rows[:, :-1].astype(float), rows[:, -1].astype(int)


def load_benchmark(dataset, directory="data"):
    """Load a cached benchmark by name from directory without network access.

    Return (X, y, provenance). X is a contiguous min-max scaled float64
    matrix. y contains zero-based evaluation labels. The provenance records
    original label values in index order, dimensions and verified input files.
    """
    directory = Path(directory)
    inputs = []
    for name, url in _sources(dataset).items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run python -m src.data --dataset {dataset}.")
        _verify(path, path.read_bytes())
        inputs.append({"input_file": name, "source": url, "sha256": CHECKSUMS[name]})
    if dataset in UCI_ARCHIVES:
        features, labels = _read_uci(dataset, directory / f"{dataset}.zip")
    else:
        features = np.loadtxt(directory / f"{dataset}.data.gz")
        labels = np.loadtxt(directory / f"{dataset}.labels0.gz", dtype=int)
    classes, y = np.unique(labels, return_inverse=True)
    n, d, k = BENCHMARKS[dataset]
    if features.shape != (n, d) or not np.isfinite(features).all():
        raise ValueError(f"{dataset}: expected finite features of shape {(n, d)}, found {features.shape}")
    if labels.shape != (n,) or len(classes) != k:
        raise ValueError(f"{dataset}: expected {n} labels covering {k} groups")
    X = np.ascontiguousarray(MinMaxScaler().fit_transform(features))
    return X, y, {
        "dataset": dataset,
        "inputs": inputs,
        "rows": n,
        "features": d,
        "k": k,
        "classes": classes.tolist(),
        "preprocessing": "features",
        "scaling": "per-column min-max on the full input, constant columns mapped to zero",
    }
