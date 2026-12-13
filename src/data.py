"""Load the public benchmark features and generate a local smoke dataset."""

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tarfile import open as open_tar
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from sklearn.datasets import make_blobs

from src.benchmarks import BENCHMARKS, download_benchmark, load_benchmark


KDD_ARCHIVE = "https://www.kdd.org/cupfiles/KDDCupData/2004/data_kddcup04.tar.gz"
RNA_OPENML = "https://www.openml.org/data/v1/download/52254/codrna.sparse_arff"
PAPER_DATASETS = ("kdd-bio", "rna")
PREPROCESSING = ("features", "author")
EXPECTED_SHAPES = {
    ("kdd-bio", "features"): (145751, 74),
    ("kdd-bio", "author"): (145751, 77),
    ("rna", "features"): (488565, 8),
    ("rna", "author"): (487867, 9),
}


def _save_stream(stream, target, expected_size=None):
    """Publish a complete download without sharing temporary files between kernels."""
    with NamedTemporaryFile(dir=target.parent, delete=False) as output:
        partial = Path(output.name)
    try:
        with partial.open("wb") as output:
            copyfileobj(stream, output)
            if expected_size is not None and output.tell() != expected_size:
                raise OSError(f"Incomplete download for {target.name}: expected {expected_size} bytes")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _download(url, path):
    if not path.is_file():
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=90) as stream:
            length = stream.headers.get("Content-Length")
            _save_stream(stream, path, int(length) if length else None)


def download_data(directory, datasets):
    """Download and extract the raw input files that are not yet present.

    Parameters
    ----------
    directory : str or pathlib.Path
        Destination folder. It is created when missing.
    datasets : iterable of str
        Names from PAPER_DATASETS or BENCHMARKS.

    Returns
    -------
    None
    """
    datasets = tuple(datasets)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if "kdd-bio" in datasets and not (directory / "bio_train.dat").is_file():
        archive = directory / "data_kddcup04.tar.gz"
        _download(KDD_ARCHIVE, archive)
        with open_tar(archive, "r:gz") as stream:
            member = next(item for item in stream if item.isfile() and Path(item.name).name == "bio_train.dat")
            with stream.extractfile(member) as input_file:
                _save_stream(input_file, directory / "bio_train.dat")
    if "rna" in datasets:
        _download(RNA_OPENML, directory / "codrna.sparse_arff")
    for dataset in datasets:
        if dataset in BENCHMARKS:
            download_benchmark(dataset, directory)


def _rna_features(path, shape):
    """Read the OpenML 351 sparse ARFF file into a dense matrix.

    Parameters
    ----------
    path : pathlib.Path
        Location of ``codrna.sparse_arff``.
    shape : tuple of int
        Expected ``(rows, 9)`` shape: the class Y followed by X1–X8.

    Returns
    -------
    values : numpy.ndarray
        Dense matrix whose first column is Y. Omitted sparse entries are zero.
    complete : numpy.ndarray of bool
        True for rows that list all nine attributes explicitly.
    """
    values = np.zeros(shape)
    complete = np.zeros(shape[0], dtype=bool)
    with path.open(encoding="utf-8") as stream:
        attributes = []
        for line in stream:
            if line.strip().lower() == "@data":
                break
            if line.strip().lower().startswith("@attribute "):
                attributes.append(line.split()[1].lower())
        if attributes != ["y", *(f"x{i}" for i in range(1, 9))]:
            raise ValueError(f"{path}: expected class Y followed by X1–X8")
        row = 0
        for line in stream:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if not (line.startswith("{") and line.endswith("}")) or row >= shape[0]:
                raise ValueError(f"{path}: malformed ARFF row or unexpected row count")
            pairs = np.fromstring(line[1:-1].replace(",", " "), sep=" ").reshape(-1, 2)
            columns = pairs[:, 0].astype(np.intp)
            if np.any(columns != pairs[:, 0]) or np.any((columns < 0) | (columns >= shape[1])):
                raise ValueError(f"{path}: unexpected attribute index at row {row + 1}")
            values[row, columns] = pairs[:, 1]
            complete[row] = len(columns) == shape[1]
            row += 1
    if row != shape[0]:
        raise ValueError(f"{path}: expected {shape[0]} rows, found {row}")
    return values, complete


def load_features(dataset, directory, preprocessing="features"):
    """Return the min-max scaled matrix and input provenance for dataset.

    Parameters
    ----------
    dataset : str
        A paper dataset, a labeled benchmark or ``"smoke"``. Use
        ``load_benchmark`` to retrieve reference labels as well.
    directory : str or pathlib.Path
        Folder holding the original files from ``download_data``.
    preprocessing : str
        ``"features"`` keeps only the documented attributes: 74 KDD-BIO
        features and RNA X1–X8. ``"author"`` reproduces the inputs behind
        the published raw costs. For RNA it follows ``clean_and_rescale`` in
        the authors' repository: keep the class Y as a column and drop rows
        whose sparse encoding omits a zero. For KDD-BIO it keeps all 77
        columns, including block ID, example ID and class. The authors did
        not publish this step, so this choice is inferred from the costs.

    Returns
    -------
    features : numpy.ndarray
        Matrix with every column scaled to [0, 1]. Constant columns become 0.
    provenance : dict
        Source URL, file checksum, shape and preprocessing description.
    """
    if preprocessing not in PREPROCESSING:
        raise ValueError(f"preprocessing must be one of {PREPROCESSING}")
    if dataset in BENCHMARKS:
        if preprocessing != "features":
            raise ValueError("Author preprocessing is only defined for the paper datasets")
        features, _, provenance = load_benchmark(dataset, directory)
        return features, provenance
    directory = Path(directory)
    if dataset == "smoke":
        features, _ = make_blobs(
            n_samples=750, n_features=8, centers=6, cluster_std=2.5, random_state=718
        )
        source = {"source": "sklearn.make_blobs", "input_seed": 718}
    else:
        filename, url = {
            "kdd-bio": ("bio_train.dat", KDD_ARCHIVE),
            "rna": ("codrna.sparse_arff", RNA_OPENML),
        }[dataset]
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run python -m src.data --dataset {dataset}.")
        if dataset == "kdd-bio":
            # KDD Cup documents columns 1–3 as block ID, example ID, and class.
            columns = range(77) if preprocessing == "author" else range(3, 77)
            features = np.loadtxt(path, usecols=columns)
        else:
            values, complete = _rna_features(path, (488565, 9))
            features = values[complete] if preprocessing == "author" else values[:, 1:]
        if features.shape != EXPECTED_SHAPES[dataset, preprocessing] or not np.isfinite(features).all():
            raise ValueError(
                f"{path}: expected finite values of shape {EXPECTED_SHAPES[dataset, preprocessing]}, "
                f"found {features.shape}"
            )
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        source = {"source": url, "input_file": filename, "sha256": digest.hexdigest()}

    features = np.ascontiguousarray(features, dtype=np.float64)
    minima = features.min(axis=0)
    ranges = features.max(axis=0) - minima
    features -= minima
    features /= np.where(ranges > 0, ranges, 1.0)
    return features, {
        **source,
        "rows": len(features),
        "features": features.shape[1],
        "preprocessing": preprocessing,
        "scaling": "per-column min-max on the full input, constant columns mapped to zero",
    }


def main():
    """Download selected input files and validate their feature dimensions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    groups = {
        "paper": PAPER_DATASETS,
        "benchmarks": tuple(BENCHMARKS),
        "all": (*PAPER_DATASETS, *BENCHMARKS),
    }
    parser.add_argument(
        "--dataset", choices=(*groups, *groups["all"]), default="paper",
        help="Select a dataset or a group (default: paper)",
    )
    args = parser.parse_args()
    datasets = groups.get(args.dataset, (args.dataset,))
    download_data(args.directory, datasets)
    for dataset in datasets:
        _, provenance = load_features(dataset, args.directory)
        print(f"{dataset}: {provenance}")


if __name__ == "__main__":
    main()
