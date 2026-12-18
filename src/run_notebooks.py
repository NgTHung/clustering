"""Run every experiment notebook from a clean kernel and save its outputs."""

import argparse
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "01_swap_rounds", "02_lloyd_refinement", "03_author_comparison",
    "04_sampling_swap_ablation", "05_optdigits",
)


def run_notebook_file(path, timeout=None):
    """Execute one notebook top to bottom in a fresh kernel and overwrite it.

    Parameters
    ----------
    path : pathlib.Path
        The .ipynb file. It runs with its own folder as working directory.
    timeout : int or None
        Per-cell limit in seconds. None means no limit.

    Returns
    -------
    float
        Wall-clock seconds for the whole notebook.
    """
    path = Path(path)
    notebook = nbformat.read(path, as_version=4)
    started = perf_counter()
    client = NotebookClient(
        notebook, timeout=timeout, kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    try:
        client.execute()
    finally:
        # Keep partial outputs, including the traceback, when a cell fails.
        nbformat.write(notebook, path)
    return perf_counter() - started


def build_archive(path):
    """Zip the project dependencies and Python sources for use on Colab.

    Parameters
    ----------
    path : pathlib.Path
        Destination of the archive. Upload it to /content in Colab.

    Returns
    -------
    pathlib.Path
        The written archive.
    """
    files = [ROOT / "requirements.txt", *sorted((ROOT / "src").glob("*.py"))]
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT).as_posix())
    return path


def main():
    """Command-line entry point. Run ``python -m src.run_notebooks --help``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", choices=(*NOTEBOOKS, "all"), default="all")
    parser.add_argument("--archive", type=Path, default=ROOT / "results" / "clustering-colab.zip")
    args = parser.parse_args()
    for name in NOTEBOOKS if args.notebook == "all" else (args.notebook,):
        print(f"Running {name}.ipynb", flush=True)
        seconds = run_notebook_file(ROOT / "notebooks" / f"{name}.ipynb")
        print(f"{name}.ipynb finished in {seconds / 60:.1f} min", flush=True)
    print(build_archive(args.archive))


if __name__ == "__main__":
    main()
