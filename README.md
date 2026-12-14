# Clustering and Applications

This project studies *Multi-Swap k-Means++* by Lorenzo Beretta, Vincent
Cohen-Addad, Silvio Lattanzi, and Nikos Parotsidis (NeurIPS 2023). The report
uses the revised [arXiv v2](https://arxiv.org/abs/2309.16384v2), dated
October 25, 2024. The [original PDF](paper/paper.pdf) is an unchanged copy
of that version, shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The report draft is [Report.pdf](Report.pdf). The LaTeX entry point is
[report/Report.tex](report/Report.tex), with one source file per section under
[`report/sections/`](report/sections/) and BibTeX entries in
[report/references.bib](report/references.bib).

## Reproduce the experiments

Each experiment has its own Jupyter notebook (`.ipynb`) with a markdown
cell before every step and the outputs of a clean run. Open it in Google
Colab or Jupyter. Molab has a waitlist, so the instructor allowed Colab and
plain Jupyter notebooks instead of marimo.

| # | Experiment | Notebook | Paper protocol |
| --- | --- | --- | --- |
| 1 | Cost and runtime over swaps | [01_swap_rounds.ipynb](notebooks/01_swap_rounds.ipynb) | Figure 2, upper row. KM++ then 50 MSLS-G rounds, $p \in \{1,4,7,10\}$, $k=25$, normalized by the mean initial KM++ cost |
| 2 | Cost after Lloyd | [02_lloyd_refinement.ipynb](notebooks/02_lloyd_refinement.ipynb) | Figure 2, lower row. Ten Lloyd updates from KM++ or from MSLS-G after 15 rounds |
| 3 | Matched comparison with the authors' code | [03_author_comparison.ipynb](notebooks/03_author_comparison.ipynb) | Same inputs and random draws in both implementations |

Experiments 1 and 2 use five paired seeds (2026–2030). Within a seed,
every method starts from the same KM++ centers. Both experiments run two
preprocessing variants:

- `features` follows the paper's description: the 74 KDD-BIO features and
  RNA X1–X8, with min-max scaling.
- `author` reproduces the inputs behind the published raw costs. For RNA,
  this is the authors' `clean_and_rescale`, which keeps the class column
  and drops the 698 rows whose sparse encoding omits a zero. For KDD-BIO,
  all 77 columns are kept. The authors did not publish this step for
  KDD-BIO, and it is inferred from the costs.

### Sampling and swap ablation

[Notebook 04](notebooks/04_sampling_swap_ablation.ipynb) runs separately
from the three reproduction notebooks. Both profiles download all eight
full datasets on a cold cache, including the KDD archive and RNA.
The default smoke profile samples
512 rows per dataset after scaling, uses three search rounds and two Lloyd
updates, and checks all eight datasets, four variants and seeds 2026–2028.
For the full 50-round experiment, set `CLUSTERING_PROFILE=paper` before
opening the kernel. Use the following commands for the equivalent raw tables.

~~~powershell
.venv/Scripts/python.exe -m src.ablation --profile smoke
.venv/Scripts/python.exe -m src.ablation --profile paper
~~~

Each profile writes trajectory, endpoints, matched decisions, paired effects
and a run manifest under `results/ablation/<profile>/`. Notebook 04 also
exports the summary and convergence plot. Only use the paper directory
for the report. The local runner for notebooks 01–03 keeps its original scope.

### Google Colab

Use a CPU runtime and choose **Runtime → Run all**. The first cell finds
the project. If the project is not present, the cell clones this
repository into `/content/clustering`. While the repository is still
private, first upload `clustering-colab.zip` to `/content`. The
setup cells install missing `threadpoolctl`, and Experiment 3 also installs
`tqdm` if needed. Each notebook downloads missing datasets from the public
sources. Expected runtimes on one
core are 20–40 minutes for Experiment 1, 15–30 minutes for Experiment 2
and about 15 minutes for Experiment 3. For notebooks 01–03, set the
following in a new first cell for a shorter run. Only 01 and 02 use
synthetic data. Notebook 03 samples real data. Notebook 04 defaults to
smoke and needs all eight downloads. Its ZIP must include `src/ablation.py`.

~~~python
import os; os.environ["CLUSTERING_PROFILE"] = "smoke"
~~~

### Local setup

Run these commands from the repository root in PowerShell. The pinned
environment uses Python 3.12 and [uv](https://docs.astral.sh/uv/). The
code itself needs Python 3.9 or newer.

~~~powershell
uv venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m src.data --dataset all
.venv/Scripts/python.exe -m unittest discover -s tests -v
~~~

Open a notebook in VS Code or Jupyter with the `.venv` kernel and choose
**Run all**. Notebooks 01–03 default to paper. Set
`$env:CLUSTERING_PROFILE = 'smoke'` for a shorter run. Notebook 04
defaults to smoke and still downloads all eight datasets.
For reproduction, `CLUSTERING_DATASET` (`kdd-bio` or `rna`),
`CLUSTERING_PREPROCESSING` (`features` or `author`),
`CLUSTERING_DATA_DIR` and `CLUSTERING_OUTPUT_DIR` narrow or redirect a run.

### Clean rerun

This command runs notebooks 01–03 top to bottom in fresh kernels, as the
assignment requires before submission. It saves the outputs into
`notebooks/01_*.ipynb` to `03_*.ipynb` and writes the source archive
`results/clustering-colab.zip` for Colab. The full run takes about one hour.

~~~powershell
.venv/Scripts/python.exe -m src.run_notebooks
~~~

### Data

The setup command caches and validates all eight datasets in the ignored
`data/` directory. To prepare just the six labeled benchmarks, one dataset
or the two paper inputs, run one of the following commands from the repository root.

~~~powershell
.venv/Scripts/python.exe -m src.data --dataset benchmarks
.venv/Scripts/python.exe -m src.data --dataset a3 --directory data
.venv/Scripts/python.exe -m src.data --dataset paper
~~~

Omitting `--dataset` still selects the paper inputs. The reproduction
notebooks continue to use only KDD-BIO and RNA.

#### Paper inputs

The downloader uses [the KDD Cup 2004 archive](https://www.kdd.org/kdd-cup/view/kdd-cup-2004/Data)
(`bio_train.dat`, 145,751 rows) and [OpenML dataset 351](https://www.openml.org/search?type=data&id=351)
(`codrna.sparse_arff`, 488,565 rows). For both datasets, the loader checks
the expected shape and finite feature values for each preprocessing variant.
It computes the raw file's SHA-256 digest for provenance. Experiments 1 and 2
record it in `run.json`. The Figure 2 verifier checks both digests against
the raw files used for the reference rerun.

#### Labeled benchmarks

| Dataset ID | Rows | Features | Reference groups | Suggested use |
| --- | ---: | ---: | ---: | --- |
| `a1` | 3,000 | 2 | 20 | Compare swap sizes across the A-series |
| `a2` | 5,250 | 2 | 35 | Compare swap sizes across the A-series |
| `a3` | 7,500 | 2 | 50 | Visualize missed clusters and compare candidate budgets |
| `unbalance` | 6,500 | 2 | 8 | Compare distance-weighted and uniform proposals |
| `segmentation` | 2,310 | 19 | 7 | Evaluate agreement with manually labeled image regions |
| `optdigits` | 5,620 | 64 | 10 | Compare inertia with digit identity agreement |

The [SIPU benchmarks](https://cs.joensuu.fi/sipu/datasets/) come from a
[pinned mirror](https://github.com/gagolews/clustering-data-v1/tree/1f187014a812470156d0c7443c33adc077b8c130/sipu).
For UCI [Image Segmentation](https://archive.ics.uci.edu/dataset/50/image+segmentation)
and [Optdigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits),
the loader combines training and test rows in that order for unsupervised
evaluation. It removes the label column before scaling each feature to
[0, 1] across the combined data. Constant features become zero.

~~~python
from src.benchmarks import load_benchmark
from src.model import kmeans_plusplus

X, y, info = load_benchmark("a3", "data")
centers = kmeans_plusplus(X, info["k"], seed=2026)
~~~

Use `y` only for evaluation. Its zero-based indices map to the original
labels in `info["classes"]`. Each entry in `info["inputs"]` records a
filename, source URL and SHA-256 digest. For all six labeled benchmarks,
the downloader and loader verify each file against a SHA-256 digest pinned
in [src/benchmarks.py](src/benchmarks.py), including on cache hits. If a
cached file is corrupted, remove it and rerun the download for its dataset.

#### Replay the seed-2026 pilot

After installing the pinned requirements, run these commands from the
repository root. The first command can reuse an existing cache.

~~~powershell
.venv/Scripts/python.exe -m src.data --dataset benchmarks
.venv/Scripts/python.exe -m verification.seed_2026
~~~

The [replay](verification/seed_2026.py) checks 24 rows from the
[original pilot](verification/seed_2026.csv), one for each benchmark and
method. The CSV preserves the seed-2026 values from the dataset selection
runs at commit `70ec922`. Those runs used Python 3.12.13, NumPy 2.5.5,
SciPy 1.18.1 and scikit-learn 1.10.0. The replay uses the project's
scikit-learn 1.9.1 pin.

Use the scaled features and reference group count `k` above. The random
baseline samples `k` distinct row indices with `default_rng(2026)`. Vanilla
KM++ uses seed 2026. Both swap methods start from those same KM++ centers
and run 15 greedy rounds with D² sampling and `SeedSequence([2026, p])`.
Single-swap uses `p=1`. Multi-swap uses `p=4` for Image Segmentation and
`p=7` for the other five benchmarks.

The check compares the sum of squared distances before Lloyd (after any
swaps), the cost after exactly ten Lloyd updates and the adjusted Rand
index after those updates. It prints the largest absolute difference for
each metric and exits with an error if any value exceeds the relative
tolerance of `1e-11` with zero absolute tolerance.

### Outputs

The default output directory is `results/`. The full profile writes to
`results/paper/<experiment>/<dataset>/<preprocessing>/`. The saved notebook
run set `CLUSTERING_OUTPUT_DIR` to `results/full-rerun-20261211-160342/`,
so its local files are under that directory. Use the notebook outputs to
view the saved run on a fresh checkout.

| File | Contents |
| --- | --- |
| trajectory.csv | Per-seed cost and time at each step, plus swap acceptance where applicable |
| endpoints.csv | Per-seed final cost, initial cost, phase times, accepted swaps, and three clustering metrics |
| curves.csv and curves.png | Mean and population standard deviation, and the resulting plot |
| comparison.csv | Paper and group checkpoint values, with absolute relative deviation in percent |
| run.json | Dataset checksum, seeds, preprocessing, software versions, hardware, and run configuration |

For Experiments 1 and 2, `run.json` is published after the other files.
If replacement of the result files is interrupted, rerun that configuration
to restore a complete set of files with its manifest.

Silhouette uses a fixed sample of 2,000 rows per dataset. Davies–Bouldin
and Calinski–Harabasz use all rows. Figure 2's cost endpoints are
approximate readings. Runtime references are the printed annotations.
The paper gives no internal clustering metrics.

By default, Experiment 3 writes `results/author-matched/` (1% sample, five seeds, full
schedule) and `results/author-full-check/` (all rows, one pass per phase).
It clones the [authors' repository](https://github.com/lorenzo2beretta/multi-swap-k-means-pp)
at commit `d1b2c67` into `results/author-upstream/` and imports it
unmodified, for comparison only. The same check is available from the
command line with `python -m src.compare_author results/author-upstream --help`.

### Verify the full run

After all three notebooks finish, run the following from the project root.

~~~powershell
.venv/Scripts/python.exe -m verification.figure_2
~~~

The verifier checks each seed, the raw input digests and the handoff from
swap round 15 to Lloyd iteration 0. It recomputes the endpoint summaries,
checks the KM++ baselines against scikit-learn and compares every recorded
cost with the upstream implementation in the two matched experiments.
It writes `results/figure_2.csv` (both variants) and `results/figure_2.png`
(features only). Use `--root` and `--data-dir` for custom paths.

For optional W&B logging, install `wandb==0.31.3` in the same environment
and add `--wandb-offline` to the verification command. This records the
validated tables and plots locally under `results/wandb/`. To publish,
log in with `.venv/Scripts/wandb.exe login` and run
`.venv/Scripts/wandb.exe sync --entity TEAM --project PROJECT RUN_DIRECTORY`
for each new offline run, using the team's actual project and run paths.

## Build the report

Run this command from the project root with [Tectonic](https://tectonic-typesetting.github.io/).

```powershell
tectonic report/Report.tex --outdir .
```

The command writes `Report.pdf` beside this README. The first build may need
internet access to fetch LaTeX dependencies. The source uses `IEEEtran` in
conference mode, following the [official IEEE LaTeX template](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn).

## Complete the submission

- Add the group ID, names and student IDs in `report/Report.tex`. Replace the
  `\todo{...}` prompts and fill the reproduction table after running the experiments.
- Write an abstract of about half a page and check that the report runs
  10–15 pages, excluding references and appendices. Update the draft abstract
  with the measured results and cite any additional sources with `\cite{...}`.
- Draw your own figures. Add captions and in-text references for every figure
  and table. Number equations and define each symbol in the text.
- Add the team roster and contribution breakdown to this README. After
  the repository is public, add the Open in Colab links and verify Run all in Colab.
