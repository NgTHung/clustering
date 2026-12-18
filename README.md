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

## Team and contributions

**Group ID** — pending

| Name | Student ID | Contributions |
| --- | --- | --- |
| | | |
| | | |
| | | |

## Reproduce the experiments

Each experiment has a separate Jupyter notebook with explanations and saved outputs. The instructor allowed Jupyter and Google Colab while Molab had a waitlist. The Colab links target public `main`. Until this revision is merged, use the local notebooks for the new experiments. [Public W&B project](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/workspace)

| Experiment | Notebook | Colab on main | W&B |
| --- | --- | --- | --- |
| Swap costs and times | [01_swap_rounds](notebooks/01_swap_rounds.ipynb) | [Open](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/01_swap_rounds.ipynb) | [Run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/pkg36b93) |
| Lloyd refinement | [02_lloyd_refinement](notebooks/02_lloyd_refinement.ipynb) | [Open](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/02_lloyd_refinement.ipynb) | [Run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/lzrhqerr) |
| Matched author comparison | [03_author_comparison](notebooks/03_author_comparison.ipynb) | [Open](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/03_author_comparison.ipynb) | [Run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/utdikbvv) |
| Sampling and swap ablation | [04_sampling_swap_ablation](notebooks/04_sampling_swap_ablation.ipynb) | [Open](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/04_sampling_swap_ablation.ipynb) | [Run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/iaqf272q) |
| Optdigits and label agreement | [05_optdigits](notebooks/05_optdigits.ipynb) | [Open](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/05_optdigits.ipynb) | [Run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/hjvus87p) |

The W&B records for 01–03 contain the saved aggregate tables. Run 04 contains the full trajectories, matched decisions, paired effects and convergence plot. Run 05 contains the per-seed Optdigits endpoints.

Experiments 1 and 2 reproduce the two rows of Figure 2 with $k=25$ and five paired seeds (2026–2030). Each method shares the same KM++ centers within a seed. Experiment 1 uses 50 rounds with $p$ in {1, 4, 7, 10} and normalizes by mean initial cost. Experiment 2 uses ten Lloyd updates from KM++ or from the centers after 15 swap rounds. Both experiments run two preprocessing variants:

- `features` follows the paper's description: the 74 KDD-BIO features and
  RNA X1–X8, with min-max scaling.
- `author` reproduces the inputs behind the published raw costs. For RNA,
  this is the authors' `clean_and_rescale`, which keeps the class column
  and drops the 698 rows whose sparse encoding omits a zero. For KDD-BIO,
  all 77 columns are kept. The authors did not publish this step for
  KDD-BIO, and it is inferred from the costs.

### Sampling and swap ablation

Notebook 04 crosses distance-weighted and uniform sampling with joint and sequential evaluation. The paper profile uses all eight datasets, three paired seeds (2026–2028), 50 rounds of seven draws and ten Lloyd updates. Smoke uses 512 rows per dataset after scaling, three rounds and two updates. Both profiles download all eight inputs on a cold cache.

For the raw tables without notebook plots, run one of these commands.

~~~powershell
.venv/Scripts/python.exe -m src.ablation --profile smoke
.venv/Scripts/python.exe -m src.ablation --profile paper
~~~

The CLI defaults to smoke. The notebook defaults to paper. Both write trajectories, endpoints, matched decisions, paired effects and a manifest under `results/ablation/<profile>/`. The notebook also exports a summary and convergence plot. The saved full run took 46 minutes 43 seconds on an i7-12700H with cached data and one numerical-library thread.

### Handwritten digits

Notebook 05 gives each of 30 KM++ starts on Optdigits four treatments. It evaluates plain KM++, SSLS after 50 and 350 rounds, and MSLS-G after 50 rounds of seven draws. The two SSLS checkpoints match the multi-swap round count and candidate budget respectively. All four receive ten Lloyd updates. The notebook reports costs, three internal metrics, Hungarian accuracy, NMI and ARI and inspects the first seed's paired confusion matrices. Smoke uses two starts and shorter budgets. Outputs go to `results/optdigits/<profile>/`.

### Google Colab

Choose a CPU runtime and **Runtime → Run all**. The setup cell locates the project or clones the public repository into `/content/clustering`. To run a local revision on a fresh runtime, upload the matching `clustering-colab.zip` to `/content` first. The notebooks download missing inputs. For a short check, put these lines in a new first cell before setup.

~~~python
import os
os.environ["CLUSTERING_PROFILE"] = "smoke"
~~~

Only 01 and 02 use synthetic smoke data. Notebook 03 samples real data and notebooks 04 and 05 require their real input files even for smoke.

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
**Run all**. All notebooks default to the paper profile. Set
`$env:CLUSTERING_PROFILE = 'smoke'` before launching the kernel for a shorter run.
For reproduction, `CLUSTERING_DATASET` (`kdd-bio` or `rna`),
`CLUSTERING_PREPROCESSING` (`features` or `author`),
`CLUSTERING_DATA_DIR` and `CLUSTERING_OUTPUT_DIR` narrow or redirect a run.

### Clean rerun

The runner executes all five notebooks in fresh kernels, writes their outputs back into the notebook files and creates `results/clustering-colab.zip`. Budget about two hours on a laptop with the datasets cached. Only the paper profile supplies report results.

~~~powershell
$env:CLUSTERING_PROFILE = 'paper'
.venv/Scripts/python.exe -m src.run_notebooks
~~~

To rerun one experiment, use its filename without the extension.

~~~powershell
.venv/Scripts/python.exe -m src.run_notebooks --notebook 04_sampling_swap_ablation
.venv/Scripts/python.exe -m src.run_notebooks --notebook 05_optdigits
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

Notebooks 01 and 02 write to `results/paper/<experiment>/<dataset>/<preprocessing>/` by default. Local output directories are ignored by Git. The [Figure 2 summary](verification/figure_2.csv), [ablation contrasts](verification/ablation_paired.csv) and [Optdigits endpoints](verification/optdigits.csv) provide machine-readable results alongside the saved notebook outputs.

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

After notebooks 01–03 finish, verify the reproduction from the project root.

~~~powershell
.venv/Scripts/python.exe -m verification.figure_2
~~~

The verifier checks each seed, the raw input digests and the handoff from
swap round 15 to Lloyd iteration 0. It recomputes the endpoint summaries,
checks the KM++ baselines against scikit-learn and compares every recorded
cost with the upstream implementation in the two matched experiments.
It writes `results/figure_2.csv` (both variants) and `results/figure_2.png`
(features only). Use `--root` and `--data-dir` for custom paths.

After running 04 and 05 in paper mode, verify their inputs, budgets and endpoint coverage. The second verifier recalculates paired effects and equal-time costs, checks the shared Optdigits seeds across both notebooks and exports `results/ablation_paired.csv`.

~~~powershell
.venv/Scripts/python.exe -m verification.extensions
~~~

### W&B tracking

Install `wandb==0.31.3` in the same environment. Use `--wandb-offline` with each verifier to record its checked results under `results/wandb/`. Each command needs the corresponding local result directories.

~~~powershell
.venv/Scripts/python.exe -m verification.figure_2 --wandb-offline
.venv/Scripts/python.exe -m verification.extensions --wandb-offline
~~~

For future runs, sync the verified offline files to the same team project and update the corresponding link above.

## Build the report

Run this command from the project root with [Tectonic](https://tectonic-typesetting.github.io/).

```powershell
tectonic report/Report.tex --outdir .
```

The command writes `Report.pdf` beside this README. The first build may need
internet access to fetch LaTeX dependencies. The source uses `IEEEtran` in
conference mode, following the [official IEEE LaTeX template](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn).
