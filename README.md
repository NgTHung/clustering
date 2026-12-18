# Multi-Swap k-Means++

This Python project reproduces Figure 2 from [Multi-Swap k-Means++](paper/paper.pdf)
and tests how sampling and swap choices affect clustering.

[Project report](Report.pdf) · [W&B project](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/workspace) · [Implementation](src/model.py)

## Try it in Colab

Open [notebook 01 in Colab](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/01_swap_rounds.ipynb)
and choose a CPU runtime. For a quick run on synthetic data, add this as the
first cell, above the setup code.

```python
import os
os.environ["CLUSTERING_PROFILE"] = "smoke"
```

Choose **Runtime → Run all**. You'll see a plot of clustering cost by swap
round and a table of timings. Skip the extra cell on a fresh runtime to run
the full experiment on KDD-BIO and RNA.

## Experiments

The notebooks include saved plots and tables. The Colab links open the
version on `main`.

| Notebook | Run online | W&B dashboard | Direct W&B results (JSON) |
| --- | --- | --- | --- |
| [01 · Swap costs and times](notebooks/01_swap_rounds.ipynb) | [Open in Colab](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/01_swap_rounds.ipynb) | [View run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/pkg36b93) | [Comparison](https://api.wandb.ai/files/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/pkg36b93/media/table/comparison_0_dddf9b6c7b33f90b7212.table.json) |
| [02 · Lloyd refinement](notebooks/02_lloyd_refinement.ipynb) | [Open in Colab](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/02_lloyd_refinement.ipynb) | [View run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/lzrhqerr) | [Comparison](https://api.wandb.ai/files/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/lzrhqerr/media/table/comparison_0_07659d3fb69b1a8a8e87.table.json) |
| [03 · Compare with the authors' code](notebooks/03_author_comparison.ipynb) | [Open in Colab](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/03_author_comparison.ipynb) | [View run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/utdikbvv) | [1% sample](https://api.wandb.ai/files/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/utdikbvv/media/table/author_matched_summary_0_c7ea0dc6f84a20b63e2f.table.json) ? [Full-input check](https://api.wandb.ai/files/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/utdikbvv/media/table/author_full_input_summary_0_e124b0a18b49d0f23838.table.json) |
| [04 · Sampling and swap ablation](notebooks/04_sampling_swap_ablation.ipynb) | [Open in Colab](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/04_sampling_swap_ablation.ipynb) | [View run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/iaqf272q) | [Paired effects](https://api.wandb.ai/files/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/iaqf272q/media/table/paired_4_2dd7478cc70a0bbd0221.table.json) ? [Trajectories](https://api.wandb.ai/files/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/iaqf272q/media/table/trajectory_0_52ab9bc66d5b2a0bae74.table.json) |
| [05 · Handwritten digits (Optdigits)](notebooks/05_optdigits.ipynb) | [Open in Colab](https://colab.research.google.com/github/NgTHung/clustering/blob/main/notebooks/05_optdigits.ipynb) | [View run](https://forge.coreweave.com/wandb/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/runs/hjvus87p) | [Per-seed endpoints](https://api.wandb.ai/files/caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/clustering-reproduction/hjvus87p/media/table/endpoints_0_2e738779e9039fb40c56.table.json) |

The project and runs are public. If the Forge dashboard fails to load,
use **Direct W&B results** to open or download the recorded tables without
signing in. GitHub also hosts the saved notebook outputs and the
[Figure 2 summary](verification/figure_2.csv),
[ablation comparisons](verification/ablation_paired.csv), and
[Optdigits results](verification/optdigits.csv).

W&B runs 01 to 03 contain summary tables. Run 04 includes the swap trajectories
and decisions. Run 05 includes the results for each seed.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Git. From the repository root,
run these commands in PowerShell to create a Python 3.12 environment.

```powershell
uv venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Run notebook 01 on synthetic data. **The runner overwrites the notebook's
saved outputs**, even if a cell fails.

```powershell
$env:CLUSTERING_PROFILE = 'smoke'
.venv/Scripts/python.exe -m src.run_notebooks --notebook 01_swap_rounds
```

Open `results/smoke/swaps/smoke/features/curves.png` to see the plot.
The same folder contains the CSV files and `run.json`.

To run a different notebook, replace `01_swap_rounds` with its filename
without `.ipynb`. Only 01 and 02 use synthetic data in `smoke` mode.
Notebook 03 samples KDD-BIO and RNA and uses Git to fetch the
[authors' code](https://github.com/lorenzo2beretta/multi-swap-k-means-pp/tree/d1b2c67be0501c68d90c8e3c87779086cf124219)
for comparison. Notebook 04 needs all eight datasets, and 05 needs only Optdigits.

## Reproduce the full experiments

The `paper` profile is the default. Set it explicitly to undo the smoke
setting, then run all five notebooks. Allow about two hours on a laptop
with the data cached.

```powershell
$env:CLUSTERING_PROFILE = 'paper'
.venv/Scripts/python.exe -m src.run_notebooks
```

The notebooks download missing files to `data/` and save results under
`results/`. To download all eight datasets in advance, run
`.venv/Scripts/python.exe -m src.data --dataset all`. The data comes from
[KDD Cup 2004](https://www.kdd.org/kdd-cup/view/kdd-cup-2004/Data),
[OpenML](https://www.openml.org/search?type=data&id=351),
[the SIPU mirror](https://github.com/gagolews/clustering-data-v1/tree/1f187014a812470156d0c7443c33adc077b8c130/sipu)
and UCI ([Image Segmentation](https://archive.ics.uci.edu/dataset/50/image+segmentation)
and [Optdigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)).

## Check the results

After a full run, `verification.figure_2` checks notebooks 01 to 03 against
the reference data and the authors' implementation. `verification.extensions`
checks the ablation and Optdigits runs (04 and 05).

```powershell
.venv/Scripts/python.exe -m verification.figure_2
.venv/Scripts/python.exe -m verification.extensions
```

The repository includes the saved [Figure 2 summary](verification/figure_2.csv),
[ablation comparisons](verification/ablation_paired.csv) and
[Optdigits results](verification/optdigits.csv).

You can run the unit tests independently with
`.venv/Scripts/python.exe -m unittest discover -s tests`.

### Publish per-seed W&B results

The public runs for notebooks 01–03 contain aggregate results. To add
the per-seed tables to the submission project, export them from an
existing paper-profile run. `--root` must contain `paper/`,
`author-matched/`, and `author-full-check/`.

```powershell
uv pip install --python .venv/Scripts/python.exe wandb==0.31.3
.venv/Scripts/python.exe -m verification.figure_2 --root '<saved results root>' --wandb-offline
```

Sync each of the three printed run folders with a team account. If the
offline runs already exist, use their folders directly.

```powershell
.venv/Scripts/python.exe -m wandb login
.venv/Scripts/python.exe -m wandb sync --entity caotienthien1402-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm --project clustering-reproduction '<offline run folder>'
```

Use the new public URLs in the corresponding rows of the experiment
table and check that each run exposes its configuration and tables.
The existing runs for notebooks 04–05 already include per-seed results.

## Group 3

| Member | Student ID | Work |
| --- | --- | --- |
| Trương Nhật Phát | 24127008 | Figure 2 verification, sampling and swap ablation, introduction |
| Cao Tiến Thiên | 24127122 | Clustering algorithms, notebooks 01 to 03, W&B tracking, critical analysis |
| Nguyễn Tuấn Hùng | 24127173 | Benchmark loaders, Optdigits experiment, full ablation run, methods section |

[Original paper](paper/paper.pdf) by Lorenzo Beretta, Vincent Cohen-Addad,
Silvio Lattanzi and Nikos Parotsidis (NeurIPS 2023). The PDF is an unchanged
copy of [arXiv v2](https://arxiv.org/abs/2309.16384v2), shared under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
