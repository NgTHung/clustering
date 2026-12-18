# Runtime and report audit

15 December 2026 · main at `fb337a8` · supplied *Phân cụm và ứng dụng* brief

> **Follow-up on this branch.** This audit records the starting point. The full eight-dataset notebook subsequently completed in 46m 43s. The [paired results](../verification/ablation_paired.csv) and [30-seed Optdigits results](../verification/optdigits.csv) now accompany the revised [report](../Report.pdf). The team will fill in the roster, contributions and public W&B links separately.

**Budget 45–50 minutes for the outstanding eight-dataset ablation, or about two hours for notebooks 01–04 in sequence.** The report already contains the core reproduction. The largest gaps are interpreting the ablation, completing a new-dataset case study and preparing the public evidence.

## Runtime on the current laptop

These are scheduling estimates for cached data on an i7-12700H with numerical libraries limited to one thread. They exclude installation, network transfers, the separate verification command, W&B upload and writing. The estimates sum to about 102–110 minutes. The buffers allow for variation in CPU speed, background load and notebook overhead. They are not statistical intervals.

| Notebook | Saved execution | Local planning estimate | Scope |
| --- | ---: | ---: | --- |
| [01](../notebooks/01_swap_rounds.ipynb) | 22m 35s | 34.6 min | KDD-BIO and RNA, two input variants, five seeds, four swap sizes, 50 rounds |
| [02](../notebooks/02_lloyd_refinement.ipynb) | 11m 47s | 16.4 min | Same inputs and seeds, 15 rounds and ten Lloyd updates, including KM++ baseline |
| [03](../notebooks/03_author_comparison.ipynb) | 11m 35s | 12–20 min | Five seeds on 1% samples and one short check on each full input |
| [04](../notebooks/04_sampling_swap_ablation.ipynb) | 25s smoke | 39.2 min | All eight, three seeds, four variants, 50 rounds and ten Lloyd updates |

The saved durations span the first and last execution timestamps in each notebook. No saved cell shows an error. The 01–03 runs total about 46 minutes. The local estimate for 01–02 uses seed 2026 on full feature matrices, six rounds for each swap size, and measured loading, initialization, assignment, scoring and ten-step Lloyd times. It treats the second preprocessing variant as equally expensive and scales to five seeds. The range for 03 uses its saved run with a buffer. The report's ten-hour extrapolation concerns running the authors' full schedule on every row, outside notebook 03's actual protocol.

### Notebook 04 by dataset

| Input | Rows | Time for all three seeds | Basis |
| --- | ---: | ---: | --- |
| RNA | 488,565 | 26m 37s | Projected |
| KDD-BIO | 145,751 | 10m 55s | Projected |
| A1 | 3,000 | 6.7 s | Measured |
| A2 | 5,250 | 22.1 s | Measured |
| A3 | 7,500 | 47.8 s | Measured |
| Unbalance | 6,500 | 7.0 s | Measured |
| Segmentation | 2,310 | 4.7 s | Measured |
| Optdigits | 5,620 | 11.9 s | Measured |

The [ablation routine](../src/ablation.py) runs 96 searches and 24 KM++ baselines. I timed all three seeds on the six smaller inputs with the exact paper budgets. On KDD-BIO and RNA I timed seed 2026 with all rows, all four variants, six rounds, one matched replay per variant, ten Lloyd updates and endpoint scores. The pilot retained timings only. It left the official run directories and saved notebook outputs untouched.

For each large input, the estimate in seconds is `load + 3 × (pilot + 47 × round)`. The 47 covers 44 additional rounds and three additional replay checkpoints. Each replay across the four variants approximates one combined round because the two evaluators trade places. The combined round times were 3.55 s on KDD-BIO and 9.50 s on RNA. Pilot times excluding loading were 50.68 s and 81.97 s respectively. This extrapolation assumes similar costs across seeds and later rounds.

## What the report still needs

The brief gives Part A 45%, Part B 50% and presentation, tracking and code quality 5%. This review checks coverage.

| Area | Evidence in the current source | Work remaining |
| --- | --- | --- |
| Introduction and method (30%) | The [introduction](../report/sections/01-introduction.tex) uses palette compression, covers Lloyd, KM++ and SSLS, and identifies contributions. The [method](../report/sections/02-method.tex) includes notation, the objective, a pipeline, pseudocode, proofs in outline and comparison bounds. | Separate the direct complexity analysis from the implemented algorithm. Section II describes retaining duplicate proposals and recomputing nearest pairs at every deletion. [The code](../src/model.py) deduplicates locations, sorts distances once per pool and updates affected rows. Explain how many deletions follow repeated draws. Resolve the peak-memory prompt. The brief requires space analysis, so measuring peak memory is optional. |
| Critical analysis (15%) | [Section III](../report/sections/03-critical-analysis.tex) has four strengths, three limitations, explicit assumptions and three directions. The one-dimensional counterexample checks out by enumeration (greedy cost 44, optimal deletion cost 33). | Replace future-tense descriptions of completed work with findings. Keep genuinely open questions separate. |
| Main reproduction (20%) | [Section IV.A–D](../report/sections/04-experiments.tex) targets the two experiments distinguished on pp. 9–10 of the [paper](../paper/paper.pdf). It covers both rows of Figure 2, relative deviations, three internal metrics, preprocessing discrepancies and a matched upstream comparison. | Keep the 1% comparison and the short full-input check clearly distinguished. State the actual Silhouette sample (2,000, seed 314159). Include per-configuration timing deviations or point to the exact rows. Clearly credit the RNA preprocessing behavior and explain the group's own implementation and the comparison-only use of upstream code. |
| Discrepancies and original ablation (15%) | The discrepancy analysis is substantive. Section IV.E specifies a paired 2 × 2 design. Table VII has eight empty rows. | Fill the table from the paper profile. Interpret the sampling effect, joint evaluation effect and interaction across seeds. Explain reversals, matched wins/ties, early vs late improvements, equal draws vs equal time, and the gain retained after Lloyd. Distinguish the 50-round ablation from the 15-round pre-Lloyd reproduction. Three seeds support exploratory conclusions. |
| New data (15%) | Six labeled datasets are available. Section IV.F still describes a proposed Optdigits evaluation. | Develop one complete case study with a dataset rationale, scaling, evaluation-only labels, paired seeds, cost, Hungarian accuracy, NMI and ARI. Explain where cost and label agreement diverge and how well the paper's finding transfers. Six table rows alone do not answer that question. |
| Front matter and conclusion | IEEE conference mode, five sections, seven cited entries including the paper and five other research works. All four figures and seven tables have captions and in-text references. | Replace group and student placeholders. Expand the roughly 125-word abstract toward the requested half page with the actual findings. [Section V](../report/sections/05-conclusion.tex) needs the lessons, practical difficulties, limitations and a follow-up. Resolve all six visible TODO prompts across the source. |

**Optdigits needs a decision before the final run.** Section IV.F promises KM++, SSLS and MSLS-G. [Notebook 04](../notebooks/04_sampling_swap_ablation.ipynb) uses one KM++ baseline and four variants with seven draws per round. Sequential evaluation of a frozen batch is different from SSLS, which refreshes the sampling distribution every round. The [seed-2026 replay](../verification/seed_2026.py) has a single-swap arm but uses one seed, 15 rounds and only ARI for label agreement. A small dedicated notebook would keep the promised comparison and satisfy the separate-experiment requirement. A local timing check took 3.38 seconds for all three methods together on all 5,620 rows with seeds 2026–2028, 50 rounds for each swap method, ten Lloyd updates and final metrics. This is an equal-round comparison. Report the different draw counts or add a matched-budget check. The timing check was exploratory and was not tracked on W&B.

## Submission checks

- **Rebuild the deliverable.** The [root PDF](../Report.pdf) has 11 pages and still shows older timings, the earlier abstract and the earlier ablation plan. A separate Tectonic build has 13 pages. Figure 4 is on page 11, references start on page 12 and the empty Table VII floats alone on page 13. The body already reaches the 10-page minimum. Keep Table VII with the analysis and recheck the 15-page limit excluding references and appendices after writing. The IEEE class was unchanged.
- **Preserve evidence.** The 40 mean/deviation pairs in Table IV and 24 quality entries in Table V agree with the [checked-in summary](../verification/figure_2.csv) at displayed precision. This checks transcription. The raw per-seed run directories for 01–03 were absent locally, so the full verifier was not rerun. Recover those directories or budget for a rerun if needed for verification and tracking.
- **Make the experiments accessible.** GitHub reports the repository as public. The [README](../README.md) still needs member names, IDs, contributions, public notebook links, a public W&B project and per-experiment run links including the ablation and new-data evaluation. The [offline logger](../verification/figure_2.py) covers 01–03 only. The README records instructor permission to use Jupyter/Colab. That exception is not in the supplied brief. Keep the approval and use public Colab links if it applies. Otherwise the written brief requires marimo and Molab. Check the large-data hosting rule against the current KDD and OpenML links.
- **Run the final notebooks cleanly.** The [runner](../src/run_notebooks.py) executes and rewrites 01–03 only. Set `CLUSTERING_PROFILE=paper` before starting a fresh kernel for 04 and run it separately. Its default smoke run uses 512 rows per dataset, three rounds and two updates. The CLI writes raw tables, while the notebook also runs checks and produces the summary and convergence plot. Include any new notebook in the final clean run. Expand important one-line docstrings where parameters and return values are unclear.
