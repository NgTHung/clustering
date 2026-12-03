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
- Add the team roster, contribution breakdown, setup and run instructions,
  a notebook-to-Molab-and-W&B mapping,
  and the public W&B project link to this README. Link large datasets hosted on
  Hugging Face or Kaggle, if applicable. Check that each marimo notebook passes
  Run All before submission.
