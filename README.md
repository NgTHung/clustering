# Clustering and Applications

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

- Update the title, group ID, names and student IDs in `report/Report.tex`.
  Replace the `\todo{...}` prompts and the placeholder labels and cells in the
  pipeline and results table with project content.
- Write an abstract of about half a page and check that the report runs
  10–15 pages, excluding references and appendices. Cite the chosen paper and
  at least five related works with `\cite{...}`. Replace the draft abstract,
  which currently cites the assignment brief.
- Draw your own figures. Add captions and in-text references for every figure
  and table. Number equations and define each symbol in the text.
- Place the original paper PDF in `paper/`. Add the team roster, contribution
  breakdown, setup and run instructions, a notebook-to-Molab-and-W&B mapping,
  and the public W&B project link to this README. Link large datasets hosted on
  Hugging Face or Kaggle, if applicable. Check that each marimo notebook passes
  Run All before submission.
