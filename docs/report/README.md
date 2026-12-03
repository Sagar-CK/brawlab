# Action-policy report

The [compiled report](report.pdf) contains the completed size-pilot learning curves, the paused live-comparison status, and the staged action-policy plan. Its [appendix](figure-plan.tex) uses synthetic examples for later analyses. Every example curve, point, and interval is invented.

The [Overleaf project](https://www.overleaf.com/project/6af938b3dc4c574be12543ca) uses `report.tex` as `main.tex`. Keep that file, `figure-plan.tex`, `neurips_2026.sty`, and the PDFs referenced from `state-figures/` together. The repository and Overleaf use the same report source and figure files.

## Rebuild

From the repository root:

```sh
tectonic docs/figures/policy-overview.tex
uv run --no-project --with pymupdf python docs/figures/render_policy.py
uv run --no-project --with matplotlib python docs/figures/size-pilot-20261115/make_graphs.py
uv run --no-project --with matplotlib python docs/report/generate_state_figures.py
uv run --no-project --with matplotlib python docs/figures/make_policy_plan.py
cd docs/report
tectonic report.tex
```

The first two commands rebuild the policy schematic and export it for the README and report. The measured plot generator reads the published data only. The report generator creates synthetic examples and copies the two measured PDF panels into the report folder. The montage uses those same example functions. No games, training, or evaluation-bank access is involved.

After regeneration, update the published figure hashes in [source.json](../figures/size-pilot-20261115/source.json), compile the report, and inspect its pages. The original measurement hashes must remain unchanged. Overleaf uses pdfLaTeX; the local build above uses Tectonic.

The source is a working methods-and-analysis report, longer than the intended course submission. Its submission checklist describes the remaining writing and final-evaluation work.
