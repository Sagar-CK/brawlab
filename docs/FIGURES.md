# Action-policy figures

The README and report share the original report palette, typography, direct curve labels, seed points, and interval plots. Measured offline curves appear first. The later policy-study examples contain invented values and are labeled synthetic in the surrounding text and figure captions. They illustrate the analysis, not expected improvements.

## Policy schematic

[policy-overview.svg](figures/policy-overview.svg) shows the current observation/action loop. Its [TikZ source](figures/policy-overview.tex) uses the teal encoder, blue transformer, and orange action-head styling of the earlier [v5 drawing](figures/policy-v5.tex), with current labels. It is a schematic, not a measured result.

```sh
tectonic docs/figures/policy-overview.tex
uv run --no-project --with pymupdf python docs/figures/render_policy.py
```

## Measured size-pilot curves

The files in [figures/size-pilot-20261115](figures/size-pilot-20261115/) contain unchanged measurements from the completed offline comparison, redrawn in the shared report style. [source.json](figures/size-pilot-20261115/source.json) records the original source hashes, the frozen plan hash, and hashes of the published figures. [data.json](figures/size-pilot-20261115/data.json) contains the measured histories; [endpoints.csv](figures/size-pilot-20261115/endpoints.csv) records the final checkpoints.

| Figure | Horizontal axis | Vertical axis | Interpretation |
| --- | --- | --- | --- |
| [Allocation curve](figures/size-pilot-20261115/loss-vs-allocation.svg) | Allocated H100 hours, including overhead. | Next-action validation loss. | Learning under the pilot's time budget. |
| [Exposure curve](figures/size-pilot-20261115/loss-vs-exposure.svg) | Supervised tick presentations, including repeats. | The same validation loss. | Learning per presented expert timestamp. |

Each width has one training seed. Validation uses the same fixed 128 matches and 57,128 target timestamps. These plots do not measure wins, convergence, or training-seed uncertainty. The selected live checkpoints are the final budget endpoints, not the minimum-loss checkpoints.

Regenerate the measured plots from the included data with:

```sh
uv run --no-project --with matplotlib python docs/figures/size-pilot-20261115/make_graphs.py
```

The measurements and original source hashes are preserved. The published figure hashes describe the November 16 restyling. A later plotting-library version can change figure bytes without changing measurements; update the published hashes after regeneration.

## Synthetic examples for planned comparisons

[policy-study-plan.svg](figures/policy-study-plan.svg) contains six synthetic panels: history learning and endpoints, policy components, inputs, the offline objective, and PPO. Every value, curve, seed point, and interval is invented. The README states this outside the graphic; the [report appendix](report/figure-plan.tex) repeats it in each caption. Primary mean points average Hard, Extreme, and Chosen, with a draw worth half. Score changes use the corresponding paired reference, not a different historical model.

| Stage | Chart | Required measurements |
| --- | --- | --- |
| 1. Size | Primary mean points versus width. | All 700 valid entries for each width and the Chosen reference; paired setup intervals conditional on the one-seed pilot. |
| 2. History | Primary mean points versus history ticks. | Complete matched banks at declared compute limits, plus per-seed learning curves against exposure and allocation time. |
| 3. Policy design | Change in primary mean points for encoder, positions, and action head. | Separate one-factor comparisons at the frozen reference; paired differences across setups and training seeds. |
| 4. Inputs | Change in primary mean points after removing each field group. | Retrained full-state control and each input removal, using the same data and target masks. |
| 5. Objective | Plain versus return-weighted imitation. | Matched examples/exposure, frozen weighting rule, and separately reported training cost. |
| 6. PPO | Primary mean points versus new real-game steps. | Independent development evaluations at fixed rollout milestones, the imitation starting score, and update cost. |

For every completed stage, also show the full bot ladder with W/D/L counts and stock measures. Do not drop Easy or the diagnostic levels from a strong-bot summary. Width/history learning curves need both allocation-time and exposure views. PPO needs real-game-step and update-cost views. End-to-end decision latency is a separate measurement.

Use points for measured endpoints, show every training seed, and resample setups with both slots retained. Missing or failed entries leave a chart pending. Do not interpolate a performance story from unfinished totals or use the old eight-game smoke as the endpoint comparison.

Regenerate the README examples and the report appendix with:

```sh
uv run --no-project --with matplotlib python docs/figures/make_policy_plan.py
uv run --no-project --with matplotlib python docs/report/generate_state_figures.py
```

The example generators read no recordings or evaluation banks. [report_style.py](figures/report_style.py) holds the shared plotting helpers and invented example values. The measured generator reads only the included size-pilot data. Later opponent-generalization and world-model studies will get separate figure plans when their comparisons are defined.
