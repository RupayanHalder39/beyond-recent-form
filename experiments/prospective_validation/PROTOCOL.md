# Prospective preprocessing validation: protocol

Written 2026-11-25 (IST), before any purged or rebuilt-score result was computed. Submission ID 248.
Changes after this point go in a dated "Deviations" section; nothing above it is edited.

## Status of the test season

The 2025/26 data have already been used: Variants A/B/C, baselines and EWMA results on the
retrospective score are known, and Variant A was chosen on them. **Nothing here is an untouched
holdout.** Rebuilt-score results are new numbers on a previously seen season.

## Pipelines (score definitions)

| ID | Shrinkage prior | Cold-start median/IQR | Normalization | Score scale (p02/p50/p98) | Position offsets, position prior | Role |
|---|---|---|---|---|---|---|
| `original` | full sample | full sample | expanding, row-shifted | full sample | full sample | reproduction only; no purging |
| `A_retro` | as original | as original | as original | as original | as original | Experiment A: purging only |
| `B_train` | 2023/24 | 2023/24 | expanding, strictly earlier kickoff | 2023/24 | 2023/24 | **primary** |
| `B_static` | 2023/24 | none needed | median/IQR frozen on 2023/24 | 2023/24 | 2023/24 | sensitivity |
| `C_online` | expanding, strictly earlier kickoff | none (warm-up) | expanding, strictly earlier kickoff | frozen after burn-in | burn-in | Experiment C |
| `S0_tiefix` | full sample | full sample | expanding, strictly earlier kickoff | full sample | full sample | isolates the same-kickoff defect |

`B_train` is held-out-season separation, **not** online preprocessing: 2023/24 rows are normalized
with quantities fitted on all of 2023/24. Only 2024/25 and 2025/26 rows are free of future information.

`C_online` burn-in: matches up to the 20th percentile of 2023/24 kickoff times. Burn-in rows produce
no rating, smoother input, calibration row or evaluation row. A normalized feature requires 50 earlier
observations in the position group. Scale quantiles and offsets are fitted on burn-in rows, then fixed.

Unchanged in all pipelines (design constants, not refitted): 31 raw columns, category map, 0.5
negative weight, 20/60 minute tiers, confidence weights, shrinkage strength k=8, floor of 50
observations, IQR floor 0.1, K=3, scale 40, opponent coefficient 0.03, history floor 0.4 and M0=15.
Several of these were chosen after inspecting full data; refitting cannot remove that.

## Methods

Variants A, B, C; matched EWMA; conventional EWMA (`adjust=True`); recursive first-score EWMA;
prior-50 plain EWMA (no offsets or weights); last-1, last-3, last-5; season-to-date; career-to-date;
position prior. Position prior and offsets use the pipeline's own fitted means.

## Boundaries and calibration

- A row is usable at horizon h only if all h target appearances are in the row's own split
  (rolling folds: in the row's own fit or evaluation window).
- Calibration: OLS `target = a + b*predictor`, usable 2023/24 rows only, per horizon.
- Smoothing coefficients: grid 0.005-0.095 by 0.005 and 0.10-1.00 by 0.02; minimum calibrated MAE on
  usable 2024/25 future-3 rows. Per pipeline. Fixed for all other horizons and subgroups.
- Folds: coefficient reselected on each fit window.
- The test season is used for no choice.

## Metrics

MAE, RMSE, Pearson, Spearman, R2; paired player-clustered bootstrap (2,000 draws, seed 42);
top-20% gaps; position, history-depth and horizon breakdowns. All methods share one cohort per
pipeline, split and horizon.

**Across pipelines the target changes, so absolute MAE is not compared.** Cross-pipeline statements
use within-pipeline relative MAE reduction (percent) and its bootstrap interval.

## Decision rules (fixed now)

- *Recency weighting still wins* in a pipeline if conventional EWMA and Variant A each have lower
  test future-3 MAE than both last-5 and career-to-date, with all four 95% intervals excluding zero.
- *Simplified EWMA still wins* if prior-50 minus Variant A is negative with an interval excluding
  zero. Prior-50 minus conventional EWMA is reported separately.
- *Initialization or football additions matter* only where an interval excludes zero.
- Intervals are descriptive; no multiplicity correction.

## Tests

Listed in `tests/test_leakage.py`. Results are those actually printed, saved under `logs/`.
