# EWMA equivalence experiment: protocol

Written 2026-11-25, before any EWMA predictive result was computed. The project was frozen on
2026-09-17; it is reopened for this documented reason only (an added scientific-review requirement).
No existing file is modified except `Handoff.md`.

**Not blind.** Test-season results for Variants A/B/C and the six baselines were already known when
this protocol was written. Variant A was itself chosen over B and C using test results (Stage 5).
This experiment is a post hoc review analysis, not a confirmatory test.

## Methods

| ID | Definition | Free parameter |
|---|---|---|
| `matched_ewma` | `L <- (1-a_t)L + a_t (P - b_pos)`, `L0 = 50`, `a_t = (3/40) w_t` | none (all constants inherited from Variant A) |
| `conv_ewma` (primary conventional) | `pandas.ewm(alpha, adjust=True)` on raw score P | alpha, validation |
| `conv_ewma_recursive` (sensitivity) | recursive form, initialised at the first score | alpha, validation |
| `form_{off}{wt}` (2x2 attribution) | matched form with position offsets on/off and minutes weights on/off, `L0 = 50` | alpha, validation; also reported at fixed 0.075 |

All use the same T-inclusive timing, run continuously across seasons per player.

## Selection and calibration

- Calibration: unchanged Stage-5 policy (OLS `target = a + b*predictor`, TRAIN rows only).
- Alpha grid: 0.005 to 0.095 step 0.005, then 0.10 to 1.00 step 0.02.
- Criterion: MAE on future-3 over **purged** validation rows, i.e. rows whose three target matches
  all lie in the validation season. Unpurged validation targets reach into the test season.
- Alpha is fixed after selection and reused for all other targets and subgroups.
- Rolling folds (train+validation only): alpha is re-selected on each fold's fit window, using only
  rows whose targets stay inside that window.
- The test season is never used for any choice.

## Evaluation

Same split (2023/24, 2024/25, 2025/26), same targets (future 1/2/3/5/7), same common cohorts, same
player-clustered bootstrap (2,000 draws, seed 42). The primary contrast is
Variant A minus `conv_ewma`, test, future-3 MAE.

## Additional checks

- Numerical identity of Variant A and `matched_ewma` (state and calibrated prediction).
- Clipping activation count; whether B and C are also exponential smoothers.
- Sensitivity: calibration fitted on purged train rows.
- Score A vs Score B crossed with a common target (the existing ablation changes both at once).
