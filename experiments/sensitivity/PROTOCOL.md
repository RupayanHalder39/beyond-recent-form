# Supplementary sensitivity protocol (Paper 248)

Written 1 December 2026, about 08:30 IST, **before any of the analyses below was run**. Changes after this point go under
"Deviations"; nothing above it is edited.

## Status of the evidence
All analyses here are **exploratory and post hoc**: they were requested during internal review after validation, test and
holdout results were known. No match is an untouched evaluation. No independent confirmation is available.

## Research questions
1. How do the shrinkage strength k and the negative-event coefficient λ change the constructed score, player rankings and
   the within-definition ordering of forecasting methods?
2. How sensitive are the rating's forecasts to α = K/s, the playing-time weights, the opposition coefficient, team Elo
   settings, history-decay settings and the initial state?
3. Do normalization floors (IQR floor, cold-start count) matter, alone or with k?

## Data partitions
- Preprocessing, calibration and position means: 2023/24 only (pipeline `B_train`).
- Evaluation: 2024/25 (validation), three-appearance target, purged at the split boundary.
- **2025/26 rows are removed from the inputs before anything is computed.** Test and locked holdout are not touched.
- 2024/25 had been used earlier to choose the smoothing coefficients and comparator settings, so validation errors of
  tuned methods are optimistic relative to the untuned rating.

## Grids
| Block | Setting | Values (reference in bold) |
|---|---|---|
| S1-S3 | k, full-match equivalents | 0, 1, 2, 4, **8**, 12, 16 |
| S1-S3 | λ | 0, 0.25, **0.5**, 0.75, 1.0, 1.5 (all 42 combinations) |
| S4 | IQR floor | 0.01, 0.05, **0.1**, 0.25, 0.5 (at k = 0, 8) |
| S4 | cold-start observations | 25, **50**, 100 |
| S5 | α = K/s | 0.025, 0.05, **0.075**, 0.10, 0.15, 0.20 |
| S5 | weights (short, medium, long) | (1,1,1), (0.7,0.85,1), **(0.4,0.7,1)**, (0.2,0.6,1) |
| S6 | opposition coefficient | 0, 0.01, 0.02, **0.03**, 0.05 |
| S6 | team Elo K × home advantage | {10, **20**, 40} × {0, **60**, 100} (opposition coefficient 0.03) |
| S7 | history decay without opposition: floor × M0 | {0.2, **0.4**, 0.7, 1.0} × {5, **15**, 30} |
| S8 | initial state, score units | 45, 48, **50**, 52, 55 (plus position offset) |
| S8 | calibration | none; **linear, fitted 2023/24** |

## Metrics
- Score: mean and standard deviation by position, correlation with minutes, Pearson and Spearman correlation with the
  reference score, share at 0 or 100, share of feature-position pairs where the IQR floor binds.
- Ranking: players with at least 10 scored 2024/25 appearances; Spearman correlation of mean scores with the reference and
  overlap of the top fifth, overall and by position.
- Forecasting: MAE, R², and error relative to predicting the calibration-season mean, for Variant A, conventional EWMA,
  smoother started at 50, career-to-date and last five; overall and by position.

## Planned comparisons (within one score definition only)
EWMA − last five; EWMA − career-to-date; Variant A − EWMA; start-50 smoother − Variant A. For S1-S3, smoothing
coefficients are reselected on 2024/25 for each score definition (same procedure as the paper) and results at the
reference coefficients are also kept.

**MAE under different k, λ or normalization refers to a different target and is not ranked across settings.** Across
definitions only descriptive quantities (correlations, rank overlap, sign and interval of within-definition contrasts)
are compared. For S5-S8 the target is fixed, so MAE is directly comparable.

## Uncertainty
Paired player-clustered bootstrap, 2,000 draws, seed 42, percentile 95% intervals; no multiplicity correction. An interval
containing zero is inconclusive, not evidence of equivalence.

## Selection criteria
**No parameter is re-selected.** Reference values stay in the paper whatever the results; changing one would need data not
yet examined. A finding is called *stable* over a grid if the sign of the contrast and whether its interval excludes zero
are the same at every setting.

## Deviations
- 1 December, about 08:45 IST, while S1-S8 were running and before their grid results were read: **added S9**, a
  method-of-moments Gamma-Poisson estimate of the shrinkage strength implied by 2023/24 counts, per position and column,
  at match level and at player level. Descriptive only; it selects nothing.
- 1 December, during the run: the team-Elo step failed on a column name after S1-S4 had been written. The lookup was
  corrected and S5-S8 were run alone (`sensitivity.py fixed`). No grid, metric or comparison changed.
- Not run as listed: smoothing-curve plot uses the reference score only; position-level MAE is saved in the result files
  but only rankings, variance shares and spreads by position are reported in the paper.
