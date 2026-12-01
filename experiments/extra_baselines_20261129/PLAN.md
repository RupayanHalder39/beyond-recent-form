# Additional baselines: plan, written before any result of this analysis was computed

Written 2026-11-29 08:29 IST. Authorized by the author on 29 November ("Yes, run them"): longer-window and
shrunken-career baselines on the test set, not the holdout.

**Status of any result: post hoc and exploratory.** The test set has been examined many times, and these baselines were
chosen after the other results were known. They cannot be made prespecified. The locked holdout is not loaded.

## Frozen, reused unchanged
Training-only pipeline (B_train); same players, scores and next-three target; same purged cohorts; least-squares
calibration on 2023/24; any setting chosen by calibrated MAE on 2024/25; test = 2025/26 to 11 March; player-clustered
bootstrap, 2,000 resamples, seed 42.

## New predictors
1. Tuned window (primary): mean of the last n appearances available, n chosen from 1..100 on validation.
2. Fixed windows last-10 and last-20 (descriptive).
3. Shrunken career average, position target (primary): (sum of scores + k*(50+b_p)) / (appearances + k).
4. Shrunken career average, target 50 (secondary), to match the starting value of the rating and prior-50 forms.
   k chosen on validation from 0, 0.5, 1, ..., 100.

## Contrasts
Primary: tuned window minus conventional EWMA; position-shrunken career minus conventional EWMA.
Secondary: each new predictor minus Variant A, prior-50, career-to-date and last-5.
Intervals are unadjusted for multiplicity.

## Reading rule, fixed now
- If a primary new baseline has an interval below zero against the conventional EWMA, the paper must say that
  exponential weighting is not the best simple summary.
- If the interval includes zero, the paper must say the EWMA was not separated from it.
- If above zero, the EWMA had lower error than it, post hoc.
Every result is reported, whichever way it falls. No other setting will be tried after seeing test results.

## Check before reading new results
Reproduce the recorded test MAE of conventional EWMA, career-to-date and last-5.
