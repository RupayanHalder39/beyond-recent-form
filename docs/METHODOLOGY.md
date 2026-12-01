# Methodology

Equation numbers refer to the manuscript. Code paths are relative to the repository root.

## Data and splits
English Championship player-match observations: 62,001 (47,315 scoreable) from 2023/24 to 11 March 2026.
Preprocessing and calibration use 2023/24, comparator settings 2024/25, testing 2025/26. Every target lies inside
its own period. A later window (13 March to 23 May 2026) was run once after a local lock.
Code: `src/analysis/build_player_match_foundation.py`, `experiments/prospective_validation/scripts/pipeline.py`.

## Performance score
1. **Shrunk per-90 rate** (Eqs. 1-2): `q = (x + k*pi) / (m/90 + k)` with `k = 8` full matches and `pi` the position
   rate on 2023/24 appearances of at least 20 minutes (`shrink_rate`).
2. **Robust normalization** (Eq. 4): `(q - median) / max(IQR, 0.1)` within position, from strictly earlier kickoffs,
   or the training season until 50 observations exist (`_normalize`).
3. **Composite** (Eq. 5): mean of positive category means minus 0.5 times the mean of negative columns (`_composite`).
4. **Scale** (Eq. 6): 0-100, clipped, typical 2023/24 appearance at 50 (`build_score`).

Positions: goalkeeper, defender, midfielder, attacker. Columns per position are listed in
`src/features/build_player_match_performance.py`.

## Rating
Start 1500; `E = clip(50 + b_pos + (R - 1500)/40 + gamma * elo_diff)`; `R += 3 * decay * w * (P - E)`.
`w` is 0.4 / 0.7 / 1.0 for under 20 / 20-59 / 60+ minutes.

| Variant | Opposition term `gamma` | History decay |
|---|---|---|
| A | 0 | none |
| B | 0.03 | none |
| C | 0.03 | `0.4 + 0.6/(1 + n/15)` |

With a linear, unclipped expectation, Variant A is exactly exponential smoothing of the position-adjusted score
with step `0.075*w` (Eq. 9); B and C smooth an adjusted input (Eq. 10). `tests/test_math.py` checks this.

## Comparators
Career, season and last-n averages; position mean; bias-adjusted EWMA (Eq. 12); first-score recursive EWMA;
prior-50 smoother (Eqs. 13-14); shrunken career average toward 50 or the position mean (Eq. 15); tuned window.

## Evaluation
Target: mean of the next three appearances (Eq. 16). Each predictor is mapped linearly to the target on training
rows (Eq. 17); free settings are chosen on validation MAE (Eq. 18); methods are compared on identical rows by the
MAE difference (Eq. 19) with 95% percentile intervals from 2,000 player-clustered bootstrap draws, seed 42.
No multiplicity correction.

## Two pipelines in this repository
`src/` builds a **first-stage** version of the score and ratings that normalizes with full-sample information. It is
superseded and kept because the paper's pipeline reads its inputs and one test compares against it. **The paper's
results come from the training-only pipeline** (`B_train`) in `experiments/prospective_validation/`.
