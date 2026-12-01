# Parameters and their provenance

Basis: **C** convention or round number; **A** documented analysis; **V** selected on 2024/25; **F** fitted on 2023/24.
Fixed constants should not be read as optimal.

| Constant | Value | Basis | Where | Varied in sensitivity |
|---|---|---|---|---|
| Event shrinkage k (full matches) | 8 | C (see below) | `shrink_rate` | yes |
| Negative-event weight | 0.5 | C, no recorded rationale | `_composite` | yes |
| IQR floor; cold-start count | 0.1; 50 | C | `_normalize`, `configs/experiment.json` | yes |
| Score scale; position offsets | 25; by position | C; F | `build_score` | offsets only |
| Rating start, K, scale | 1500, 3, 40 | C | `build_dynamic_player_rating.py` | K/scale, start |
| Playing-time weights | 0.4, 0.7, 1.0 | C | same | yes |
| Minute bands | 20, 60 | A (20, computed on all seasons); C | scoring code | no |
| Opposition coefficient; team Elo K; home | 0.03; 20; 60 | C | rating, `build_team_elo.py` | yes |
| History decay floor, M | 0.4, 15 | C | `history_decay` | yes |
| EWMA, prior-50 step | 0.075, 0.09 | V | `select_alpha` | yes |
| Tuned window; shrunken-career strength | 17; 4 | V, post hoc | `extra_baselines_20261129` | no |
| Calibration intercept, slope | per method | F | `calibrate` | yes |

## A note on k = 8
An internal design note argued for a shrinkage under which a five-minute appearance would move about 80% of the way
to the position rate. The implemented value, eight **full matches**, moves it about 99% (and a full match about 89%).
The note therefore does not support the value used. Results reported in the paper use the code as written.

## Bootstrap and splits
2,000 draws, seed 42, players resampled as clusters. Season identifiers for the three splits, horizons and the
burn-in quantile are in `experiments/prospective_validation/configs/experiment.json`.
