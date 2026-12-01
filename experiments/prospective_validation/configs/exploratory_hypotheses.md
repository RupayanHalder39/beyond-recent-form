# Exploratory hypotheses (written 2026-11-25, before running `scripts/exploratory.py`)

Pipeline: `B_train` only. **Already seen when writing:** the main B_train results, including test MAE
by position and history bucket at one global coefficient. These hypotheses are therefore not blind
and are labelled exploratory. Each is run once; nothing is revised afterwards to improve a result.
All coefficients come from purged 2024/25 rows. Base form: prior-50 plain EWMA.

| ID | Hypothesis | Test | Counts as support only if |
|---|---|---|---|
| H1 | Positions need different memory lengths | coefficient per position vs one global coefficient | test MAE difference interval excludes zero |
| H2 | Short histories need a different memory length | coefficient per history bucket vs global | same |
| H3 | The optimal coefficient is stable across seasons | optimum on usable 2023/24 vs 2024/25 rows (test not examined) | optima within each other's 0.002-MAE band |
| H4 | Initialization drives cold-start accuracy | start at 50, train position mean, first score, bias-adjusted; rows with 0-9 prior appearances | interval excludes zero |
| H5 | Predictability differs by position | R2 per position with player-clustered intervals | intervals separate |
| H6 | Restoring position offsets at prediction time helps | `L + b(current position)` before calibration, vs `L` | interval excludes zero |
