# Reproducibility

## What can be reproduced
| With | You can |
|---|---|
| this repository only | check the algebra, run the pipeline and leakage tests on synthetic (random) data, draw paper Figure 1 |
| an authorized copy of the source data | rebuild the tables, scores, ratings, baselines, evaluation, sensitivity and case study |

The published numbers **cannot** be reproduced from public files alone. The study ran on Python 3.13.1 with the
versions in `requirements.txt`, on macOS. The extraction scripts need the `grep`, `sed`, `awk`, `tr`, `cut` and
`wc` tools.

## Without data
```bash
pip install -r requirements.txt
```

```bash
python tests/test_math.py
```

```bash
python tests/run_synthetic_tests.py
```

```bash
python scripts/run_synthetic_demo.py
```

Expected: 5 algebra tests pass; 19 leakage tests run with 1 skipped (it needs the first-stage outputs); the demo
prints a table from random data.

## With authorized data
```bash
export SOCCER_DATA_SQL=/path/to/authorized_dump.sql
```

```bash
PYTHON=python sh scripts/run_all.sh
```

| Step | Scripts | Main outputs |
|---|---|---|
| Data preparation | `src/data/*`, `build_team_elo.py`, `build_player_match_foundation.py` | `data/processed/` |
| First-stage score, rating, baselines | `src/features/*`, `src/models/*`, `evaluate_dynamic_rating.py`, `ewma_equivalence` | `data/processed/`, `outputs/` |
| Paper results | `prospective_validation/scripts/evaluate.py`, `exploratory.py` | `experiments/prospective_validation/outputs/` |
| Extra baselines | `extra_baselines_20261129/run.py`, `verify.py` | `.../outputs/` |
| Sensitivity, case study | `experiments/sensitivity/scripts/*` | `experiments/sensitivity/results/` |
| Tests | `tests/test_math.py`, `test_leakage.py` | console |
| Check README numbers | `python scripts/verify_release.py` | console |
| Figures | `src/visualization/` ([docs/FIGURES.md](docs/FIGURES.md)) | `figures/generated/` |

Player-level outputs (`case_series.csv`, `case_all_players.csv`, `case_summary.csv`, `kl_score_sample.parquet`,
`predictions_*`) must not be shared without permission.

## Settings that fix the results
| Item | Value |
|---|---|
| Splits | season 2023/24 train, 2024/25 validation, 2025/26 to 11 March test (`configs/experiment.json`) |
| Seed; bootstrap draws | 42; 2,000, player clusters, percentile 95% |
| Primary pipeline | `B_train` (training-only preprocessing) |
| Horizons | 1, 2, 3, 5, 7 appearances (3 primary) |
| Selection | smoothing steps by calibrated validation MAE over a fixed grid |
| Calibration | least squares on training rows |

## Frozen and exploratory
- **Frozen:** the training-only evaluation and the later-window run (25 November 2026). The later window is not rerun;
  `holdout.py` is kept as a record.
- **Post hoc:** extra baselines (29 November), after the test set had been examined.
- **Exploratory:** sensitivity and case study (1 December), after all other results were known.
