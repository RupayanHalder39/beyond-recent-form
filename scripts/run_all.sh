#!/bin/sh
# Rebuilds the study from an authorized copy of the source data. Run from the repository root.
#   export SOCCER_DATA_SQL=/path/to/authorized_dump.sql
#   sh scripts/run_all.sh
# The locked later-window run (experiments/prospective_validation/holdout) is a record and is not repeated.
set -e
PY=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
: "${SOCCER_DATA_SQL:?set SOCCER_DATA_SQL to an authorized local PostgreSQL dump}"

echo "== 1. data preparation"
$PY src/data/build_raw_cache.py
$PY src/data/extract_minutes_played.py
$PY src/analysis/build_team_elo.py
$PY src/analysis/build_player_match_foundation.py
$PY src/data/extract_stats_total_scoped.py

echo "== 2. first-stage score, ratings and baselines (superseded preprocessing; needed as inputs and checks)"
$PY src/features/build_player_match_performance.py
$PY src/models/build_dynamic_player_rating.py
$PY src/features/build_future_performance_targets.py
$PY src/features/build_predictive_baselines.py
$PY src/models/calibrate_rating_predictions.py
$PY src/analysis/evaluate_dynamic_rating.py
$PY src/features/build_future_horizon_targets.py
$PY experiments/ewma_equivalence/run_ewma_equivalence.py

echo "== 3. paper results (training-only preprocessing)"
$PY experiments/prospective_validation/scripts/evaluate.py
$PY experiments/prospective_validation/scripts/exploratory.py
$PY experiments/extra_baselines_20261129/run.py
$PY experiments/extra_baselines_20261129/verify.py

echo "== 4. exploratory sensitivity and case study"
$PY experiments/sensitivity/scripts/sensitivity.py
$PY experiments/sensitivity/scripts/empirical_k.py
$PY experiments/sensitivity/scripts/case_study.py

echo "== 5. tests"
$PY tests/test_math.py
$PY experiments/prospective_validation/tests/test_leakage.py
