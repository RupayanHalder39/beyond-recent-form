Paths in manifest.sha256 were made relative for release; file hashes are unchanged. SHA-256 of the original manifest: e959b94d127ccf897dcdf11fdeeed09246969bb52a8f0380174ecbc6e33cb016.
Some listed files are data and are not included.

Since the lock, these listed files were edited for release (comments, output folders, input-path settings), so
their hashes here no longer match: `experiments/prospective_validation/scripts/pipeline.py`,
`src/features/build_player_match_performance.py`, `src/data/extract_sql_tables.py` and
`experiments/extra_baselines_20261129/run.py` (also listed in `plan.sha`). `holdout.py` therefore refuses to run on
this copy; the manifest is a record of what was frozen.
and `experiments/prospective_validation/scripts/evaluate.py` (creates its output folder).
