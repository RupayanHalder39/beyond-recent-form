# Input schema

The data are not included. Authorized users can supply their own in either of two forms.

## A. A PostgreSQL plain-text dump (what the study used)
`scripts/run_all.sh` reads the dump named by `SOCCER_DATA_SQL`. Tables live in schema `sports`:

| Table | Used for |
|---|---|
| `matches`, `match_teams` | match order, sides, scores, team Elo |
| `match_player_appearances` | who appeared |
| `player_match_stats` | presence of a statistics row |
| `player_match_stats_total` | minutes and event counts |
| `player_match_stats_positions` | position code and share of the match |
| `players` | coarse role (fallback position) |
| `competitions`, `seasons` | reference tables |

Required column lists are in `src/data/build_raw_cache.py` and `src/data/extract_stats_total_scoped.py`.
The `players` extraction lists personal fields present in that table; the analysis uses only `player_id` and
`role_code`. Do not publish the extracted tables.

The study restricts itself to one competition (`COMPETITION_ID`) and excludes one faulty match; both constants are
in `src/analysis/build_player_match_foundation.py`. Change them, and the season mapping in
`experiments/prospective_validation/configs/experiment.json`, for another source.

## B. The two tables the paper pipeline reads
`experiments/prospective_validation/scripts/pipeline.py` needs only these, under `data/processed/`
(or the folder in `BRF_PROCESSED`). `scripts/make_synthetic_data.py` writes a random example.

`player_match_foundation.parquet`, one row per player and match:

| Column | Type | Meaning |
|---|---|---|
| `match_id`, `player_id` | string | unique together |
| `team_id`, `opponent_team_id` | string | |
| `season_id` | string | mapped to train / validation / test by the config |
| `competition_id` | string | |
| `match_datetime_utc` | timestamp | kickoff, UTC; defines chronology |
| `position_code` | string | e.g. `gk`, `cb`, `dmf`, `cf` (mapping in the scoring module) |
| `coarse_role` | string | `GKP`, `DEF`, `MID`, `FWD`; used if `position_code` is unmapped |
| `minutes_played` | number | |
| `pre_match_team_elo`, `pre_match_opponent_elo`, `elo_difference` | number | team Elo before kickoff |

`raw/player_match_stats_total_championship.parquet`: `match_id`, `player_id`, `minutes_played`, and the 31 event
columns (`ALL_RAW_COLS` in `src/features/build_player_match_performance.py`). Missing counts are treated as zero.
Rows with missing or zero minutes are dropped.
