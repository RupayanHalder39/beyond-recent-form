# Locked temporal holdout protocol

Written 2026-11-25 (IST), submission 248. Author approval to lock and run: given in chat ("Lock and run
it") after the protocol outline in `../reports/external_validation_feasibility.md`. File hashes are in
`manifest.sha256`; `holdout.py run` refuses to start if any differs, or if it has already run.

## Data and prior exposure

2025/26 English Championship matches with status Played, kickoff after 2026-03-11, not in the study's
foundation table (115 matches). Before this lock, only the following had been looked at for these
rows: counts of populated and non-zero values per column, minutes, and appearance counts. No score,
rating, prediction or target had been computed. Same league and season as the test set: this is a
**later temporal holdout**, not external replication.

## Population

One row per player-match with non-zero minutes in `player_match_stats_total` (no appearance rows
exist for this window). Position: highest-percentage position record, else the player's role code.
Exclusion rules, applied mechanically: abort on duplicate player-match rows; drop a match if 10 or
more players have more than 120 minutes (the anomaly seen once in the study period). No others.

An evaluation row at horizon h lies in the window and has all h later appearances in the window.

## Frozen model

- Score: pipeline `B_train`. Priors, cold-start median/IQR, scale quantiles, offsets and position
  prior come from 2023/24 and must equal `fitted_parameters_B_train.json`. Expanding median/IQR keep
  updating on strictly earlier kickoffs, as in B.
- Histories continue per player from the study period.
- Coefficients: conventional 0.075, recursive 0.16, prior-50 0.09. Variant A constants unchanged.
- Calibration: the 2023/24 intercepts and slopes in `calibration.csv`. Nothing is refitted.
- Variants B and C are omitted: they need team Elo and team assignment is missing.

## Analysis

Primary: horizon 3, MAE, paired player-clustered bootstrap (2,000 draws, seed 42), four contrasts:

1. conventional EWMA − career-to-date
2. conventional EWMA − last-5
3. prior-50 EWMA − conventional EWMA
4. Variant A − prior-50 EWMA

Secondary (descriptive): other methods and contrasts, RMSE, correlations, R², horizons 1 and 5,
position MAE. No subgroup search, history buckets or retuning.

## Decision rules

- Recency weighting **confirmed** if contrasts 1 and 2 are both negative with intervals excluding 0.
- Simplified EWMA over conventional **confirmed** if contrast 3 is negative, interval excluding 0.
- Simplified EWMA over Variant A **confirmed** if contrast 4 is positive, interval excluding 0.
- An interval including 0 means **not confirmed**, not refuted. An interval excluding 0 in the
  opposite direction means **contradicted**.
- No multiplicity correction. All results are reported whatever they show.

## Expected limitations (stated in advance)

About 2,000 evaluation rows against 11,353 in the test season, so intervals will be much wider and
the earlier effects (about 0.06 to 0.15 MAE points) may not be resolvable. End-of-season matches may
differ (rotation, dead fixtures). Upstream completeness is audited only at field level. The design
choices being tested were developed on earlier 2025/26 matches by the same players.

## Reruns

If the run fails before the evaluation marker is written, the fault may be fixed, logged and the
files re-locked. After the marker exists, any rerun is a deviation that must be disclosed with the
first output preserved.
