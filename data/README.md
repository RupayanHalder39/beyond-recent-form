# Data folder

No data are included, and files placed here are ignored by Git. Authorized users get this layout:

```
data/
  processed/
    player_match_foundation.parquet
    raw/
      player_match_stats_total_championship.parquet
      ...other extracted tables
  synthetic/      (only if you run scripts/make_synthetic_data.py; random values)
```

See ../docs/DATA_SCHEMA.md.
