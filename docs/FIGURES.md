# Figures

Scripts are in `src/visualization/`. They write to `figures/generated/` and use the Caladea font if LibreOffice is
installed, otherwise a fallback, which can shift labels. Run result-producing steps first.

File names in the scripts keep their original numbers; the paper numbers figures by order of appearance.

| Paper figure | Script call | Needs | Included here |
|---|---|---|---|
| 1 why the summary matters | `figs.py 1` | invented scores only | yes |
| 2 events to score | `figs.py 2` | fitted parameters and licensed data | no |
| 3 mathematical memory | `figs.py 3` | selected settings | yes |
| 4 recency and shrinkage | `figs.py 4` | selected settings | yes |
| 5 research design | `figs.py 5` | cohort counts | no |
| 6 shrinkage sensitivity | `figs_new.py 9` | sensitivity results | no |
| 7 negative-event weight | `figs_new.py 10` | sensitivity results | no |
| 8 rating parameters | `figs_new.py 11` | sensitivity results | no |
| 9 principal evidence | `figs.py 6` | test and baseline results | no |
| 10 football adjustments | `figs.py 7` | test results | no |
| 11 workflow and later window | `figs.py 8` | row-level predictions, holdout results | no |
| 12 three players | `fig12.py` | player-level results (local only) | no |

Script numbers differ from paper numbers for Figures 6 to 11 because the paper numbers figures by order of
appearance.
