# Corrections to earlier versions

An earlier repository released with the abstract (September 2026) and the accepted abstract contain results and
descriptions that are **superseded**.

| Earlier statement | Correct statement |
|---|---|
| leakage-safe evaluation | preprocessing used the full sample and targets crossed season boundaries; now corrected |
| Variant A MAE 4.231; last-5 4.448; season 4.395; career 4.349 | 4.203; 4.408; 4.358; 4.313 |
| 29 selected features | 31 event columns |
| features normalized chronologically using only information available at the match | scale, priors, cold-start statistics and position means had been fitted on all seasons |
| the rating is the best method | it is exponential smoothing; it was not separated from a conventional EWMA (4.222), and a post-hoc prior-50 smoother was lower (4.164) |
| no smoothing baselines | conventional, recursive and prior-50 smoothers added, and later shrunken averages and a tuned window |
| advantage small below about 15 tracked matches | history buckets are descriptive; no threshold is established |
| opposition adjustment worse at every tested strength | first established under the earlier preprocessing; re-examined on 2024/25 only (exploratory) |
| top-20% gaps +7.18, +7.66, +8.18 | computed under the superseded preprocessing |
| goalkeeper test R² -0.122 | -0.034 for Variant A; still not predictive |
| shrinkage of short appearances only | the code applies an eight-match prior to every appearance (see PARAMETERS.md) |
