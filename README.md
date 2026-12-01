# Beyond Recent Form: Dynamic Player Ratings for Predicting Near-Future Football Performance

Research code for paper 248, 2027 MIT Sloan Sports Analytics Conference Research Paper Competition (Soccer track).
**Status:** manuscript under preparation for the competition. It is not peer reviewed, accepted as a full paper or
published.

**Authors:** Rupayan Halder, Apurba Nandi, Avik Kumar Das, Sangita Dutta, Alejandro Sanchez Díaz - Casanova,
Rubén Soriano Vidal. Match data were accessed through SoccerSolver.

## Question
Football staff often judge "form" from a player's last few matches or a season average. Both fix, usually without a
test, how much the past should count. A few matches react quickly but are noisy: minutes, opposition and role move
the numbers without any lasting change. A long average is stable but slow to notice change.

Does a rating that moves with **surprise** forecast a player's next three appearances better than simpler weightings
of the same history? And does the answer depend on how performance is measured?

## What is measured
- **Performance score (0-100).** Event counts per appearance, shrunk toward the position's typical rate, normalized
  within position against earlier matches, combined by football category with negative events subtracted. It is
  constructed by the authors and is not a validated measure of ability.
- **Dynamic rating.** Elo-inspired: expected score from the current rating, then an update in proportion to
  actual minus expected, more for longer appearances.
- **Key identity.** With a linear, unclipped expectation this rating is *exactly* exponential smoothing of the
  position-adjusted score. **No new forecasting algorithm is claimed.**

![Weights that equal averaging, fixed windows and exponential smoothing give to past matches](figures/fig03_mathematical_memory.png)

*Paper Figure 3. How different summaries remember, computed from the formulas. † Chosen after results were seen.*

**Recency** (recent matches weigh more) and **shrinkage** (short histories are pulled toward a typical value) are
separate ingredients:

![An invented newcomer showing recency and shrinkage separately](figures/fig04_recency_and_shrinkage.png)

*Paper Figure 4. An invented example.*

## Study design
62,001 English Championship player-match observations (47,315 scoreable), 2023/24 to 11 March 2026. Preprocessing and
calibration on 2023/24, comparator settings on 2024/25, testing on 2025/26, targets kept inside their own period.
Intervals are 95% player-clustered bootstrap intervals, not adjusted for multiplicity.

## Main findings
Mean absolute error (MAE) forecasting the next three appearances, on a 0-100 score; lower is better.

| Method | Test, 2025/26 to 11 March | Later window, locked locally (n = 1,975) |
|---|---:|---:|
| Prior-50 smoother (post hoc) | 4.164 | 4.073 |
| Dynamic rating (Variant A) | 4.203 | 4.081 |
| Conventional EWMA | 4.222 | 4.183 |
| Career average shrunk toward 50 (post hoc) | 4.226 | not run |
| Career average shrunk toward position mean (post hoc) | 4.229 | not run |
| Tuned window of 17 (post hoc) | 4.252 | not run |
| Career-to-date | 4.313 | 4.357 |
| Season-to-date | 4.358 | 4.242 |
| Last five | 4.408 | 4.432 |

- The rating was **not separated** from conventional exponential smoothing: difference -0.020
  (95% interval -0.076 to +0.039). This does not establish that the two are equivalent.
- The post-hoc prior-50 smoother had lower error than the rating (rating minus prior-50 +0.038, +0.020 to +0.059).
- A shrunken career average with **no recency weighting** was not separated from the EWMA (+0.007, -0.044 to +0.060).
  Recency alone does not explain the gain over unshrunk averages.
- In the later window the EWMA's advantages over career-to-date (-0.174, -0.264 to -0.090) and the last five
  (-0.250, -0.340 to -0.162) were confirmed.
- Position, playing-time, opposition and history adjustments showed no demonstrated benefit in the one form tried.
- No method usefully predicted goalkeepers.
- Differences are small beside a typical error of about four points.

**Sensitivity (exploratory, 2023/24 fit, 2024/25 evaluation).** Over 42 combinations of the shrinkage strength and the
negative-event weight, the EWMA beat the last five every time. The rating's standing against the EWMA changed: better
in 9 combinations, worse in 9, inconclusive in 24. No value was re-selected. See
[docs/PARAMETERS.md](docs/PARAMETERS.md), including why the shrinkage value of 8 is not supported by the original
design note.

These results concern one rating and one constructed target. They neither validate nor invalidate Elo-based methods
in general.

## What you can run
**The study data are not public**, so the numbers above cannot be reproduced from this repository alone
([DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)). Without data you can check the algebra and run the code on random
(synthetic) inputs, whose outputs are meaningless.

Requires Python 3.13 (tested with 3.13.1 on macOS).

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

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

With an authorized copy of the source data, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Layout
| Path | Contents |
|---|---|
| `src/data`, `src/analysis`, `src/features`, `src/models` | extraction, chronology, team Elo, score, rating, first-stage baselines |
| `src/visualization` | figure scripts ([docs/FIGURES.md](docs/FIGURES.md)) |
| `experiments/prospective_validation` | the paper's training-only pipeline, protocol, leakage tests, later-window record |
| `experiments/ewma_equivalence` | equivalence with exponential smoothing and smoothing baselines |
| `experiments/extra_baselines_20261129` | shrunken-career and tuned-window baselines (post hoc) |
| `experiments/sensitivity` | parameter sensitivity and the rule-based player case study (exploratory) |
| `scripts`, `tests` | run scripts, synthetic data, checks |
| `docs` | [methodology](docs/METHODOLOGY.md), [data schema](docs/DATA_SCHEMA.md), [limitations](docs/LIMITATIONS.md), [corrections](docs/CORRECTIONS.md) |

## Limitations
The target is constructed and unvalidated; one league and one provider; test comparisons are post hoc; the later
window was locked locally (not preregistered) and is now spent; sensitivity analyses are exploratory. Full list:
[docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Corrections
Earlier results released with the abstract are superseded: [docs/CORRECTIONS.md](docs/CORRECTIONS.md).

## Citation
Provisional; see [CITATION.cff](CITATION.cff).

> Halder, R., Nandi, A., Das, A. K., Dutta, S., Sanchez Díaz - Casanova, A., & Soriano Vidal, R. *Beyond Recent Form:
> Dynamic Player Ratings for Predicting Near-Future Football Performance.* Manuscript in preparation, 2027 MIT Sloan
> Sports Analytics Conference Research Paper Competition (paper 248).

## Licence
No licence has been granted yet. Until one is added, all rights are reserved by the rights holders. A future code
licence will not cover data, results derived from provider data, names or marks.

## AI assistance
AI tools were used substantially in the code, analyses, figures and writing; see
[AI_DISCLOSURE.md](AI_DISCLOSURE.md). The authors are responsible for the work.
