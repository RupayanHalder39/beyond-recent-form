"""
EWMA equivalence experiment (see PROTOCOL.md). Reads the frozen Stage 3-6 parquet files, writes
only under experiments/ewma_equivalence/outputs/. Existing scripts are imported, never modified.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PROCESSED = BASE / "data" / "processed"
OUT = HERE / "outputs"
for sub in ("analysis", "models"):
    sys.path.insert(0, str(BASE / "src" / sub))
from evaluate_dynamic_rating import metrics_for  # noqa: E402
from bootstrap_predictive_comparisons import bootstrap_diff  # noqa: E402
from calibrate_rating_predictions import fit_linear_calibration, SEASON_SPLIT  # noqa: E402
from build_dynamic_player_rating import (  # noqa: E402
    POSITION_BASELINE, CONFIDENCE_WEIGHT, K_BASE, RATING_SCALE, INITIAL_RATING,
    OPPONENT_SCALE, history_decay)

ALPHA_A = K_BASE / RATING_SCALE  # 0.075
GRID = np.round(np.concatenate([np.arange(0.005, 0.096, 0.005), np.arange(0.10, 1.001, 0.02)]), 3)
HORIZONS = [1, 2, 3, 5, 7]
T3 = "future_3_match_performance"
KEY = ["match_id", "player_id"]
BASELINES = ["last1", "last3", "last5", "season_to_date", "career_to_date", "position_prior"]


# ------------------------------------------------------------------ data
def load():
    df = pd.read_parquet(PROCESSED / "player_rating_predictive_evaluation.parquet")
    hz = pd.read_parquet(PROCESSED / "future_horizon_targets.parquet")
    df = df.merge(hz[KEY + [f"future_{h}_match_performance" for h in (1, 2, 7)]], on=KEY, how="left",
                  validate="1:1")
    sc = pd.read_parquet(PROCESSED / "player_match_performance.parquet")
    sc = sc[sc.score_eligible & sc.final_stage3_score_candidate.notna()]
    sc = sc[KEY + ["final_stage3_score_candidate", "candidate_score_A", "pre_match_team_elo",
                   "pre_match_opponent_elo", "elo_difference"]]
    df = df.merge(sc, on=KEY, how="left", validate="1:1")
    df = df.sort_values(["player_id", "match_datetime_utc", "match_id"]).reset_index(drop=True)
    assert df.final_stage3_score_candidate.notna().all()
    # split of the LAST match inside each target window (for purging)
    g = df.groupby("player_id", sort=False).split
    for h in HORIZONS:
        df[f"end_split_{h}"] = g.shift(-h)
    return df


# ------------------------------------------------------------------ smoothers
def smooth(y, new_player, alphas, weights=None, init=50.0):
    """Recursive smoother with a fixed initial state. Returns (n_rows, n_alpha)."""
    weights = np.ones(len(y)) if weights is None else weights
    out = np.empty((len(y), len(alphas)))
    for i in range(len(y)):
        if new_player[i]:
            state = np.full(len(alphas), init)
        step = alphas * weights[i]
        state = (1 - step) * state + step * y[i]
        out[i] = state
    return out


def ewma_adjusted(y, new_player, alphas):
    """Same as pandas ewm(alpha, adjust=True).mean(), vectorised over alphas."""
    out = np.empty((len(y), len(alphas)))
    for i in range(len(y)):
        if new_player[i]:
            num, den = np.zeros(len(alphas)), np.zeros(len(alphas))
        num = y[i] + (1 - alphas) * num
        den = 1 + (1 - alphas) * den
        out[i] = num / den
    return out


def ewma_first_obs(y, new_player, alphas):
    """Same as pandas ewm(alpha, adjust=False).mean()."""
    out = np.empty((len(y), len(alphas)))
    for i in range(len(y)):
        state = np.full(len(alphas), y[i]) if new_player[i] else (1 - alphas) * state + alphas * y[i]
        out[i] = state
    return out


def families(df):
    P = df.final_stage3_score_candidate.to_numpy(float)
    new = (df.player_id != df.player_id.shift()).to_numpy()
    b = df.position_group.map(POSITION_BASELINE).fillna(POSITION_BASELINE["UNKNOWN"]).to_numpy(float)
    w = df.minutes_confidence.map(CONFIDENCE_WEIGHT).to_numpy(float)
    fam = {
        "conv_ewma": lambda a: ewma_adjusted(P, new, a),
        "conv_ewma_recursive": lambda a: ewma_first_obs(P, new, a),
        "form_off0_wt0": lambda a: smooth(P, new, a),
        "form_off1_wt0": lambda a: smooth(P - b, new, a),
        "form_off0_wt1": lambda a: smooth(P, new, a, w),
        "form_off1_wt1": lambda a: smooth(P - b, new, a, w),
    }
    return fam, P, new, b, w


# ------------------------------------------------------------------ calibration / metrics
def calibrate(df, raw, target, fit_mask):
    m = fit_mask & df[target].notna().to_numpy()
    a, b = fit_linear_calibration(raw[m], df[target].to_numpy(float)[m])
    return a + b * raw, a, b


def mae_on(df, pred, mask, target=T3):
    return float(np.mean(np.abs(pred[mask] - df[target].to_numpy(float)[mask])))


def select_alpha(df, mat, fit_mask, sel_mask):
    scores = np.array([mae_on(df, calibrate(df, mat[:, j], T3, fit_mask)[0], sel_mask)
                       for j in range(mat.shape[1])])
    return int(np.argmin(scores)), scores


def table(df, preds, mask, target, extra=None):
    y = df[target].to_numpy(float)[mask]
    return [{**(extra or {}), "method": n, **metrics_for(p[mask], y)} for n, p in preds.items()]


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    fam, P, new, b, w = families(df)
    split = df.split.to_numpy()
    train = split == "train"
    has3 = df[T3].notna().to_numpy()
    val_pure = (split == "validation") & has3 & (df.end_split_3 == "validation").to_numpy()
    val_all = (split == "validation") & has3

    # ---- 1. selection (train + purged validation only) ----
    mats, chosen, grid_rows, sel_rows = {}, {}, [], []
    for name, f in fam.items():
        mats[name] = f(GRID)
        j, scores = select_alpha(df, mats[name], train, val_pure)
        j_all, _ = select_alpha(df, mats[name], train, val_all)
        chosen[name] = float(GRID[j])
        grid_rows += [{"family": name, "alpha": a, "purged_validation_MAE": s}
                      for a, s in zip(GRID, scores)]
        sel_rows.append({"family": name, "alpha_selected": GRID[j], "purged_val_MAE": scores[j],
                         "alpha_if_unpurged": GRID[j_all], "at_grid_edge": j in (0, len(GRID) - 1),
                         "MAE_range_within_0.002": f"{GRID[scores <= scores[j] + 0.002].min()}-"
                                                   f"{GRID[scores <= scores[j] + 0.002].max()}"})
    pd.DataFrame(grid_rows).to_csv(OUT / "alpha_grid_validation.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "alpha_selection.csv", index=False)

    # ---- 2. raw predictors ----
    raw = {n: df[f"baseline_{n}"].to_numpy(float) for n in BASELINES}
    raw.update({f"variant_{v}": df[f"variant_{v}_rating"].to_numpy(float) for v in "ABC"})
    raw["matched_ewma"] = smooth(P - b, new, np.array([ALPHA_A]), w)[:, 0]
    for name in fam:
        raw[name] = mats[name][:, int(np.flatnonzero(GRID == chosen[name])[0])]
    for name in [n for n in fam if n.startswith("form_")]:
        raw[f"{name}_fixed"] = fam[name](np.array([ALPHA_A]))[:, 0]

    def predictions(target, fit_mask=train):
        preds, params = {}, []
        for n, x in raw.items():
            preds[n], a, s = calibrate(df, x, target, fit_mask)
            params.append({"target": target, "method": n, "intercept_a": a, "slope_b": s})
        return preds, params

    preds3, params = predictions(T3)
    pd.DataFrame(params).to_csv(OUT / "calibration_params.csv", index=False)

    # frozen Stage-5 predictions must be reproduced exactly
    for v in "ABC":
        assert np.allclose(preds3[f"variant_{v}"], df[f"variant_{v}_rating_calibrated"], atol=1e-9)

    # ---- 3. equivalence checks ----
    L_from_R = 50 + (raw["variant_A"] - INITIAL_RATING) / RATING_SCALE
    ratings = pd.read_parquet(PROCESSED / "player_dynamic_ratings_candidates.parquet")
    checks = []

    def add(check, value):
        checks.append({"check": check, "value": value})

    add("max |L(Variant A) - matched_ewma state|, score points",
        np.max(np.abs(L_from_R - raw["matched_ewma"])))
    add("max |calibrated Variant A - calibrated matched_ewma|",
        np.max(np.abs(preds3["variant_A"] - preds3["matched_ewma"])))
    for v in "ABC":
        r = df[KEY].merge(ratings[ratings.rating_variant == v], on=KEY, how="left", validate="1:1")
        offset = b + (OPPONENT_SCALE * df.elo_difference.to_numpy(float) if v != "A" else 0.0)
        unclipped = 50 + offset + (r.pre_match_player_rating.to_numpy() - INITIAL_RATING) / RATING_SCALE
        add(f"Variant {v}: rows where expectation was clipped",
            int(((unclipped < 0) | (unclipped > 100)).sum()))
        add(f"Variant {v}: min / max unclipped expectation",
            f"{np.nanmin(unclipped):.2f} / {np.nanmax(unclipped):.2f}")
        gain = w.copy()
        if v == "C":
            gain = w * history_decay(r.matches_seen_before.to_numpy(float))
        state = smooth(P - offset, new, np.array([ALPHA_A]), gain)[:, 0]
        add(f"Variant {v}: max |rating - EWMA reconstruction|, rating points",
            np.max(np.abs(r.post_match_player_rating.to_numpy()
                          - (INITIAL_RATING + RATING_SCALE * (state - 50)))))
    for name, f_adj in [("conv_ewma", True), ("conv_ewma_recursive", False)]:
        ref = df.groupby("player_id", sort=False).final_stage3_score_candidate.transform(
            lambda s: s.ewm(alpha=chosen[name], adjust=f_adj).mean())
        add(f"{name}: max difference from pandas ewm", np.max(np.abs(ref - raw[name])))
    pos_prev = df.groupby("player_id", sort=False).position_group.shift()
    add("share of players observed in >1 position group",
        float((df.groupby("player_id").position_group.nunique() > 1).mean()))
    add("share of rows where position group changed from previous appearance",
        float(((df.position_group != pos_prev) & pos_prev.notna()).mean()))
    for k, v in df.minutes_confidence.value_counts(normalize=True).items():
        add(f"share of rows with minutes tier {k}", float(v))
    add("half-life in HIGH-minute matches at alpha 0.075", np.log(0.5) / np.log(1 - ALPHA_A))

    # ---- 4. common-cohort evaluation, all horizons ----
    results = []
    for h in HORIZONS:
        target = f"future_{h}_match_performance"
        preds_h, _ = predictions(target)
        for s in ("validation", "test"):
            cohort = (split == s) & df[target].notna().to_numpy()
            for p in preds_h.values():
                cohort &= np.isfinite(p)
            results += table(df, preds_h, cohort, target, {"horizon": h, "split": s})
    results += table(df, preds3, val_pure, T3, {"horizon": 3, "split": "validation_purged"})
    results = pd.DataFrame(results)
    results.to_csv(OUT / "results_all_horizons.csv", index=False)
    primary = results[(results.horizon == 3) & (results.split == "test")].sort_values("MAE")
    primary.to_csv(OUT / "primary_test_future3.csv", index=False)

    test3 = (split == "test") & has3
    add("test future-3 common cohort n", int(test3.sum()))
    add("max |pred difference| conv_ewma vs Variant A (test)",
        float(np.max(np.abs(preds3["conv_ewma"] - preds3["variant_A"])[test3])))
    for other in ("conv_ewma", "form_off0_wt0_fixed", "form_off0_wt1_fixed", "form_off1_wt0_fixed"):
        add(f"mean |pred difference| {other} vs Variant A (test)",
            float(np.mean(np.abs(preds3[other] - preds3["variant_A"])[test3])))
        add(f"prediction correlation {other} vs Variant A (test)",
            float(np.corrcoef(preds3[other][test3], preds3["variant_A"][test3])[0, 1]))
    pd.DataFrame(checks).to_csv(OUT / "equivalence_checks.csv", index=False)

    # calibration sensitivity: purged train rows
    train_pure = train & (df.end_split_3 == "train").to_numpy()
    p_pure, _ = predictions(T3, train_pure)
    pd.DataFrame(table(df, p_pure, test3, T3)).sort_values("MAE").to_csv(
        OUT / "sensitivity_purged_train_calibration.csv", index=False)

    # ---- 5. subgroups (test, future-3) ----
    keep = ["variant_A", "matched_ewma", "conv_ewma", "conv_ewma_recursive", "form_off0_wt0",
            "last5", "season_to_date", "career_to_date"]
    sub = {n: preds3[n] for n in keep}
    buckets = pd.cut(df.matches_seen_before, [-1, 4, 9, 14, 29, 10_000],
                     labels=["0-4", "5-9", "10-14", "15-29", "30+"])
    for fname, col in [("history_depth", buckets), ("position", df.position_group)]:
        rows = []
        for level in [x for x in pd.unique(col[test3]) if pd.notna(x)]:
            m = test3 & (col == level).to_numpy()
            rows += table(df, sub, m, T3, {"group": level})
        pd.DataFrame(rows).sort_values(["group", "MAE"]).to_csv(OUT / f"by_{fname}.csv", index=False)

    # ranking: top-20% vs rest, within split
    rows = []
    for s in ("train", "validation", "test"):
        m = (split == s) & has3
        y = df[T3].to_numpy(float)[m]
        for n in keep:
            p = preds3[n][m]
            top = p >= np.quantile(p, 0.80)
            rows.append({"split": s, "method": n, "top20_mean": y[top].mean(),
                         "rest_mean": y[~top].mean(), "gap": y[top].mean() - y[~top].mean()})
    pd.DataFrame(rows).to_csv(OUT / "ranking_top20.csv", index=False)

    # ---- 6. rolling folds (same boundaries as Stage 6 Block 3) ----
    dt = pd.to_datetime(df.match_datetime_utc, utc=True)
    pre = np.isin(split, ["train", "validation"])
    q33, q66 = dt[pre].quantile([1 / 3, 2 / 3])
    val_mid = dt[split == "validation"].quantile(0.5)
    folds = [
        ("early-2023/24 -> later-2023/24", train & (dt < q33).to_numpy(), train & (dt >= q33).to_numpy()),
        ("2023/24 -> early-2024/25", train, (split == "validation") & (dt < val_mid).to_numpy()),
        ("2023/24+early-2024/25 -> later-2024/25",
         train | ((split == "validation") & (dt < val_mid).to_numpy()),
         (split == "validation") & (dt >= val_mid).to_numpy()),
    ]
    end_dt = dt.groupby(df.player_id).shift(-3)
    rows = []
    for fold, fit, ev in folds:
        inside = fit & has3 & (end_dt <= dt[fit].max()).to_numpy()
        fold_raw = {n: raw[n] for n in ("variant_A", "matched_ewma", "last5", "season_to_date",
                                        "career_to_date")}
        alphas = {}
        for name in ("conv_ewma", "conv_ewma_recursive"):
            j, _ = select_alpha(df, mats[name], inside, inside)
            fold_raw[name], alphas[name] = mats[name][:, j], GRID[j]
        ev3 = ev & has3
        for n, x in fold_raw.items():
            p = calibrate(df, x, T3, fit)[0]
            rows.append({"fold": fold, "method": n, "alpha": alphas.get(n),
                         **metrics_for(p[ev3], df[T3].to_numpy(float)[ev3])})
    pd.DataFrame(rows).to_csv(OUT / "temporal_folds.csv", index=False)

    # ---- 7. player-clustered bootstrap (test, future-3) ----
    cohort = df.loc[test3, ["player_id", T3]].copy()
    for n, p in preds3.items():
        cohort[n] = p[test3]
    pairs = [("variant_A", "matched_ewma"), ("variant_A", "conv_ewma"),
             ("variant_A", "conv_ewma_recursive"), ("conv_ewma", "last5"),
             ("conv_ewma", "season_to_date"), ("conv_ewma", "career_to_date"),
             ("variant_A", "form_off0_wt0"), ("variant_A", "form_off1_wt1"),
             ("form_off1_wt1", "form_off0_wt1"), ("form_off1_wt1", "form_off1_wt0"),
             ("form_off1_wt0_fixed", "form_off0_wt0_fixed"),
             ("form_off1_wt1_fixed", "form_off1_wt0_fixed"),
             ("form_off0_wt0", "conv_ewma")]
    rows = []
    for a, c in pairs:
        md, sd = bootstrap_diff(cohort, a, c, T3)
        rows.append({"first": a, "second": c,
                     "mae_diff": mae_on(df, preds3[a], test3) - mae_on(df, preds3[c], test3),
                     "ci_lo": np.percentile(md, 2.5), "ci_hi": np.percentile(md, 97.5),
                     "spearman_diff_mean": sd.mean(), "spearman_ci_lo": np.percentile(sd, 2.5),
                     "spearman_ci_hi": np.percentile(sd, 97.5)})
    pd.DataFrame(rows).to_csv(OUT / "bootstrap.csv", index=False)

    score_cross(df, new, b, w)
    print("done", chosen)


def score_cross(df, new, b, w):
    """History built from Score A or Score B, each evaluated against BOTH targets."""
    ref = df.candidate_score_A.dropna()
    p50, lo, hi = ref.quantile([0.50, 0.02, 0.98])
    scale = 25.0 / max(hi - p50, p50 - lo, 0.1)  # identical to Stage 6 Block 12
    d = df.copy()
    d["A"] = (50 + (d.candidate_score_A - p50) * scale).clip(0, 100)
    d["B"] = d.final_stage3_score_candidate
    assert d.A.notna().all()
    g = d.groupby("player_id", sort=False)
    for s in "AB":
        d[f"t{s}"] = (g[s].shift(-1) + g[s].shift(-2) + g[s].shift(-3)) / 3
    train = (d.split == "train").to_numpy()
    rows = []
    for target in "AB":
        col = f"t{target}"
        test = ((d.split == "test") & d[col].notna()).to_numpy()
        for hist in "AB":
            S = d[hist].to_numpy(float)
            preds = {
                "matched_form_alpha0.075": smooth(S - b, new, np.array([ALPHA_A]), w)[:, 0],
                "career_to_date": g[hist].transform(lambda s: s.expanding().mean()).to_numpy(float),
                "last5": g[hist].transform(lambda s: s.rolling(5, min_periods=1).mean()).to_numpy(float),
            }
            for n, x in preds.items():
                p = calibrate(d, x, col, train)[0]
                rows.append({"target_score": target, "history_score": hist, "method": n,
                             **metrics_for(p[test], d[col].to_numpy(float)[test])})
    pd.DataFrame(rows).to_csv(OUT / "score_cross.csv", index=False)


if __name__ == "__main__":
    main()
