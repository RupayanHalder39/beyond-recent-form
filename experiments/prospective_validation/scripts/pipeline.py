"""
Parametrized rebuild of: performance score -> predictors -> targets -> evaluation frame.
Reuses the existing constants and helper functions; existing files are imported, never modified.
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parents[1]
# BRF_PROCESSED points the pipeline at another input folder (used for the synthetic demo and tests).
PROCESSED = Path(os.environ.get("BRF_PROCESSED") or BASE / "data" / "processed")
for p in (BASE / "src/features", BASE / "src/models", BASE / "src/analysis",
          BASE / "experiments/ewma_equivalence"):
    sys.path.insert(0, str(p))

import build_player_match_performance as S3  # noqa: E402
from build_dynamic_player_rating import (  # noqa: E402
    CONFIDENCE_WEIGHT, K_BASE, RATING_SCALE, INITIAL_RATING, OPPONENT_SCALE, POSITION_BASELINE,
    history_decay)
from run_ewma_equivalence import GRID, smooth, ewma_adjusted, ewma_first_obs  # noqa: E402

CFG = json.loads((HERE / "configs" / "experiment.json").read_text())
SPLIT = CFG["seasons"]
HORIZONS = CFG["horizons"]
FLOOR = CFG["cold_start_floor"]
KEY = ["match_id", "player_id"]
ORIGINAL_PRIOR = {"GK": 51.68, "MID": 51.13, "DEF": 50.90, "ATT": 50.62, "UNKNOWN": 51.00}


def load_inputs():
    f = pd.read_parquet(PROCESSED / "player_match_foundation.parquet")
    st = pd.read_parquet(PROCESSED / "raw" / "player_match_stats_total_championship.parquet")
    for c in S3.ALL_RAW_COLS + ["minutes_played"]:
        st[c] = pd.to_numeric(st[c], errors="coerce")
    f = f.drop(columns=[c for c in ("goals", "assists") if c in f.columns])
    df = f.merge(st[KEY[::-1] + ["minutes_played"] + S3.ALL_RAW_COLS], on=["player_id", "match_id"],
                 how="left", suffixes=("", "_stats"))
    group = df.position_code.map(S3.FINE_TO_GROUP4)
    fallback = group.isna() & df.coarse_role.notna()
    group.loc[fallback] = df.loc[fallback, "coarse_role"].map(S3.COARSE_TO_GROUP)
    df["position_group"] = group.fillna("UNKNOWN")
    mp = df.minutes_played_stats if "minutes_played_stats" in df.columns else df.minutes_played
    df["minutes_for_scoring"] = pd.to_numeric(mp, errors="coerce")
    df = df[df.minutes_for_scoring.notna() & (df.minutes_for_scoring != 0)].copy()
    m = df.minutes_for_scoring
    df["minutes_confidence"] = np.where(m < S3.MIN_MINUTES_FULL, "LOW",
                                        np.where(m < 60, "MEDIUM", "HIGH"))
    df["match_datetime_utc"] = pd.to_datetime(df.match_datetime_utc, utc=True)
    df["split"] = df.season_id.astype(str).map(SPLIT)
    return df  # row order = foundation order, as in the original script


# ---------------------------------------------------------------- strictly-earlier statistics
def _strict_index(ts: np.ndarray) -> np.ndarray:
    """For timestamps sorted ascending: number of rows with a strictly earlier timestamp."""
    return np.searchsorted(ts, ts, side="left")


def _take_prior(cumulative: np.ndarray, n_prior: np.ndarray) -> np.ndarray:
    out = np.full(len(n_prior), np.nan)
    has = n_prior > 0
    out[has] = cumulative[n_prior[has] - 1]
    return out


def _groups_in_time(df):
    for g, sub in df.groupby("position_group"):
        sub = sub.sort_values(["match_datetime_utc", "match_id", "player_id"], kind="stable")
        yield g, sub, _strict_index(sub.match_datetime_utc.astype("int64").to_numpy())


def _prior_rate(df, feat, fit_mask):
    rel = df[fit_mask & df.minutes_confidence.isin(["MEDIUM", "HIGH"])]
    return (rel.groupby("position_group")[feat].sum()
            / (rel.groupby("position_group").minutes_for_scoring.sum() / 90.0))


def _online_prior(df, feat):
    out = pd.Series(np.nan, index=df.index)
    for _, sub, n_prior in _groups_in_time(df):
        rel = sub.minutes_confidence.isin(["MEDIUM", "HIGH"]).to_numpy()
        num = np.cumsum(np.where(rel, sub[feat].fillna(0).to_numpy(float), 0.0))
        den = np.cumsum(np.where(rel, sub.minutes_for_scoring.to_numpy(float) / 90.0, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            out.loc[sub.index] = _take_prior(num, n_prior) / _take_prior(den, n_prior)
    return out


def _normalize(df, col, mode, fit_mask):
    """mode: 'expanding' (strictly earlier, cold start from fit_mask rows), 'static' (fit_mask
    median/IQR for every row), 'online' (strictly earlier only; NaN until FLOOR observations)."""
    out = pd.Series(np.nan, index=df.index)
    fitted = {}
    for g, sub, n_prior in _groups_in_time(df):
        vals = sub[col]
        if mode != "online":
            ref = vals[fit_mask.loc[sub.index]]
            med0 = ref.median()
            iqr0 = max(ref.quantile(0.75) - ref.quantile(0.25), 0.1)
            fitted[g] = (float(med0), float(iqr0))
        if mode == "static":
            out.loc[sub.index] = (vals - med0) / iqr0
            continue
        ex = vals.expanding(min_periods=1)
        med = _take_prior(ex.median().to_numpy(), n_prior)
        q1 = _take_prior(ex.quantile(0.25).to_numpy(), n_prior)
        q3 = _take_prior(ex.quantile(0.75).to_numpy(), n_prior)
        iqr = np.maximum(q3 - q1, 0.1)
        warm = n_prior >= FLOOR
        if mode == "online":
            med, iqr = np.where(warm, med, np.nan), np.where(warm, iqr, np.nan)
        else:
            med, iqr = np.where(warm, med, med0), np.where(warm, iqr, iqr0)
        out.loc[sub.index] = (vals.to_numpy(float) - med) / iqr
    return out, fitted


def _composite(df, z, equal_weight=False):
    """Score B (category balanced) from a frame of z columns."""
    out = pd.Series(np.nan, index=df.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for g, pos in S3.POSITIVE_FEATURES.items():
            m = (df.position_group == g).to_numpy()
            cats = {}
            for f in pos:
                cats.setdefault(S3.FEATURE_CATEGORY[f], []).append(f)
            means = np.column_stack([np.nanmean(z.loc[m, fs].to_numpy(float), axis=1)
                                     for fs in cats.values()])
            neg = np.nanmean(z.loc[m, S3.NEGATIVE_FEATURES[g]].to_numpy(float), axis=1)
            out.loc[m] = np.nanmean(means, axis=1) - 0.5 * neg
    return out


def burn_in_end(df):
    t = df[df.split == "train"].drop_duplicates("match_id").match_datetime_utc
    return t.quantile(CFG["burn_in_quantile"])


def build_score(df, pipeline):
    """Returns (frame with 'score' and 'usable', dict of every data-fitted quantity)."""
    df = df.copy()
    everything = pd.Series(True, index=df.index)
    train = df.split == "train"
    if pipeline in ("B_train", "B_static"):
        fit = train
    elif pipeline == "C_online":
        end = burn_in_end(df)
        fit = df.match_datetime_utc <= end
    else:
        fit = everything
    fitted = {"pipeline": pipeline, "fit_rows": int(fit.sum()), "prior_rate": {}, "cold_start": {}}

    z = pd.DataFrame(index=df.index)
    for feat in S3.ALL_RAW_COLS:
        if pipeline == "C_online":
            prior = _online_prior(df, feat)
        else:
            table = _prior_rate(df, feat, fit)
            fitted["prior_rate"][feat] = {k: float(v) for k, v in table.items()}
            prior = df.position_group.map(table).fillna(0)
        df["_s"] = S3.shrink_rate(df[feat].fillna(0), df.minutes_for_scoring, prior)
        if pipeline in ("original", "A_retro"):
            z[feat], _ = S3.expanding_robust_zscore(df, "_s", "position_group", "match_datetime_utc")
        else:
            mode = {"B_train": "expanding", "S0_tiefix": "expanding", "B_static": "static",
                    "C_online": "online"}[pipeline]
            z[feat], cold = _normalize(df, "_s", mode, fit)
            if cold:
                fitted["cold_start"][feat] = cold
    df = df.drop(columns="_s")
    raw = _composite(df, z)
    if pipeline == "C_online":
        # a composite is only defined once every feature of the position is past warm-up
        for g, pos in S3.POSITIVE_FEATURES.items():
            m = df.position_group == g
            cold = z.loc[m, pos + S3.NEGATIVE_FEATURES[g]].isna().any(axis=1)
            raw.loc[cold[cold].index] = np.nan

    ref = raw[fit].dropna()
    p50, lo, hi = ref.quantile([0.50, 0.02, 0.98])
    scale = 25.0 / max(hi - p50, p50 - lo, 0.1)
    df["score"] = (50 + (raw - p50) * scale).clip(0, 100)
    fitted["scale_quantiles"] = {"p02": float(lo), "p50": float(p50), "p98": float(hi)}

    df["usable"] = df.score.notna()
    if pipeline == "C_online":
        df["usable"] &= df.match_datetime_utc > end
        fitted["burn_in_end"] = str(end)

    if pipeline in ("original", "A_retro", "S0_tiefix"):
        prior_pos = dict(ORIGINAL_PRIOR)
        offsets = dict(POSITION_BASELINE)
    else:
        sel = df[fit & df.score.notna()]
        means = sel.groupby("position_group").score.mean()
        prior_pos = {k: float(v) for k, v in means.items()}
        prior_pos["UNKNOWN"] = float(sel.score.mean())
        offsets = {k: v - 50.0 for k, v in prior_pos.items()}
    fitted["position_prior"], fitted["offsets"] = prior_pos, offsets
    return df, fitted


# ---------------------------------------------------------------- predictors and targets
def ratings(P, new, offset, gain_w, elo_diff, variant):
    """Same update as run_variant, one player at a time (each player's state is independent and a
    player appears once per match). Returns post-match ratings and the number of clipped rows."""
    out = np.empty(len(P))
    clipped = 0
    for i in range(len(P)):
        if new[i]:
            r, seen = INITIAL_RATING, 0
        e = 50.0 + offset[i] + (r - INITIAL_RATING) / RATING_SCALE
        if variant != "A":
            e = min(max(e, 0.0), 100.0) + OPPONENT_SCALE * elo_diff[i]
        c = min(max(e, 0.0), 100.0)
        clipped += c != e
        d = history_decay(seen) if variant == "C" else 1.0
        r = r + K_BASE * d * gain_w[i] * (P[i] - c)
        out[i] = r
        seen += 1
    return out, clipped


def predictors(scored, fitted):
    """Frame (sorted by player then time) with every fixed predictor and every grid smoother."""
    d = scored[scored.usable].sort_values(["player_id", "match_datetime_utc", "match_id"])
    d = d.reset_index(drop=True)
    P = d.score.to_numpy(float)
    new = (d.player_id != d.player_id.shift()).to_numpy()
    b = d.position_group.map(fitted["offsets"]).fillna(fitted["offsets"]["UNKNOWN"]).to_numpy(float)
    w = d.minutes_confidence.map(CONFIDENCE_WEIGHT).to_numpy(float)
    elo = d.elo_difference.to_numpy(float)
    raw, clip = {}, {}
    for v in "ABC":
        raw[f"variant_{v}"], clip[v] = ratings(P, new, b, w, elo, v)
    raw["matched_ewma"] = smooth(P - b, new, np.array([K_BASE / RATING_SCALE]), w)[:, 0]
    g = d.groupby("player_id", sort=False).score
    for n in (1, 3, 5):
        raw[f"last{n}"] = g.transform(lambda s: s.rolling(n, min_periods=1).mean()).to_numpy()
    raw["career_to_date"] = g.transform(lambda s: s.expanding().mean()).to_numpy()
    raw["season_to_date"] = d.groupby(["player_id", "season_id"], sort=False).score.transform(
        lambda s: s.expanding().mean()).to_numpy()
    raw["position_prior"] = d.position_group.map(fitted["position_prior"]).fillna(
        fitted["position_prior"]["UNKNOWN"]).to_numpy(float)
    mats = {"conv_ewma": ewma_adjusted(P, new, GRID),
            "conv_ewma_recursive": ewma_first_obs(P, new, GRID),
            "prior50_ewma": smooth(P, new, GRID)}
    d["matches_seen_before"] = d.groupby("player_id").cumcount()
    pg = d.groupby("player_id", sort=False)
    for h in HORIZONS:
        total = sum(pg.score.shift(-k) for k in range(1, h + 1))
        d[f"y{h}"] = total / h
        d[f"end_split{h}"] = pg.split.shift(-h)
        d[f"end_ts{h}"] = pg.match_datetime_utc.shift(-h)
    return d, raw, mats, {"offset": b, "weight": w, "new": new, "clipped": clip}


# ---------------------------------------------------------------- calibration / selection
def has_target(d, h):
    return d[f"y{h}"].notna().to_numpy()


def usable_rows(d, split, h, purge):
    m = (d.split == split).to_numpy() & has_target(d, h)
    if purge:
        m &= (d[f"end_split{h}"] == split).to_numpy()
    return m


def calibrate(x, y, fit):
    xf, yf = x[fit], y[fit]
    xm, ym = xf.mean(), yf.mean()
    var = np.sum((xf - xm) ** 2)
    b = np.sum((xf - xm) * (yf - ym)) / var if var > 0 else 0.0
    return (ym - b * xm) + b * x, (float(ym - b * xm), float(b))


def select_alpha(mat, y, fit, sel):
    mae = np.array([np.mean(np.abs(calibrate(mat[:, j], y, fit)[0][sel] - y[sel]))
                    for j in range(mat.shape[1])])
    return int(np.argmin(mae)), mae


def run_pipeline(df_inputs, pipeline):
    """Everything up to fitted predictions. 'original' = unpurged train calibration."""
    scored, fitted = build_score(df_inputs, pipeline)
    d, raw, mats, aux = predictors(scored, fitted)
    purge = pipeline != "original"
    y3 = d.y3.to_numpy(float)
    train3 = usable_rows(d, "train", 3, purge)
    val3 = usable_rows(d, "validation", 3, True)
    alphas, curves = {}, {}
    for name, mat in mats.items():
        j, curve = select_alpha(mat, y3, train3, val3)
        raw[name], alphas[name], curves[name] = mat[:, j], float(GRID[j]), curve
    preds, params = {}, {}
    for h in HORIZONS:
        y = d[f"y{h}"].to_numpy(float)
        fit = usable_rows(d, "train", h, purge)
        preds[h], params[h] = {}, {}
        for name, x in raw.items():
            preds[h][name], params[h][name] = calibrate(x, y, fit)
    return {"pipeline": pipeline, "purge": purge, "scored": scored, "fitted": fitted, "d": d,
            "raw": raw, "mats": mats, "aux": aux, "alphas": alphas, "curves": curves,
            "preds": preds, "params": params}
