"""Exploratory sensitivity analyses (PARAMETER_SENSITIVITY_PROTOCOL.md). 2023/24 fit, 2024/25 evaluation.
2025/26 rows are dropped before anything is computed. Frozen code is imported, never modified."""
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
D = Path(__file__).resolve().parents[1]
ROOT = D.parents[1]
EXP = ROOT / "experiments" / "prospective_validation"
sys.path.insert(0, str(EXP / "scripts"))

import numpy as np
import pandas as pd

import pipeline as P
import evaluate as E
import build_team_elo as TE

OUT = D / "results"
OUT.mkdir(exist_ok=True)
S3 = P.S3
KS = [0, 1, 2, 4, 8, 12, 16]
LAMS = [0, 0.25, 0.5, 0.75, 1.0, 1.5]
METHODS = ["variant_A", "conv_ewma", "prior50_ewma", "career_to_date", "last5"]
PAIRS = [("conv_ewma", "last5"), ("conv_ewma", "career_to_date"), ("variant_A", "conv_ewma"),
         ("prior50_ewma", "variant_A")]

inputs = P.load_inputs()
inputs = inputs[inputs.split.isin(["train", "validation"])].copy()
assert set(inputs.split) == {"train", "validation"}
TRAIN = inputs.split == "train"


def normalize(df, col, floor, cold):
    out = pd.Series(np.nan, index=df.index)
    binds = {}
    for g, sub, n_prior in P._groups_in_time(df):
        vals = sub[col]
        ref = vals[TRAIN.loc[sub.index]]
        med0 = ref.median()
        raw_iqr0 = ref.quantile(0.75) - ref.quantile(0.25)
        binds[g] = bool(raw_iqr0 < floor)
        iqr0 = max(raw_iqr0, floor)
        ex = vals.expanding(min_periods=1)
        med = P._take_prior(ex.median().to_numpy(), n_prior)
        q1 = P._take_prior(ex.quantile(0.25).to_numpy(), n_prior)
        q3 = P._take_prior(ex.quantile(0.75).to_numpy(), n_prior)
        iqr = np.maximum(q3 - q1, floor)
        warm = n_prior >= cold
        med, iqr = np.where(warm, med, med0), np.where(warm, iqr, iqr0)
        out.loc[sub.index] = (vals.to_numpy(float) - med) / iqr
    return out, binds


def z_frame(k, floor=0.1, cold=50):
    df = inputs.copy()
    z, binds = pd.DataFrame(index=df.index), []
    for feat in S3.ALL_RAW_COLS:
        prior = df.position_group.map(P._prior_rate(df, feat, TRAIN)).fillna(0)
        df["_s"] = S3.shrink_rate(df[feat].fillna(0), df.minutes_for_scoring, prior, k=float(k))
        z[feat], b = normalize(df, "_s", floor, cold)
        for g in S3.POSITIVE_FEATURES:
            if feat in S3.POSITIVE_FEATURES[g] + S3.NEGATIVE_FEATURES[g]:
                binds.append(b.get(g, False))
    return z, float(np.mean(binds))


def parts(z):
    pos = pd.Series(np.nan, index=inputs.index)
    neg = pd.Series(np.nan, index=inputs.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for g, feats in S3.POSITIVE_FEATURES.items():
            m = (inputs.position_group == g).to_numpy()
            cats = {}
            for f in feats:
                cats.setdefault(S3.FEATURE_CATEGORY[f], []).append(f)
            means = np.column_stack([np.nanmean(z.loc[m, fs].to_numpy(float), axis=1) for fs in cats.values()])
            pos.loc[m] = np.nanmean(means, axis=1)
            neg.loc[m] = np.nanmean(z.loc[m, S3.NEGATIVE_FEATURES[g]].to_numpy(float), axis=1)
    return pos, neg


def scored_from(pos, neg, lam):
    df = inputs.copy()
    raw = pos - lam * neg
    ref = raw[TRAIN].dropna()
    p50, lo, hi = ref.quantile([0.50, 0.02, 0.98])
    scale = 25.0 / max(hi - p50, p50 - lo, 0.1)
    df["score"] = (50 + (raw - p50) * scale).clip(0, 100)
    df["usable"] = df.score.notna()
    sel = df[TRAIN & df.score.notna()]
    means = sel.groupby("position_group").score.mean()
    prior_pos = {a: float(b) for a, b in means.items()}
    prior_pos["UNKNOWN"] = float(sel.score.mean())
    return df, {"position_prior": prior_pos, "offsets": {a: b - 50.0 for a, b in prior_pos.items()}}


def evaluate(scored, fitted, fixed=None):
    d, raw, mats, aux = P.predictors(scored, fitted)
    y = d.y3.to_numpy(float)
    tr, va = P.usable_rows(d, "train", 3, True), P.usable_rows(d, "validation", 3, True)
    alphas = {}
    for name, mat in mats.items():
        j, _ = P.select_alpha(mat, y, tr, va)
        raw[name], alphas[name] = mat[:, j], float(P.GRID[j])
        if fixed:
            raw[name + "@ref"] = mat[:, int(np.argmin(np.abs(P.GRID - fixed[name])))]
    preds = {n: P.calibrate(x, y, tr)[0] for n, x in raw.items()}
    for p in preds.values():
        va &= np.isfinite(p)
    return d, raw, preds, y, tr, va, alphas, aux


def mae(p, y, m):
    return float(np.mean(np.abs(p[m] - y[m])))


def forecast_rows(tag, d, preds, y, tr, va):
    rows, con = [], []
    cl = E.Clusters(d.player_id[va].to_numpy())
    const = float(y[tr].mean())
    sst = np.sum((y[va] - y[va].mean()) ** 2)
    for meth, p in preds.items():
        rows.append({**tag, "group": "ALL", "method": meth, "n": int(va.sum()), "MAE": mae(p, y, va),
                     "R2": float(1 - np.sum((y[va] - p[va]) ** 2) / sst),
                     "MAE_over_constant": mae(p, y, va) / float(np.mean(np.abs(y[va] - const)))})
        for g in ("ATT", "DEF", "GK", "MID"):
            m = va & (d.position_group == g).to_numpy()
            rows.append({**tag, "group": g, "method": meth, "n": int(m.sum()), "MAE": mae(p, y, m)})
    for a, b in PAIRS:
        for suffix in ("", "@ref"):
            aa = a + suffix if a + suffix in preds else a
            bb = b + suffix if b + suffix in preds else b
            if suffix and aa == a and bb == b:
                continue
            r = E.compare(cl, preds, y, va, aa, bb)
            con.append({**tag, "contrast": f"{a} - {b}", "coefficients": "reference" if suffix else "reselected",
                        "diff": r["mae_diff"], "lo": r["ci_lo"], "hi": r["ci_hi"], "n": r["n"]})
    return rows, con


def player_table(d, va_season):
    v = d[va_season]
    g = v.groupby("player_id")
    t = pd.DataFrame({"mean": g.score.mean(), "n": g.size(),
                      "pos": g.position_group.agg(lambda s: s.mode().iat[0])})
    return t[t.n >= 10]


# ---------------------------------------------------------------- reference and reproduction check
zref, bref = z_frame(8)
pos_ref, neg_ref = parts(zref)
sc_ref, fit_ref = scored_from(pos_ref, neg_ref, 0.5)
d0, raw0, preds0, y0, tr0, va0, alphas0, aux0 = evaluate(sc_ref, fit_ref)
rec = pd.read_csv(EXP / "outputs/metrics.csv")
rec = rec[(rec.pipeline == "B_train") & (rec.horizon == 3) & (rec.split == "validation")].set_index("method")
for m in METHODS:
    assert abs(mae(preds0[m], y0, va0) - rec.MAE_full[m]) < 1e-9, (m, mae(preds0[m], y0, va0), rec.MAE_full[m])
assert int(va0.sum()) == int(rec.n["variant_A"])
print("reference reproduces recorded validation MAE for", METHODS, "n =", int(va0.sum()), "alphas", alphas0, flush=True)

season_val = (d0.split == "validation").to_numpy()
ref_scores = d0.set_index(["match_id", "player_id"]).score
ref_players = player_table(d0, season_val)

# ---------------------------------------------------------------- S1-S3: k x lambda
if "fixed" not in sys.argv:
    score_rows, rank_rows, metric_rows, contrast_rows, part_rows, sample = [], [], [], [], [], []
    for k in KS:
        z, bind = (zref, bref) if k == 8 else z_frame(k)
        pos, neg = (pos_ref, neg_ref) if k == 8 else parts(z)
        for g in ("ATT", "DEF", "GK", "MID"):
            m = (inputs.position_group == g) & (inputs.split == "validation")
            for lam in LAMS:
                part_rows.append({"k": k, "lambda": lam, "group": g,
                                  "var_share_negative": float(np.var(lam * neg[m]) / np.var((pos - lam * neg)[m])),
                                  "corr_pos_neg": float(np.corrcoef(pos[m].fillna(0), neg[m].fillna(0))[0, 1])})
        for lam in LAMS:
            tag = {"k": k, "lambda": lam}
            sc, fitted = scored_from(pos, neg, lam)
            d, raw, preds, y, tr, va, alphas, aux = evaluate(sc, fitted, fixed=alphas0)
            r, c = forecast_rows(tag, d, preds, y, tr, va)
            metric_rows += r
            contrast_rows += c
            sv = (d.split == "validation").to_numpy()
            both = d[sv].set_index(["match_id", "player_id"])
            ref = ref_scores.reindex(both.index)
            for g in ("ALL", "ATT", "DEF", "GK", "MID"):
                gm = np.ones(len(both), bool) if g == "ALL" else (both.position_group == g).to_numpy()
                s = both.score[gm]
                score_rows.append({**tag, "group": g, "mean": s.mean(), "sd": s.std(),
                                   "corr_minutes": s.corr(both.minutes_for_scoring[gm]),
                                   "pearson_ref": s.corr(ref[gm]),
                                   "spearman_ref": s.rank().corr(ref[gm].rank()),
                                   "share_clipped": float(s.isin([0, 100]).mean()),
                                   "floor_binding_share": bind, **{f"alpha_{a}": b for a, b in alphas.items()}})
            pt = player_table(d, sv)
            j = pt.join(ref_players, how="inner", rsuffix="_ref")
            for g in ("ALL", "ATT", "DEF", "GK", "MID"):
                s = j if g == "ALL" else j[j.pos_ref == g]
                n_top = max(int(round(len(s) * 0.2)), 1)
                a, b = set(s["mean"].nlargest(n_top).index), set(s["mean_ref"].nlargest(n_top).index)
                rank_rows.append({**tag, "group": g, "players": len(s),
                                  "spearman": s["mean"].rank().corr(s["mean_ref"].rank()),
                                  "top_fifth_overlap": len(a & b) / n_top})
            if lam == 0.5 and k in (0, 2, 8, 16):
                sample.append(pd.DataFrame({"k": k, "score": both.score.to_numpy(),
                                            "minutes": both.minutes_for_scoring.to_numpy(),
                                            "group": both.position_group.to_numpy()}))
        print("done k", k, "floor binding", round(bind, 3), flush=True)
    for name, rows in [("kl_score", score_rows), ("kl_ranking", rank_rows), ("kl_metrics", metric_rows),
                       ("kl_contrasts", contrast_rows), ("kl_parts", part_rows)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    pd.concat(sample).to_parquet(OUT / "kl_score_sample.parquet")  # row level: do not publish

    # ---------------------------------------------------------------- S4: normalization floors
    rows, con, desc = [], [], []
    for k in (0, 8):
        for floor, cold in [(0.01, 50), (0.05, 50), (0.1, 50), (0.25, 50), (0.5, 50), (0.1, 25), (0.1, 100)]:
            z, bind = z_frame(k, floor, cold)
            sc, fitted = scored_from(*parts(z), 0.5)
            d, raw, preds, y, tr, va, alphas, aux = evaluate(sc, fitted, fixed=alphas0)
            tag = {"k": k, "iqr_floor": floor, "cold_start": cold}
            r, c = forecast_rows(tag, d, preds, y, tr, va)
            rows += r
            con += c
            sv = (d.split == "validation").to_numpy()
            both = d[sv].set_index(["match_id", "player_id"])
            desc.append({**tag, "floor_binding_share": bind,
                         "spearman_ref": both.score.rank().corr(ref_scores.reindex(both.index).rank()),
                         "corr_minutes": both.score.corr(both.minutes_for_scoring)})
        print("done floors k", k, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "floor_metrics.csv", index=False)
    pd.DataFrame(con).to_csv(OUT / "floor_contrasts.csv", index=False)
    pd.DataFrame(desc).to_csv(OUT / "floor_score.csv", index=False)

# ---------------------------------------------------------------- S5-S8: fixed target (reference score)
d, y, tr, va = d0, y0, tr0, va0
Pm = d.score.to_numpy(float)
new, off, conf = aux0["new"], aux0["offset"], d.minutes_confidence.to_numpy()
elo = d.elo_difference.to_numpy(float)
ref_pred = preds0["variant_A"]
cl = E.Clusters(d.player_id[va].to_numpy())
fixed_rows = []


def record(block, raw, calibrated=True, **setting):
    p = P.calibrate(raw, y, tr)[0] if calibrated else raw
    r = E.compare(cl, {"s": p, "ref": ref_pred, "ewma": preds0["conv_ewma"]}, y, va, "s", "ref")
    e = E.compare(cl, {"s": p, "ref": ref_pred, "ewma": preds0["conv_ewma"]}, y, va, "s", "ewma")
    fixed_rows.append({"block": block, **setting, "MAE": mae(p, y, va), "diff_ref": r["mae_diff"],
                       "ref_lo": r["ci_lo"], "ref_hi": r["ci_hi"], "diff_ewma": e["mae_diff"],
                       "ewma_lo": e["ci_lo"], "ewma_hi": e["ci_hi"]})


def run_rating(alpha, w, gamma=0.0, elo_d=elo, floor=1.0, m0=15.0, init=50.0):
    """State in score units: s = 50 + (R - 1500)/40, alpha = K/40."""
    out = np.empty(len(Pm))
    for i in range(len(Pm)):
        if new[i]:
            s, seen = init, 0
        e = s + off[i]
        if gamma:
            e = min(max(e, 0.0), 100.0) + gamma * elo_d[i]
        e = min(max(e, 0.0), 100.0)
        dec = floor + (1 - floor) / (1 + seen / m0)
        s = s + alpha * dec * w[i] * (Pm[i] - e)
        out[i] = s
        seen += 1
    return out


W = {t: np.array([t[0] if c == "LOW" else t[1] if c == "MEDIUM" else t[2] for c in conf])
     for t in [(1, 1, 1), (0.7, 0.85, 1), (0.4, 0.7, 1), (0.2, 0.6, 1)]}
wd = W[(0.4, 0.7, 1)]
check = run_rating(0.075, wd)
assert np.max(np.abs(check - (50 + (raw0["variant_A"] - 1500) / 40))) < 1e-8, "state form differs from rating"
print("score-unit recursion equals the recorded Variant A recursion", flush=True)
assert np.max(np.abs(run_rating(0.075, wd, gamma=0.03) - (50 + (raw0["variant_B"] - 1500) / 40))) < 1e-8
assert np.max(np.abs(run_rating(0.075, wd, gamma=0.03, floor=0.4) - (50 + (raw0["variant_C"] - 1500) / 40))) < 1e-8
for a in [0.025, 0.05, 0.075, 0.10, 0.15, 0.20]:
    for t, w in W.items():
        record("alpha_weights", run_rating(a, w), alpha=a, weights=str(t))
for g in [0, 0.01, 0.02, 0.03, 0.05]:
    record("opposition", run_rating(0.075, wd, gamma=g), gamma=g)
foundation = pd.read_parquet(P.PROCESSED / "player_match_foundation.parquet")
comp = pd.read_parquet(P.PROCESSED / "raw" / "matches.parquet")
comp_id = comp[comp.match_id.isin(inputs.match_id)].competition_id.mode().iat[0]
key = d[["match_id", "team_id"]].merge(foundation[["match_id", "team_id", "opponent_team_id"]].drop_duplicates(),
                                       on=["match_id", "team_id"], how="left")
for k_elo in (10, 20, 40):
    for home in (0, 60, 100):
        TE.K = float(k_elo)
        h = TE.build_elo(comp_id, float(home))
        long = pd.concat([h[["match_id", f"{side}_team_id", f"pre_match_{side}_elo"]].set_axis(["match_id", "team_id", "elo"], axis=1)
                          for side in ("home", "away")]).set_index(["match_id", "team_id"]).elo
        own = long.reindex(pd.MultiIndex.from_frame(key[["match_id", "team_id"]])).to_numpy(float)
        opp = long.reindex(pd.MultiIndex.from_arrays([key.match_id, key.opponent_team_id])).to_numpy(float)
        diff = own - opp
        assert np.isfinite(diff[va | tr]).all()
        if k_elo == 20 and home == 60:
            assert np.max(np.abs(diff - elo)[va | tr]) < 1e-6, "team Elo does not reproduce"
        record("team_elo", run_rating(0.075, wd, gamma=0.03, elo_d=diff), elo_k=k_elo, home=home)
TE.K = 20.0
for floor in (0.2, 0.4, 0.7, 1.0):
    for m0 in (5, 15, 30):
        record("history_no_opposition", run_rating(0.075, wd, floor=floor, m0=m0), floor=floor, m0=m0)
for init in (45, 48, 50, 52, 55):
    record("initial_state", run_rating(0.075, wd, init=float(init)), init=init)
record("calibration", run_rating(0.075, wd) + off, calibrated=False, calibration="none (state + offset)")
record("calibration", run_rating(0.075, wd), calibrated=False, calibration="none (state)")
record("calibration", raw0["variant_A"], calibration="linear 2023/24")
pd.DataFrame(fixed_rows).to_csv(OUT / "fixed_target.csv", index=False)

# smoothing coefficient curves on validation
curves = []
for name in ("conv_ewma", "prior50_ewma"):
    _, _, mats, _ = P.predictors(sc_ref, fit_ref)[0:4]
    _, curve = P.select_alpha(mats[name], y0, tr0, va0)
    curves += [{"method": name, "alpha": float(a), "validation_mae": float(m)} for a, m in zip(P.GRID, curve)]
pd.DataFrame(curves).to_csv(OUT / "alpha_curves.csv", index=False)
print("ALL DONE", flush=True)
