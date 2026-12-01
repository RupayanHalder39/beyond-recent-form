"""Runs every pipeline in the protocol and writes the combined result tables."""
import json

import numpy as np
import pandas as pd
from scipy import stats

import pipeline as P
from evaluate_dynamic_rating import metrics_for
from bootstrap_predictive_comparisons import bootstrap_diff

OUT = P.HERE / "outputs"
SEED, N_BOOT = P.CFG["seed"], P.CFG["bootstrap_draws"]
PAIRS = [("variant_A", "last5"), ("variant_A", "season_to_date"), ("variant_A", "career_to_date"),
         ("variant_A", "variant_B"), ("variant_A", "variant_C"), ("variant_A", "conv_ewma"),
         ("variant_A", "conv_ewma_recursive"), ("variant_A", "prior50_ewma"),
         ("conv_ewma", "last5"), ("conv_ewma", "season_to_date"), ("conv_ewma", "career_to_date"),
         ("prior50_ewma", "conv_ewma"), ("prior50_ewma", "last5"),
         ("prior50_ewma", "career_to_date"), ("matched_ewma", "variant_A")]
SPEARMAN_PAIRS = [("variant_A", "conv_ewma"), ("conv_ewma", "career_to_date"),
                  ("prior50_ewma", "variant_A"), ("variant_A", "career_to_date")]
SPEARMAN_PIPELINES = ("A_retro", "B_train", "C_online")
BUCKETS = [(-1, 4, "0-4"), (4, 9, "5-9"), (9, 14, "10-14"), (14, 29, "15-29"), (29, 10**6, "30+")]


class Clusters:
    """Player-clustered resamples; same RNG sequence as the existing bootstrap script."""

    def __init__(self, player_ids, n_boot=N_BOOT, seed=SEED):
        self.players, self.code = np.unique(player_ids, return_inverse=True)
        rng = np.random.default_rng(seed)
        n = len(self.players)
        self.draws = np.stack([rng.choice(n, size=n, replace=True) for _ in range(n_boot)])

    def sums(self, values):
        per_player = np.bincount(self.code, weights=values, minlength=len(self.players))
        return per_player[self.draws].sum(axis=1)

    def mae(self, pred, y):
        return self.sums(np.abs(pred - y)) / self.sums(np.ones(len(y)))


def interval(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def compare(cl, preds, y, mask, a, b):
    ma, mb = cl.mae(preds[a][mask], y[mask]), cl.mae(preds[b][mask], y[mask])
    pa = np.mean(np.abs(preds[a][mask] - y[mask]))
    pb = np.mean(np.abs(preds[b][mask] - y[mask]))
    lo, hi = interval(ma - mb)
    rlo, rhi = interval((mb - ma) / mb * 100)
    return {"first": a, "second": b, "n": int(mask.sum()), "mae_first": pa, "mae_second": pb,
            "mae_diff": pa - pb, "ci_lo": lo, "ci_hi": hi,
            "relative_reduction_pct": (pb - pa) / pb * 100, "rel_ci_lo": rlo, "rel_ci_hi": rhi}


def cohort(res, split, h):
    d = res["d"]
    m = P.usable_rows(d, split, h, res["purge"] or split != "train")
    if not res["purge"]:
        m = (d.split == split).to_numpy() & P.has_target(d, h)
    for p in res["preds"][h].values():
        m &= np.isfinite(p)
    return m


def evaluate(res, rows):
    name, d = res["pipeline"], res["d"]
    tag = {"pipeline": name}
    for h in P.HORIZONS:
        y = d[f"y{h}"].to_numpy(float)
        for split in ("validation", "test"):
            m = cohort(res, split, h)
            for meth, p in res["preds"][h].items():
                met = metrics_for(p[m], y[m])
                rows["metrics"].append({**tag, "horizon": h, "split": split, "method": meth, **met,
                                        "MAE_full": np.mean(np.abs(p[m] - y[m])),
                                        "players": d.player_id[m].nunique()})
        m = cohort(res, "test", h)
        cl = Clusters(d.player_id[m].to_numpy())
        for a, b in PAIRS:
            rows["bootstrap"].append({**tag, "horizon": h, **compare(cl, res["preds"][h], y, m, a, b)})

    preds, y = res["preds"][3], d.y3.to_numpy(float)
    test = cohort(res, "test", 3)

    if name in SPEARMAN_PIPELINES:
        c = d.loc[test, ["player_id", "y3"]].copy()
        for meth in preds:
            c[meth] = preds[meth][test]
        for a, b in SPEARMAN_PAIRS:
            _, sd = bootstrap_diff(c, a, b, "y3")
            lo, hi = interval(sd)
            rows["spearman"].append({**tag, "first": a, "second": b,
                                     "spearman_diff": stats.spearmanr(c[a], c.y3)[0]
                                     - stats.spearmanr(c[b], c.y3)[0], "ci_lo": lo, "ci_hi": hi})

    # ranking gaps (threshold fixed on the full cohort, players resampled)
    for split in ("train", "validation", "test"):
        m = cohort(res, split, 3)
        yy = y[m]
        cl = Clusters(d.player_id[m].to_numpy())
        gaps = {}
        for meth, p in preds.items():
            top = (p[m] >= np.quantile(p[m], 0.80)).astype(float)
            point = yy[top == 1].mean() - yy[top == 0].mean()
            with np.errstate(invalid="ignore", divide="ignore"):
                boot = cl.sums(yy * top) / cl.sums(top) - cl.sums(yy * (1 - top)) / cl.sums(1 - top)
            gaps[meth] = (point, boot, float(top.mean()))
        for meth, (point, boot, share) in gaps.items():
            lo, hi = interval(boot)
            diff = boot - gaps["career_to_date"][1]
            rows["ranking"].append({**tag, "split": split, "method": meth, "gap": point,
                                    "ci_lo": lo, "ci_hi": hi, "top_share": share,
                                    "gap_minus_career": point - gaps["career_to_date"][0],
                                    "diff_ci_lo": interval(diff)[0], "diff_ci_hi": interval(diff)[1]})

    # position and history depth
    seen = d.matches_seen_before.to_numpy()
    groups = [("position", g, (d.position_group == g).to_numpy()) for g in ("ATT", "DEF", "GK", "MID")]
    groups += [("history", lab, (seen > lo) & (seen <= hi)) for lo, hi, lab in BUCKETS]
    for kind, level, gm in groups:
        m = test & gm
        if m.sum() == 0:
            continue
        for meth, p in preds.items():
            rows["subgroups"].append({**tag, "kind": kind, "level": level, "method": meth,
                                      **metrics_for(p[m], y[m]), "players": d.player_id[m].nunique()})
        cl = Clusters(d.player_id[m].to_numpy())
        for a, b in [("variant_A", "last5"), ("variant_A", "career_to_date"),
                     ("conv_ewma", "career_to_date"), ("conv_ewma", "last5"),
                     ("prior50_ewma", "variant_A"), ("prior50_ewma", "last5")]:
            rows["subgroup_bootstrap"].append({**tag, "kind": kind, "level": level,
                                               **compare(cl, preds, y, m, a, b)})
    folds(res, rows)
    diagnostics(res, rows)


def folds(res, rows):
    d, purge, y = res["d"], res["purge"], res["d"].y3.to_numpy(float)
    split, ts, end = d.split.to_numpy(), d.match_datetime_utc, d.end_ts3
    pre = np.isin(split, ["train", "validation"])
    q33, q66 = ts[pre].quantile([1 / 3, 2 / 3])
    mid = ts[split == "validation"].quantile(0.5)
    train, val = split == "train", split == "validation"
    early, late = (ts < mid).to_numpy(), (ts >= mid).to_numpy()
    spec = [("early-2023/24 -> later-2023/24", train & (ts < q33).to_numpy(),
             train & (ts >= q33).to_numpy()),
            ("2023/24 -> early-2024/25", train, val & early),
            ("2023/24+early-2024/25 -> later-2024/25", train | (val & early), val & late)]
    for fold, fit_w, eval_w in spec:
        masks = []
        for w in (fit_w, eval_w):
            m = w & P.has_target(d, 3)
            if purge:
                # the last target appearance must itself lie inside the same window
                m &= (end <= ts[w].max()).to_numpy()
            masks.append(m)
        fit, ev = masks
        raw = {k: res["raw"][k] for k in res["raw"] if k not in res["mats"]}
        alphas = {}
        for name, mat in res["mats"].items():
            j, _ = P.select_alpha(mat, y, fit, fit)
            raw[name], alphas[name] = mat[:, j], float(P.GRID[j])
        for meth, x in raw.items():
            p, _ = P.calibrate(x, y, fit)
            rows["folds"].append({"pipeline": res["pipeline"], "fold": fold, "method": meth,
                                  "alpha": alphas.get(meth), "fit_n": int(fit.sum()),
                                  **metrics_for(p[ev], y[ev])})


def diagnostics(res, rows):
    name, d = res["pipeline"], res["d"]
    for split in ("train", "validation", "test"):
        for h in P.HORIZONS:
            has = (d.split == split).to_numpy() & P.has_target(d, h)
            cross = has & (d[f"end_split{h}"] != split).to_numpy()
            kept = P.usable_rows(d, split, h, res["purge"])
            rows["boundaries"].append({
                "pipeline": name, "split": split, "horizon": h, "rows_with_target": int(has.sum()),
                "targets_crossing": int(cross.sum()), "rows_used": int(kept.sum()),
                "crossing_among_used": int((kept & cross).sum())})
        m = (d.split == split).to_numpy()
        rows["score"].append({"pipeline": name, "split": split, "rows": int(m.sum()),
                              "score_mean": d.score[m].mean(), "score_sd": d.score[m].std(),
                              "share_at_0_or_100": float(d.score[m].isin([0, 100]).mean()),
                              "target3_sd": d.y3[m].std()})
    for meth, a in res["alphas"].items():
        curve = res["curves"][meth]
        near = P.GRID[curve <= curve.min() + 0.002]
        rows["alphas"].append({"pipeline": name, "method": meth, "alpha": a,
                               "validation_mae": curve.min(), "within_0.002_lo": near.min(),
                               "within_0.002_hi": near.max(),
                               "at_grid_edge": a in (P.GRID[0], P.GRID[-1])})
    for h, per_method in res["params"].items():
        for meth, (a, b) in per_method.items():
            rows["calibration"].append({"pipeline": name, "horizon": h, "method": meth,
                                        "intercept": a, "slope": b})
    rows["equivalence"].append({
        "pipeline": name,
        "max_abs_state_diff_A_vs_matched": float(np.max(np.abs(
            50 + (res["raw"]["variant_A"] - 1500) / 40 - res["raw"]["matched_ewma"]))),
        "max_abs_pred_diff": float(np.max(np.abs(
            res["preds"][3]["variant_A"] - res["preds"][3]["matched_ewma"]))),
        **{f"clipped_{v}": int(n) for v, n in res["aux"]["clipped"].items()}})


def main():
    OUT.mkdir(exist_ok=True)
    inputs = P.load_inputs()
    keys = ["metrics", "bootstrap", "spearman", "ranking", "subgroups", "subgroup_bootstrap",
            "folds", "boundaries", "score", "alphas", "calibration", "equivalence"]
    rows = {k: [] for k in keys}
    scores = {}
    for name in P.CFG["pipelines"]:
        res = P.run_pipeline(inputs, name)
        evaluate(res, rows)
        (OUT / f"fitted_parameters_{name}.json").write_text(json.dumps(res["fitted"], indent=1))
        keep = res["d"][P.KEY + ["split", "position_group", "score", "matches_seen_before", "y3",
                                 "end_split3"]].copy()
        for meth, p in res["preds"][3].items():
            keep[f"pred_{meth}"] = p
        (P.HERE / "data").mkdir(exist_ok=True)  # row-level predictions, ignored by Git
        keep.to_parquet(P.HERE / "data" / f"predictions_{name}.parquet")
        scores[name] = res["scored"].set_index(P.KEY).score
        print(name, res["alphas"], flush=True)
    for k, v in rows.items():
        pd.DataFrame(v).to_csv(OUT / f"{k}.csv", index=False)
    s = pd.DataFrame(scores)
    comp = [{"pipeline": n, "common_rows": int((s[n].notna() & s.original.notna()).sum()),
             "pearson_with_original": s[n].corr(s.original),
             "spearman_with_original": s[n].corr(s.original, method="spearman"),
             "mean_abs_diff": (s[n] - s.original).abs().mean()} for n in s.columns]
    pd.DataFrame(comp).to_csv(OUT / "score_vs_original.csv", index=False)


if __name__ == "__main__":
    main()
