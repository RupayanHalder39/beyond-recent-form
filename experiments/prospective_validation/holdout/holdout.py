"""
Locked temporal holdout: 2025/26 Championship matches after the study cutoff. See LOCK.md.

    python holdout.py dryrun   # already-seen data only; never reads a holdout statistic
    python holdout.py lock     # write manifest.sha256
    python holdout.py run      # extract, check, score, evaluate -- ONCE
"""
import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
HOLD = Path(__file__).resolve().parent
EXP = HOLD.parent
BASE = EXP.parents[1]
RAW = BASE / "data" / "processed" / "raw"
sys.path[:0] = [str(EXP / "scripts"), str(BASE / "src" / "data")]
import pipeline as P  # noqa: E402
import evaluate as E  # noqa: E402
from extract_sql_tables import DATA_SQL, _copy_block_line_range  # noqa: E402
from extract_stats_total_scoped import COLUMNS  # noqa: E402

SEASON = "191644"
CUTOFF = pd.Timestamp("2026-03-11 23:59", tz="UTC")
METHODS = ["variant_A", "conv_ewma", "prior50_ewma", "conv_ewma_recursive", "career_to_date",
           "season_to_date", "last5", "last3", "last1", "position_prior"]  # B and C need team Elo
PRIMARY = [("conv_ewma", "career_to_date"), ("conv_ewma", "last5"),
           ("prior50_ewma", "conv_ewma"), ("variant_A", "prior50_ewma")]
SECONDARY = [("variant_A", "career_to_date"), ("variant_A", "last5"), ("variant_A", "conv_ewma"),
             ("prior50_ewma", "career_to_date"), ("prior50_ewma", "last5")]
HORIZONS = {3: "primary", 1: "secondary", 5: "secondary"}
LOCKED_FILES = [
    HOLD / "holdout.py", HOLD / "LOCK.md", EXP / "scripts/pipeline.py", EXP / "scripts/evaluate.py",
    EXP / "configs/experiment.json", EXP / "outputs/fitted_parameters_B_train.json",
    EXP / "outputs/calibration.csv", EXP / "outputs/alphas.csv",
    BASE / "experiments/ewma_equivalence/run_ewma_equivalence.py",
    BASE / "src/features/build_player_match_performance.py",
    BASE / "src/models/build_dynamic_player_rating.py",
    BASE / "src/analysis/evaluate_dynamic_rating.py",
    BASE / "src/data/extract_sql_tables.py", BASE / "src/data/extract_stats_total_scoped.py",
    BASE / "data/processed/player_match_foundation.parquet",
    RAW / "player_match_stats_total_championship.parquet", RAW / "matches.parquet",
    RAW / "player_match_stats_positions.parquet", RAW / "players.parquet", Path(DATA_SQL),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


# ------------------------------------------------------------------ population
def rows_from_stats(st, matches):
    """Study-equivalent input rows built from statistics presence (no appearance table needed)."""
    st = st.copy()
    for c in P.S3.ALL_RAW_COLS + ["minutes_played"]:
        st[c] = pd.to_numeric(st[c], errors="coerce")
    df = st[["player_id", "match_id", "minutes_played"] + P.S3.ALL_RAW_COLS].copy()
    df = df[df.minutes_played.notna() & (df.minutes_played != 0)]
    df = df.merge(matches[["match_id", "season_id", "match_datetime_utc"]], on="match_id",
                  how="left", validate="m:1")
    pos = pd.read_parquet(RAW / "player_match_stats_positions.parquet")
    pos = pos[pos.match_id.isin(df.match_id.unique())].copy()
    pos["percent"] = pd.to_numeric(pos.percent, errors="coerce")
    pos = pos.sort_values("percent", ascending=False).drop_duplicates(["match_id", "player_id"])
    df = df.merge(pos[["match_id", "player_id", "position_code"]], on=["match_id", "player_id"],
                  how="left")
    players = pd.read_parquet(RAW / "players.parquet")[["player_id", "role_code"]]
    df = df.merge(players.rename(columns={"role_code": "coarse_role"}), on="player_id", how="left")
    group = df.position_code.map(P.S3.FINE_TO_GROUP4)
    fallback = group.isna() & df.coarse_role.notna()
    group.loc[fallback] = df.loc[fallback, "coarse_role"].map(P.S3.COARSE_TO_GROUP)
    df["position_group"] = group.fillna("UNKNOWN")
    m = df.minutes_played
    df["minutes_for_scoring"] = m
    df["minutes_confidence"] = np.where(m < P.S3.MIN_MINUTES_FULL, "LOW",
                                        np.where(m < 60, "MEDIUM", "HIGH"))
    df["match_datetime_utc"] = pd.to_datetime(df.match_datetime_utc, utc=True)
    df["elo_difference"] = np.nan
    return df


def holdout_matches():
    m = pd.read_parquet(RAW / "matches.parquet")
    used = set(pd.read_parquet(BASE / "data/processed/player_match_foundation.parquet").match_id)
    ts = pd.to_datetime(m.match_datetime_utc, utc=True, errors="coerce")
    return m[(m.competition_id == "346") & (m.season_id == SEASON) & (m.status == "Played")
             & (ts > CUTOFF) & ~m.match_id.isin(used)].copy()


def extract(match_ids):
    start, end = _copy_block_line_range("player_match_stats_total")
    with tempfile.TemporaryDirectory() as tmp:
        ids = Path(tmp) / "ids.txt"
        ids.write_text("\n".join(sorted(match_ids)) + "\n")
        prog = ('BEGIN { FS="\\t"; while ((getline l < idfile) > 0) ids[l] = 1 } '
                '{ sub(/\\r$/, ""); if ($2 in ids) print }')
        sed = subprocess.Popen(["sed", "-n", f"{start},{end - 1}p", DATA_SQL], stdout=subprocess.PIPE)
        awk = subprocess.Popen(["awk", "-v", f"idfile={ids}", prog], stdin=sed.stdout,
                               stdout=subprocess.PIPE)
        sed.stdout.close()
        df = pd.read_csv(awk.stdout, sep="\t", header=None, names=COLUMNS, na_values=["\\N"],
                         dtype=str)
        awk.wait()
    return df


# ------------------------------------------------------------------ frozen model
def frozen():
    fitted = json.loads((EXP / "outputs/fitted_parameters_B_train.json").read_text())
    cal = pd.read_csv(EXP / "outputs/calibration.csv")
    cal = cal[cal.pipeline == "B_train"].set_index(["horizon", "method"])
    al = pd.read_csv(EXP / "outputs/alphas.csv")
    alphas = al[al.pipeline == "B_train"].set_index("method").alpha.to_dict()
    return fitted, cal, alphas


def predict(frame):
    """Score with B_train (parameters refit from 2023/24 must equal the frozen ones), then apply the
    frozen coefficients and calibration."""
    fitted, cal, alphas = frozen()
    scored, refit = P.build_score(frame, "B_train")
    assert json.loads(json.dumps(refit)) == fitted, "fitted preprocessing quantities differ from the frozen file"
    d, raw, mats, _ = P.predictors(scored, fitted)
    for name, mat in mats.items():
        raw[name] = mat[:, int(np.flatnonzero(np.isclose(P.GRID, alphas[name]))[0])]
    preds = {h: {m: cal.loc[(h, m)].intercept + cal.loc[(h, m)].slope * raw[m] for m in METHODS}
             for h in HORIZONS}
    return scored, d, preds


def evaluate_window(d, preds, window):
    metrics, contrasts, positions = [], [], []
    for h, role in HORIZONS.items():
        y = d[f"y{h}"].to_numpy(float)
        m = P.usable_rows(d, window, h, True)
        for p in preds[h].values():
            m &= np.isfinite(p)
        for name in METHODS:
            p = preds[h][name][m]
            err = p - y[m]
            metrics.append({"horizon": h, "role": role, "method": name, "n": int(m.sum()),
                            "players": d.player_id[m].nunique(), "MAE": np.mean(np.abs(err)),
                            "RMSE": np.sqrt(np.mean(err ** 2)),
                            "Pearson": stats.pearsonr(p, y[m])[0],
                            "Spearman": stats.spearmanr(p, y[m])[0],
                            "R2": 1 - np.sum(err ** 2) / np.sum((y[m] - y[m].mean()) ** 2)})
        cl = E.Clusters(d.player_id[m].to_numpy())
        for kind, pairs in [("primary", PRIMARY), ("secondary", SECONDARY)]:
            for a, b in pairs:
                contrasts.append({"horizon": h, "role": kind if role == "primary" else "secondary",
                                  **E.compare(cl, preds[h], y, m, a, b)})
        if h == 3:
            for pos in ["ATT", "DEF", "GK", "MID"]:
                g = m & (d.position_group == pos).to_numpy()
                for name in METHODS:
                    positions.append({"position": pos, "method": name, "n": int(g.sum()),
                                      "MAE": np.mean(np.abs(preds[h][name][g] - y[g]))})
    return pd.DataFrame(metrics), pd.DataFrame(contrasts), pd.DataFrame(positions)


# ------------------------------------------------------------------ commands
def dryrun():
    study = P.load_inputs()
    # 1. does the statistics-presence population rule reproduce the study rows?
    st = pd.read_parquet(RAW / "player_match_stats_total_championship.parquet")
    matches = pd.read_parquet(RAW / "matches.parquet")
    alt = rows_from_stats(st[st.match_id.isin(study.match_id.unique())], matches)
    a, b = study.set_index(P.KEY), alt.set_index(P.KEY)
    common = a.index.intersection(b.index)
    out = {"study_rows": len(a), "rule_rows": len(b), "common": len(common),
           "only_study": len(a.index.difference(b.index)),
           "only_rule": len(b.index.difference(a.index))}
    for c in ["position_group", "minutes_for_scoring", "minutes_confidence", "season_id",
              "match_datetime_utc"] + P.S3.ALL_RAW_COLS:
        x, y = a.loc[common, c], b.loc[common, c]
        diff = int((~((x == y) | (x.isna() & y.isna()))).sum())
        if diff or c in ("position_group", "minutes_for_scoring"):
            out[f"mismatch_{c}"] = diff
    # 2. does the frozen-model code path reproduce the published B test results?
    _, d, preds = predict(study)
    metrics, _, _ = evaluate_window(d, preds, "test")
    old = pd.read_csv(EXP / "outputs/metrics.csv")
    old = old[(old.pipeline == "B_train") & (old.split == "test")].set_index(["horizon", "method"])
    gap = max(abs(r.MAE - old.loc[(r.horizon, r.method)].MAE_full) for r in metrics.itertuples())
    out["max_abs_MAE_gap_vs_published_B_test"] = float(gap)
    out["test_n_h3"] = int(metrics[metrics.horizon == 3].n.iloc[0])
    print(json.dumps(out, indent=1))


def lock():
    assert not (HOLD / "manifest.sha256").exists(), "already locked"
    lines = [f"{sha256(f)}  {f}" for f in LOCKED_FILES]
    (HOLD / "manifest.sha256").write_text(f"# locked {now()}\n" + "\n".join(lines) + "\n")
    print((HOLD / "manifest.sha256").read_text())


def run():
    marker = HOLD / "outputs" / "RUN_MARKER.txt"
    assert not marker.exists(), "the holdout has already been run; it is not run twice"
    manifest = (HOLD / "manifest.sha256").read_text().splitlines()
    for line in manifest[1:]:
        digest, path = line.split("  ", 1)
        assert sha256(path) == digest, f"changed since lock: {path}"
    print("manifest verified", now(), flush=True)

    hm = holdout_matches()
    assert len(hm) == 115, len(hm)
    st = extract(set(hm.match_id))
    st.to_parquet(HOLD / "data" / "holdout_stats_total.parquet")

    # integrity checks that involve no outcome; rules fixed in LOCK.md
    assert not st.duplicated(P.KEY).any(), "duplicate player-match rows"
    minutes = pd.to_numeric(st.minutes_played, errors="coerce")
    long = st[minutes > 120].groupby("match_id").size()
    bad = set(long[long >= 10].index)
    rows = rows_from_stats(st[~st.match_id.isin(bad)], hm)
    rows["split"] = "holdout"
    checks = {"matches_requested": len(hm), "matches_extracted": int(st.match_id.nunique()),
              "matches_excluded_by_minutes_rule": sorted(bad), "stat_rows": len(st),
              "rows_with_minutes": len(rows), "players": int(rows.player_id.nunique()),
              "max_minutes": float(minutes.max()),
              "position_groups": rows.position_group.value_counts().to_dict()}
    (HOLD / "outputs" / "integrity.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1), flush=True)

    study = P.load_inputs()
    marker.write_text(f"evaluation started {now()}\n")
    frame = pd.concat([study, rows], ignore_index=True)
    scored, d, preds = predict(frame)
    # study-period scores must be untouched by adding later rows
    before, _ = P.build_score(study, "B_train")
    s0, s1 = before.set_index(P.KEY).score, scored.set_index(P.KEY).score
    np.testing.assert_allclose(s1.loc[s0.index], s0, atol=1e-9)

    metrics, contrasts, positions = evaluate_window(d, preds, "holdout")
    metrics.to_csv(HOLD / "outputs" / "holdout_metrics.csv", index=False)
    contrasts.to_csv(HOLD / "outputs" / "holdout_contrasts.csv", index=False)
    positions.to_csv(HOLD / "outputs" / "holdout_positions.csv", index=False)
    h = scored[scored.split == "holdout"]
    summary = {"score_rows": int(h.score.notna().sum()), "score_mean": float(h.score.mean()),
               "score_sd": float(h.score.std()), "finished": now()}
    (HOLD / "outputs" / "holdout_score_summary.json").write_text(json.dumps(summary, indent=1))
    keep = d.loc[d.split == "holdout", P.KEY + ["position_group", "score", "y1", "y3", "y5"]]
    keep.to_parquet(HOLD / "data" / "holdout_rows.parquet")
    pd.set_option("display.width", 200)
    print(json.dumps(summary))
    print(metrics[metrics.horizon == 3].sort_values("MAE").to_string(index=False))
    print(contrasts[["horizon", "role", "first", "second", "n", "mae_diff", "ci_lo", "ci_hi",
                     "relative_reduction_pct"]].to_string(index=False))


if __name__ == "__main__":
    {"dryrun": dryrun, "lock": lock, "run": run}[sys.argv[1]]()
