"""Real-player case study on the previously examined test season (descriptive, post hoc; no new setting).

Selection rule, fixed in this file before any player's result was looked at:
  eligible = players whose most frequent test position is not goalkeeper, with at least 25 test rows in the
             recorded evaluation cohort (three later appearances inside the test split);
  statistic = player's MAE(Variant A) - player's MAE(last five);
  chosen = the eligible players at the 10th, 50th and 90th percentile of that statistic (nearest rank,
           ties broken by player id).
Players are labelled A, B, C; no name, club, date or identifier is written out.
"""
import sys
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

OUT = D / "results"
OUT.mkdir(exist_ok=True)
res = P.run_pipeline(P.load_inputs(), "B_train")
d, raw, preds = res["d"], res["raw"], dict(res["preds"][3])
assert d.match_datetime_utc.max() < pd.Timestamp("2026-03-12", tz="UTC"), "holdout dates present"
y = d.y3.to_numpy(float)
fit, val, test = (E.cohort(res, s, 3) for s in ("train", "validation", "test"))
assert int(test.sum()) == 11353

# shrunken career average toward the position prior: recorded validation-selected strength
sel = pd.read_csv(ROOT / "experiments/extra_baselines_20261129/outputs/selected_settings.csv").set_index("method")
k_shr = float(sel.setting["shrunk_position"])
g = d.groupby("player_id", sort=False).score
n_seen, total = (g.cumcount() + 1).to_numpy(float), g.cumsum().to_numpy(float)
raw_shr = (total + k_shr * (50 + res["aux"]["offset"])) / (n_seen + k_shr)
preds["shrunk_position"] = P.calibrate(raw_shr, y, fit)[0]
rec = pd.read_csv(ROOT / "experiments/extra_baselines_20261129/outputs/metrics.csv").set_index("method").test_mae
for a, b in [("variant_A", "variant_A"), ("conv_ewma", "conv_ewma"), ("career_to_date", "career_to_date"),
             ("last5", "last5"), ("prior50_ewma", "prior50_ewma"), ("shrunk_position", "shrunk_career_position")]:
    assert abs(np.mean(np.abs(preds[a][test] - y[test])) - rec[b]) < 1e-9, a

methods = ["variant_A", "conv_ewma", "prior50_ewma", "career_to_date", "last5", "shrunk_position"]
t = d.loc[test, ["player_id", "position_group"]].copy()
for m in methods:
    t[m] = np.abs(preds[m][test] - y[test])
gg = t.groupby("player_id")
per = gg[methods].mean()
per["n"] = gg.size()
per["pos"] = gg.position_group.agg(lambda s: s.mode().iat[0])
elig = per[(per.n >= 25) & (per.pos != "GK")].copy()
elig["diff"] = elig.variant_A - elig.last5
elig = elig.reset_index().sort_values(["diff", "player_id"], kind="stable").reset_index(drop=True)
picks = {lab: int(np.ceil(q * len(elig))) - 1 for lab, q in [("A", 0.10), ("B", 0.50), ("C", 0.90)]}

series, summary = [], []
for lab, i in picks.items():
    pid = elig.player_id[i]
    rows = np.flatnonzero((d.player_id == pid).to_numpy())
    for order, r in enumerate(rows, 1):
        series.append({"player": lab, "appearance": order, "split": d.split[r], "evaluated": bool(test[r]),
                       "position": d.position_group[r], "minutes": float(d.minutes_for_scoring[r]),
                       "score": float(d.score[r]), "target_next3": float(y[r]),
                       "rating_raw": float(raw["variant_A"][r]),
                       **{f"raw_{m}": float(raw[m][r]) for m in methods if m != "shrunk_position"},
                       "raw_shrunk_position": float(raw_shr[r]),
                       **{f"fc_{m}": float(preds[m][r]) for m in methods}})
    e = elig.iloc[i]
    summary.append({"player": lab, "percentile": {"A": 10, "B": 50, "C": 90}[lab], "rank": i + 1,
                    "eligible": len(elig), "position": e.pos, "evaluated_rows": int(e.n),
                    "appearances_total": len(rows), "diff_A_minus_last5": float(e["diff"]),
                    **{f"MAE_{m}": float(e[m]) for m in methods}})
pd.DataFrame(series).to_csv(OUT / "case_series.csv", index=False)   # row level: do not publish
pd.DataFrame(summary).to_csv(OUT / "case_summary.csv", index=False)
elig.drop(columns="player_id").to_csv(OUT / "case_all_players.csv", index=False)
pop = {"eligible": len(elig), "share_A_beats_last5": float((elig["diff"] < 0).mean()),
       "share_A_beats_ewma": float((elig.variant_A < elig.conv_ewma).mean()),
       "share_A_beats_career": float((elig.variant_A < elig.career_to_date).mean()),
       "median_diff": float(elig["diff"].median())}
pd.DataFrame([pop]).to_csv(OUT / "case_population.csv", index=False)
print(pop)
print(pd.DataFrame(summary).T.to_string())
