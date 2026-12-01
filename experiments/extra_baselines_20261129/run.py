"""Post-hoc additional baselines (see PLAN.md). Imports the frozen pipeline; modifies nothing; no holdout."""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "prospective_validation"
sys.path.insert(0, str(EXP / "scripts"))
import numpy as np
import pandas as pd
import pipeline as P
import evaluate as E

OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
res = P.run_pipeline(P.load_inputs(), "B_train")
d, raw = res["d"], res["raw"]
assert res["purge"] and d.match_datetime_utc.max() < pd.Timestamp("2026-03-12", tz="UTC"), "holdout dates present"
y = d.y3.to_numpy(float)
fit, val, test = (E.cohort(res, s, 3) for s in ("train", "validation", "test"))
assert int(test.sum()) == 11353
mae = lambda p, m: float(np.mean(np.abs(p[m] - y[m])))

# reproduction check before anything new
rec = pd.read_csv(EXP / "outputs/metrics.csv")
rec = rec[(rec.pipeline == "B_train") & (rec.horizon == 3) & (rec.split == "test")].set_index("method").MAE_full
for k in ("conv_ewma", "career_to_date", "last5", "variant_A", "prior50_ewma"):
    assert abs(mae(res["preds"][3][k], test) - rec[k]) < 1e-12, k
print("reproduced recorded test MAE for five methods")

g = d.groupby("player_id", sort=False).score
n_seen = (g.cumcount() + 1).to_numpy(float)
total = g.cumsum().to_numpy(float)
base = 50 + res["aux"]["offset"]
window = lambda n: g.transform(lambda s: s.rolling(n, min_periods=1).mean()).to_numpy()
W = list(range(1, 101))
K = list(np.arange(0, 100.5, 0.5))


def choose(make, grid, label):
    curve = []
    for v in grid:
        p, _ = P.calibrate(make(v), y, fit)
        curve.append(mae(p, val))
    j = int(np.argmin(curve))
    pd.DataFrame({"setting": grid, "validation_mae": curve}).to_csv(OUT / f"curve_{label}.csv", index=False)
    return grid[j], curve[j], j in (0, len(grid) - 1)


chosen, info = {}, []
for label, make, grid in [("window", window, W),
                          ("shrunk_position", lambda k: (total + k * base) / (n_seen + k), K),
                          ("shrunk_50", lambda k: (total + k * 50.0) / (n_seen + k), K)]:
    v, vm, edge = choose(make, grid, label)
    chosen[label] = make(v)
    info.append({"method": label, "setting": float(v), "validation_mae": vm, "at_grid_edge": edge})
raw_new = {"tuned_window": chosen["window"], "last10": window(10), "last20": window(20),
           "shrunk_career_position": chosen["shrunk_position"], "shrunk_career_50": chosen["shrunk_50"]}
preds = dict(res["preds"][3])
params = {}
for k, x in raw_new.items():
    preds[k], params[k] = P.calibrate(x, y, fit)
    assert np.isfinite(preds[k][test]).all()

rows = []
for k in list(raw_new) + ["prior50_ewma", "variant_A", "conv_ewma", "career_to_date", "last5"]:
    rows.append({"method": k, "validation_mae": mae(preds[k], val), "test_mae": mae(preds[k], test),
                 "new": k in raw_new})
met = pd.DataFrame(rows).sort_values("test_mae")
cl = E.Clusters(d.player_id[test].to_numpy())
con = []
for a in raw_new:
    for b in ("conv_ewma", "variant_A", "prior50_ewma", "career_to_date", "last5"):
        r = E.compare(cl, preds, y, test, a, b)
        r["primary"] = b == "conv_ewma" and a in ("tuned_window", "shrunk_career_position")
        con.append(r)
con = pd.DataFrame(con)
pd.DataFrame(info).to_csv(OUT / "selected_settings.csv", index=False)
met.to_csv(OUT / "metrics.csv", index=False)
con.to_csv(OUT / "contrasts.csv", index=False)
(OUT / "calibration.json").write_text(json.dumps(params, indent=1))
print(pd.DataFrame(info).to_string(index=False))
print(met.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(con[["first", "second", "mae_diff", "ci_lo", "ci_hi", "primary"]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
