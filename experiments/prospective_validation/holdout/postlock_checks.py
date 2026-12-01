"""
Written AFTER the locked run. (1) independent re-derivation of locked numbers, (2) clearly labelled
post-lock contrasts against season-to-date, (3) one figure. Locked outputs are only read.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
import holdout as H  # noqa: E402

OUT = H.HOLD / "outputs"
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})


for line in (H.HOLD / "manifest.sha256").read_text().splitlines()[1:-0 or None]:
    digest, path = line.split("  ", 1)
    if H.sha256(path) != digest:
        check("manifest unchanged after run", False, path)
        break
else:
    check("manifest unchanged after run", True)

study = H.P.load_inputs()
rows = H.rows_from_stats(pd.read_parquet(H.HOLD / "data/holdout_stats_total.parquet")
                         .query("match_id != '5716503'"), H.holdout_matches())
rows["split"] = "holdout"
scored, d, preds = H.predict(pd.concat([study, rows], ignore_index=True))
locked = pd.read_csv(OUT / "holdout_metrics.csv")
again = H.evaluate_window(d, preds, "holdout")[0]
check("locked metrics reproduce", np.allclose(again.MAE, locked.MAE, rtol=0, atol=1e-12))

# independent path: plain pandas, per player, from the scored frame
s = scored.sort_values(["player_id", "match_datetime_utc", "match_id"]).copy()
g = s.groupby("player_id", sort=False)
target = (g.score.shift(-1) + g.score.shift(-2) + g.score.shift(-3)) / 3
in_window = (s.split == "holdout") & (g.split.shift(-3) == "holdout")
independent = {
    "last5": g.score.transform(lambda x: x.rolling(5, min_periods=1).mean()),
    "career_to_date": g.score.transform(lambda x: x.expanding().mean()),
    "season_to_date": s.groupby(["player_id", "season_id"]).score.transform(
        lambda x: x.expanding().mean()),
    "conv_ewma": g.score.transform(lambda x: x.ewm(alpha=0.075, adjust=True).mean()),
    # recursion from 50: prepend the prior as a first observation
    "prior50_ewma": g.score.transform(lambda x: pd.Series(np.r_[50.0, x.to_numpy()]).ewm(
        alpha=0.09, adjust=False).mean().to_numpy()[1:]),
}
cal = H.frozen()[1]
for name, raw in independent.items():
    pred = cal.loc[(3, name)].intercept + cal.loc[(3, name)].slope * raw
    mae = float(np.abs(pred - target)[in_window].mean())
    want = float(locked[(locked.horizon == 3) & (locked.method == name)].MAE.iloc[0])
    check(f"independent MAE for {name}", abs(mae - want) < 1e-9, f"{mae:.6f} vs {want:.6f}")
check("independent cohort size", int(in_window.sum()) == int(locked[locked.horizon == 3].n.iloc[0]))
check("holdout rows all after the study period",
      s[s.split == "holdout"].match_datetime_utc.min() > study.match_datetime_utc.max())

post = []
for h in (1, 3, 5):
    y = d[f"y{h}"].to_numpy(float)
    m = H.P.usable_rows(d, "holdout", h, True)
    cl = H.E.Clusters(d.player_id[m].to_numpy())
    for a in ("variant_A", "conv_ewma", "prior50_ewma"):
        post.append({"horizon": h, "status": "post-lock", **H.E.compare(cl, preds[h], y, m, a,
                                                                       "season_to_date")})
post = pd.DataFrame(post)
post.to_csv(OUT / "postlock_vs_season_to_date.csv", index=False)
pd.DataFrame(checks).to_csv(OUT / "postlock_verification.csv", index=False)

# figure: locked primary contrasts next to the same contrasts on the test season (pipeline B)
con = pd.read_csv(OUT / "holdout_contrasts.csv")
test = pd.read_csv(H.EXP / "outputs/bootstrap.csv")
test = test[(test.pipeline == "B_train") & (test.horizon == 3)].set_index(["first", "second"])
hold = con[con.horizon == 3].set_index(["first", "second"])
labels = ["Conventional EWMA − Career-to-date", "Conventional EWMA − Last-5",
          "Prior-50 EWMA − Conventional EWMA", "Variant A − Prior-50 EWMA"]
fig, ax = plt.subplots(figsize=(6.8, 3.4))
for i, pair in enumerate(H.PRIMARY):
    for offset, table, marker, color in [(-0.16, test, "o", "#9a998f"), (0.16, hold, "s", "#1a1a19")]:
        r = table.loc[pair]
        ax.plot([r.ci_lo, r.ci_hi], [i + offset] * 2, color=color, lw=1.8)
        ax.plot(r.mae_diff, i + offset, marker, color=color, ms=6)
ax.axvline(0, color="#5f5e58", ls="--", lw=1, zorder=0)
ax.set_yticks(range(4), labels, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("MAE difference, first minus second (negative favours the first)", fontsize=8.5)
ax.tick_params(length=0, labelsize=8.5)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.legend(handles=[Line2D([], [], color="#9a998f", marker="o", label="Test season (n = 11,353)"),
                   Line2D([], [], color="#1a1a19", marker="s", label="Locked holdout (n = 1,975)")],
          loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=8.5)
fig.text(0.0, -0.03, "Player-clustered 95% intervals. Both use training-only preprocessing. "
         "Prior-50 was first found on the test season.", fontsize=8, color="#5f5e58")
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"holdout_primary_contrasts.{ext}", dpi=300, bbox_inches="tight")

# figure values against the CSVs
drawn = [float(l.get_xdata()[0]) for l in ax.lines if len(l.get_xdata()) == 1]
want = [v for p in H.PRIMARY for v in (test.loc[p].mae_diff, hold.loc[p].mae_diff)]
check("figure estimates match CSVs", np.allclose(drawn, want))
pd.DataFrame(checks).to_csv(OUT / "postlock_verification.csv", index=False)

pd.set_option("display.width", 200)
print(pd.DataFrame(checks).to_string(index=False))
print(post[["horizon", "first", "n", "mae_diff", "ci_lo", "ci_hi"]].to_string(index=False))
print(pd.read_csv(OUT / "holdout_positions.csv").pivot(index="method", columns="position",
                                                        values="MAE").round(3).to_string())
raise SystemExit(int(any(c["status"] == "FAIL" for c in checks)))
