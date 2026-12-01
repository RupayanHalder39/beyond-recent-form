"""Independent checks for the EWMA experiment. Run after run_ewma_equivalence.py."""
import numpy as np
import pandas as pd

import run_ewma_equivalence as X

results = []


def check(name, ok, detail=""):
    results.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})


df = X.load()
fam, P, new, b, w = X.families(df)

# 1. closed form (explicit weighted sum, no recursion) equals Variant A's rating, every player-row
closed = np.empty(len(df))
for _, idx in df.groupby("player_id", sort=False).indices.items():
    a = X.ALPHA_A * w[idx]
    y = P[idx] - b[idx]
    for n in range(len(idx)):
        tail = np.append(np.cumprod((1 - a[: n + 1])[::-1])[::-1][1:], 1.0)  # prod_{j>t}
        closed[idx[n]] = np.prod(1 - a[: n + 1]) * 50 + np.sum(a[: n + 1] * tail * y[: n + 1])
err = np.max(np.abs(1500 + 40 * (closed - 50) - df.variant_A_rating.to_numpy()))
check("closed-form weighted sum reproduces Variant A rating", err < 1e-8, f"max err {err:.2e}")

# 2. prior-initialised recursion == adjusted EWMA shrunk to 50 with weight (1-alpha)^n
al = np.array([0.085])
lhs = X.smooth(P, new, al)[:, 0]
adj = X.ewma_adjusted(P, new, al)[:, 0]
n = df.groupby("player_id", sort=False).cumcount().to_numpy() + 1
lam = (1 - al[0]) ** n
err = np.max(np.abs(lhs - (lam * 50 + (1 - lam) * adj)))
check("prior-initialised form equals shrunk adjusted EWMA", err < 1e-9, f"max err {err:.2e}")

# 3. alpha selection cannot see the test season: scramble every test score and re-select
sel = pd.read_csv(X.OUT / "alpha_selection.csv").set_index("family").alpha_selected
bad = df.copy()
is_test = (bad.split == "test").to_numpy()
rng = np.random.default_rng(0)
bad.loc[is_test, "final_stage3_score_candidate"] = rng.uniform(0, 100, is_test.sum())
# rebuild future-3 from the scrambled scores
g = bad.groupby("player_id", sort=False).final_stage3_score_candidate
bad[X.T3] = (g.shift(-1) + g.shift(-2) + g.shift(-3)) / 3
bfam = X.families(bad)[0]
train = (bad.split == "train").to_numpy()
pure = ((bad.split == "validation") & bad[X.T3].notna() & (bad.end_split_3 == "validation")).to_numpy()
for name, f in bfam.items():
    j, _ = X.select_alpha(bad, f(X.GRID), train, pure)
    check(f"{name}: alpha unchanged when test scores are scrambled", np.isclose(X.GRID[j], sel[name]),
          f"{X.GRID[j]} vs {sel[name]}")

# 4. rebuilt target and frozen Stage-5 table are reproduced
g = df.groupby("player_id", sort=False).final_stage3_score_candidate
t3 = (g.shift(-1) + g.shift(-2) + g.shift(-3)) / 3
check("future-3 target rebuilt independently", np.allclose(t3, df[X.T3].astype(float), equal_nan=True))
old = pd.read_csv(X.BASE / "outputs/tables/stage5_primary_method_comparison.csv").set_index("method")
new_t = pd.read_csv(X.OUT / "primary_test_future3.csv").set_index("method")
cols = ["n", "MAE", "RMSE", "Pearson", "Spearman", "R2"]
check("all 9 frozen Stage-5 rows reproduced", np.allclose(old[cols], new_t.loc[old.index, cols]))

# 5. existing horizon table reproduced
old = pd.read_csv(X.BASE / "outputs/tables/exp_future_horizons.csv").set_index(["horizon", "method"])
res = pd.read_csv(X.OUT / "results_all_horizons.csv")
res = res[res.split == "test"].set_index(["horizon", "method"])
check("frozen horizon table reproduced", np.allclose(old[cols], res.loc[old.index, cols]))

out = pd.DataFrame(results)
out.to_csv(X.OUT / "verification.csv", index=False)
print(out.to_string(index=False))
raise SystemExit(int((out.status == "FAIL").any()))
