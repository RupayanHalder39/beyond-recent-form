"""S9: method-of-moments Gamma-Poisson shrinkage strength per position and count column, 2023/24 only.
x ~ Poisson(lambda * e), e = minutes/90, lambda ~ Gamma(mean mu, var t2); then the posterior mean is
(x + k mu)/(e + k) with k = mu/t2 (90-minute units). E[(x - mu e)^2] = mu e + t2 e^2."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
D = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(D.parents[1] / "experiments/prospective_validation/scripts"))
import numpy as np
import pandas as pd
import pipeline as P

S3 = P.S3
df = P.load_inputs()
df = df[df.split == "train"].copy()
rows = []
for g in S3.POSITIVE_FEATURES:
    sub = df[df.position_group == g]
    for f in S3.POSITIVE_FEATURES[g] + S3.NEGATIVE_FEATURES[g]:
        x = sub[f].fillna(0).to_numpy(float)
        if np.any(np.abs(x - np.round(x)) > 1e-9):
            rows.append({"group": g, "feature": f, "level": "-", "k": np.nan, "note": "not a count"})
            continue
        e = sub.minutes_for_scoring.to_numpy(float) / 90
        for level in ("match", "player"):
            if level == "match":
                X, E = x, e
            else:
                t = pd.DataFrame({"p": sub.player_id.to_numpy(), "x": x, "e": e}).groupby("p")[["x", "e"]].sum()
                X, E = t.x.to_numpy(), t.e.to_numpy()
            mu = X.sum() / E.sum()
            t2 = np.sum((X - mu * E) ** 2 - mu * E) / np.sum(E ** 2)
            rows.append({"group": g, "feature": f, "level": level, "mu": mu, "tau2": t2,
                         "k": mu / t2 if t2 > 0 else np.inf, "n": len(X), "note": ""})
out = pd.DataFrame(rows)
(D / "results").mkdir(exist_ok=True)
out.to_csv(D / "results/empirical_k.csv", index=False)
for level, s in out[out.level != "-"].groupby("level"):
    k = s.k
    print(level, "pairs", len(s), "median k", round(float(k.median()), 3), "quartiles", np.round(k.quantile([.25, .75]).to_numpy(), 3),
          "share k<8", round(float((k < 8).mean()), 3), "infinite", int(np.isinf(k).sum()))
print("not counts:", sorted(set(out[out.level == "-"].feature)))
print(out[(out.level == "match")].sort_values("k")[["group", "feature", "mu", "k"]].to_string(index=False))
