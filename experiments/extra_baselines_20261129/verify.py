"""Independent re-implementation: plain loops, own calibration and own bootstrap (different seed)."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prospective_validation" / "scripts"))
import numpy as np
import pandas as pd
import pipeline as P

scored, fitted = P.build_score(P.load_inputs(), "B_train")
d = scored[scored.usable].sort_values(["player_id", "match_datetime_utc", "match_id"]).reset_index(drop=True)
s, pid, split = d.score.to_numpy(float), d.player_id.to_numpy(), d.split.to_numpy()
off = d.position_group.map(fitted["offsets"]).fillna(fitted["offsets"]["UNKNOWN"]).to_numpy(float)
n = len(d)
y = np.full(n, np.nan)
inside = np.zeros(n, bool)
for i in range(n - 3):
    if pid[i + 3] == pid[i]:
        y[i] = (s[i + 1] + s[i + 2] + s[i + 3]) / 3
        inside[i] = split[i + 3] == split[i]
m = {k: (split == k) & inside for k in ("train", "validation", "test")}
print("cohorts", {k: int(v.sum()) for k, v in m.items()})
hist, h = [], []
for i in range(n):
    if i == 0 or pid[i] != pid[i - 1]:
        h = []
    h = h + [s[i]]
    hist.append(h)


def evaluate(x):
    A = np.c_[np.ones(m["train"].sum()), x[m["train"]]]
    a, b = np.linalg.lstsq(A, y[m["train"]], rcond=None)[0]
    return a + b * x


err = lambda p, k: np.abs(p - y)[m[k]].mean()
win = lambda w: np.array([np.mean(v[-w:]) for v in hist])
shr = lambda k, base: np.array([(sum(v) + k * t) / (len(v) + k) for v, t in zip(hist, base)])
al = 0.075
ew = np.array([np.average(v, weights=(1 - al) ** np.arange(len(v))[::-1]) for v in hist])
preds = {"conv_ewma": evaluate(ew), "tuned_window": evaluate(win(17)), "last10": evaluate(win(10)), "last20": evaluate(win(20)),
         "shrunk_career_position": evaluate(shr(4.0, 50 + off)), "shrunk_career_50": evaluate(shr(4.0, np.full(n, 50.0)))}
saved = pd.read_csv(HERE / "outputs/metrics.csv").set_index("method")
for k, p in preds.items():
    diff = max(abs(err(p, "test") - saved.test_mae[k]), abs(err(p, "validation") - saved.validation_mae[k]))
    print(f"{k:24s} test {err(p, 'test'):.4f} val {err(p, 'validation'):.4f} |diff| {diff:.1e}")
    assert diff < 1e-9
# neighbouring settings on validation only
for w in (15, 16, 17, 18, 19):
    print("window", w, round(err(evaluate(win(w)), "validation"), 5))
for k in (3.0, 3.5, 4.0, 4.5, 5.0):
    print("k", k, round(err(evaluate(shr(k, 50 + off)), "validation"), 5))
# own player bootstrap
players, code = np.unique(pid[m["test"]], return_inverse=True)
rng = np.random.default_rng(2027)
idx = rng.integers(0, len(players), (5000, len(players)))
cnt = np.bincount(code, minlength=len(players))[idx].sum(1)
for a in ("tuned_window", "shrunk_career_position"):
    e = np.abs(preds[a] - y)[m["test"]] - np.abs(preds["conv_ewma"] - y)[m["test"]]
    bs = np.bincount(code, weights=e, minlength=len(players))[idx].sum(1) / cnt
    print(a, "minus conv", round(e.mean(), 4), np.round(np.percentile(bs, [2.5, 97.5]), 4))
