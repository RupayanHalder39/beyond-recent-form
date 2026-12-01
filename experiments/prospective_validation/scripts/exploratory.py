"""Exploratory analyses H1-H6 (configs/exploratory_hypotheses.md), B_train only."""
import numpy as np
import pandas as pd

import pipeline as P
import evaluate as E

OUT = P.HERE / "outputs"


def main():
    res = P.run_pipeline(P.load_inputs(), P.CFG["primary_pipeline"])
    d, raw, mats = res["d"], res["raw"], res["mats"]
    y = d.y3.to_numpy(float)
    train, val = P.usable_rows(d, "train", 3, True), P.usable_rows(d, "validation", 3, True)
    test = E.cohort(res, "test", 3)
    base_alpha = res["alphas"]["prior50_ewma"]
    base = res["preds"][3]["prior50_ewma"]
    cl = E.Clusters(d.player_id[test].to_numpy())
    rows = []

    def contrast(h, label, preds, a, b, mask=test):
        c = cl if mask is test else E.Clusters(d.player_id[mask].to_numpy())
        rows.append({"hypothesis": h, "detail": label, **E.compare(c, preds, y, mask, a, b)})

    # H1 / H2: group-specific coefficient (calibration stays global, fitted on train)
    position = d.position_group.to_numpy()
    seen = d.matches_seen_before.to_numpy()
    bucket = np.select([seen <= hi for _, hi, _ in E.BUCKETS], [lab for *_, lab in E.BUCKETS], default="")
    chosen_rows = []
    for h, name, group in [("H1", "position", position), ("H2", "history", bucket)]:
        col = np.empty(len(d))
        for level in np.unique(group):
            m = group == level
            j, mae = P.select_alpha(mats["prior50_ewma"], y, train, val & m)
            col[m] = mats["prior50_ewma"][m, j]
            near = P.GRID[mae <= mae.min() + 0.002]
            chosen_rows.append({"grouping": name, "level": level, "alpha": P.GRID[j],
                                "within_0.002_lo": near.min(), "within_0.002_hi": near.max(),
                                "validation_rows": int((val & m).sum())})
        preds = {"grouped": P.calibrate(col, y, train)[0], "global": base}
        contrast(h, f"coefficient by {name} vs global", preds, "grouped", "global")
    pd.DataFrame(chosen_rows).to_csv(OUT / "exploratory_group_alphas.csv", index=False)

    # H3: season stability (train in-sample vs validation); test untouched
    stab = []
    for meth, mat in mats.items():
        for level in ["all", "ATT", "DEF", "GK", "MID"]:
            m = np.ones(len(d), bool) if level == "all" else position == level
            for season, sel in [("2023/24", train & m), ("2024/25", val & m)]:
                j, mae = P.select_alpha(mat, y, train, sel)
                near = P.GRID[mae <= mae.min() + 0.002]
                stab.append({"method": meth, "position": level, "season": season, "alpha": P.GRID[j],
                             "within_0.002_lo": near.min(), "within_0.002_hi": near.max()})
    pd.DataFrame(stab).to_csv(OUT / "exploratory_alpha_stability.csv", index=False)

    # H4: initialization
    P_ = d.score.to_numpy(float)
    new = res["aux"]["new"]
    start = d.position_group.map(res["fitted"]["position_prior"]).to_numpy(float)
    posmat = np.empty((len(d), len(P.GRID)))
    for i in range(len(d)):
        if new[i]:
            state = np.full(len(P.GRID), start[i])
        state = (1 - P.GRID) * state + P.GRID * P_[i]
        posmat[i] = state
    j, _ = P.select_alpha(posmat, y, train, val)
    preds = dict(res["preds"][3])
    preds["posmean_init"] = P.calibrate(posmat[:, j], y, train)[0]
    for label, m in [("0-4 prior", test & (seen <= 4)), ("5-9 prior", test & (seen >= 5) & (seen <= 9))]:
        for other in ["posmean_init", "conv_ewma", "conv_ewma_recursive"]:
            contrast("H4", f"{label}: {other} vs start at 50", preds, other, "prior50_ewma", m)

    # H5: R2 by position
    r2 = []
    for level in ["ATT", "DEF", "GK", "MID"]:
        m = test & (position == level)
        c = E.Clusters(d.player_id[m].to_numpy())
        n, sy, syy = c.sums(np.ones(m.sum())), c.sums(y[m]), c.sums(y[m] ** 2)
        for meth in ["prior50_ewma", "variant_A", "career_to_date"]:
            p = res["preds"][3][meth][m]
            boot = 1 - c.sums((p - y[m]) ** 2) / (syy - sy ** 2 / n)
            point = 1 - np.sum((p - y[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)
            lo, hi = E.interval(boot)
            r2.append({"position": level, "method": meth, "R2": point, "ci_lo": lo, "ci_hi": hi,
                       "rows": int(m.sum()), "players": d.player_id[m].nunique()})
    pd.DataFrame(r2).to_csv(OUT / "exploratory_position_r2.csv", index=False)

    # H6: restore the position offset before calibration
    b = res["aux"]["offset"]
    j = int(np.flatnonzero(P.GRID == base_alpha)[0])
    offset_free_mat = np.column_stack([
        P.smooth(P_ - b, new, np.array([base_alpha]))[:, 0]])
    preds = dict(res["preds"][3])
    preds["A_restored"] = P.calibrate(raw["matched_ewma"] + b, y, train)[0]
    preds["offsets_removed"] = P.calibrate(offset_free_mat[:, 0], y, train)[0]
    preds["offsets_restored"] = P.calibrate(offset_free_mat[:, 0] + b, y, train)[0]
    preds["prior50_ewma"] = P.calibrate(mats["prior50_ewma"][:, j], y, train)[0]
    contrast("H6", "Variant A + current offset vs Variant A", preds, "A_restored", "variant_A")
    contrast("H6", "Variant A + current offset vs prior-50", preds, "A_restored", "prior50_ewma")
    contrast("H6", "unweighted offset form: restored vs removed", preds, "offsets_restored",
             "offsets_removed")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "exploratory_contrasts.csv", index=False)
    pd.set_option("display.width", 220)
    print(out[["hypothesis", "detail", "n", "mae_diff", "ci_lo", "ci_hi"]].round(4).to_string(index=False))
    print(pd.DataFrame(chosen_rows).to_string(index=False))
    s = pd.DataFrame(stab)
    print(s[s.method == "prior50_ewma"].to_string(index=False))
    print(pd.DataFrame(r2).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
