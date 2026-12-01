"""Checks the numbers quoted in README.md against aggregate result files.

The result files exist only after a run with the authorized data (or if they have been released). Without them
the script reports that nothing was checked and exits with status 2.
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PV = ROOT / "experiments/prospective_validation"
XB = ROOT / "experiments/extra_baselines_20261129/outputs"
SV = ROOT / "experiments/sensitivity/results"
NEEDED = [PV / "outputs/metrics.csv", PV / "outputs/bootstrap.csv", PV / "holdout/outputs/holdout_metrics.csv",
          PV / "holdout/outputs/holdout_contrasts.csv", XB / "metrics.csv", XB / "contrasts.csv",
          SV / "kl_contrasts.csv"]


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def one(table, **want):
    hit = [r for r in table if all(r[k] == v for k, v in want.items())]
    assert len(hit) == 1, (want, len(hit))
    return hit[0]


def main() -> int:
    missing = [p for p in NEEDED if not p.exists()]
    if missing:
        print(f"NOT CHECKED: {len(missing)} result files are not present (see DATA_AVAILABILITY.md).")
        return 2
    metrics, boot = rows(PV / "outputs/metrics.csv"), rows(PV / "outputs/bootstrap.csv")
    extra, extra_con = rows(XB / "metrics.csv"), rows(XB / "contrasts.csv")
    hold, hold_con = rows(PV / "holdout/outputs/holdout_metrics.csv"), rows(PV / "holdout/outputs/holdout_contrasts.csv")
    checks = []

    def check(label, got, want):
        checks.append((label, f"{float(got):.3f}", want))

    for method, value in [("prior50_ewma", "4.164"), ("variant_A", "4.203"), ("conv_ewma", "4.222"),
                          ("career_to_date", "4.313"), ("season_to_date", "4.358"), ("last5", "4.408")]:
        check(method, one(metrics, pipeline="B_train", method=method, horizon="3", split="test")["MAE_full"], value)
    for method, value in [("shrunk_career_50", "4.226"), ("shrunk_career_position", "4.229"), ("tuned_window", "4.252")]:
        check(method, one(extra, method=method)["test_mae"], value)
    for a, b, d, lo, hi in [("variant_A", "conv_ewma", "-0.020", "-0.076", "0.039"),
                            ("variant_A", "prior50_ewma", "0.038", "0.020", "0.059")]:
        r = one(boot, pipeline="B_train", horizon="3", first=a, second=b)
        check(f"{a}-{b}", r["mae_diff"], d)
        check(f"{a}-{b} low", r["ci_lo"], lo)
        check(f"{a}-{b} high", r["ci_hi"], hi)
    r = one(extra_con, first="shrunk_career_position", second="conv_ewma")
    check("shrunk-ewma", r["mae_diff"], "0.007")
    check("shrunk-ewma low", r["ci_lo"], "-0.044")
    check("shrunk-ewma high", r["ci_hi"], "0.060")
    for method, value in [("prior50_ewma", "4.073"), ("variant_A", "4.081"), ("conv_ewma", "4.183"),
                          ("season_to_date", "4.242"), ("career_to_date", "4.357"), ("last5", "4.432")]:
        check("later " + method, one(hold, method=method, horizon="3")["MAE"], value)
    for b, d, lo, hi in [("career_to_date", "-0.174", "-0.264", "-0.090"), ("last5", "-0.250", "-0.340", "-0.162")]:
        r = one(hold_con, horizon="3", first="conv_ewma", second=b)
        check("later ewma-" + b, r["mae_diff"], d)
        check("later low " + b, r["ci_lo"], lo)
        check("later high " + b, r["ci_hi"], hi)

    con = [r for r in rows(SV / "kl_contrasts.csv") if r["coefficients"] == "reselected"]
    pick = lambda name: [r for r in con if r["contrast"] == name]
    rating = pick("variant_A - conv_ewma")
    counts = (sum(float(r["hi"]) < 0 for r in rating), sum(float(r["lo"]) > 0 for r in rating), len(rating))
    checks.append(("42 settings: rating better, worse, total", str(counts), str((9, 9, 42))))
    last = pick("conv_ewma - last5")
    checks.append(("42 settings: smoothing beats last five", str(sum(float(r["hi"]) < 0 for r in last)), "42"))

    bad = [c for c in checks if c[1] != c[2]]
    for label, got, want in bad:
        print(f"FAIL {label}: file {got}, README {want}")
    print(f"{len(checks) - len(bad)} of {len(checks)} README numbers match the result files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
