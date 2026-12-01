"""Runs the training-only pipeline end to end on SYNTHETIC data and prints a forecast table.

The numbers are meaningless: they come from random inputs. The run shows only that the code executes.
Nothing is written outside a temporary folder.

Usage: python scripts/run_synthetic_demo.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "experiments/prospective_validation/scripts")]
from make_synthetic_data import make  # noqa: E402

METHODS = ["prior50_ewma", "variant_A", "conv_ewma", "career_to_date", "season_to_date", "last5"]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        make(Path(tmp))
        os.environ["BRF_PROCESSED"] = tmp
        import evaluate as E
        import pipeline as P

        res = P.run_pipeline(P.load_inputs(), "B_train")
        mask = E.cohort(res, "test", 3)
        y = res["d"].y3.to_numpy(float)
        print(f"SYNTHETIC DATA - not study results. Test rows: {int(mask.sum())}")
        for name in METHODS:
            print(f"  {name:16s} MAE {np.mean(np.abs(res['preds'][3][name][mask] - y[mask])):.3f}")
        gap = np.max(np.abs(res["preds"][3]["variant_A"] - res["preds"][3]["matched_ewma"]))
        print(f"  rating vs matched exponential smoother, largest forecast difference: {gap:.1e}")


if __name__ == "__main__":
    main()
