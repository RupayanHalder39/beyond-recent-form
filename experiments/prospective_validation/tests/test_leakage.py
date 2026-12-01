"""
Leakage and integrity tests (stdlib unittest). Perturbations act on in-memory copies only.
Run: python3 tests/test_leakage.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pipeline as P  # noqa: E402
import evaluate as E  # noqa: E402
from build_dynamic_player_rating import run_variant  # noqa: E402

INPUTS = P.load_inputs()
HELD_OUT = ("A_retro", "B_train", "B_static", "C_online")
RESULTS = {}


def result(name):
    if name not in RESULTS:
        RESULTS[name] = P.run_pipeline(INPUTS, name)
    return RESULTS[name]


def scramble(mask, seed=0):
    """Replace every raw count and minutes value of the masked rows with random values."""
    rng = np.random.default_rng(seed)
    out = INPUTS.copy()
    n = int(mask.sum())
    for c in P.S3.ALL_RAW_COLS:
        out.loc[mask, c] = rng.integers(0, 40, n).astype(float)
    minutes = rng.integers(1, 95, n)
    out.loc[mask, "minutes_for_scoring"] = minutes
    out.loc[mask, "minutes_confidence"] = np.where(minutes < 20, "LOW",
                                                   np.where(minutes < 60, "MEDIUM", "HIGH"))
    return out


def scores(df, name):
    s, f = P.build_score(df, name)
    return s.set_index(P.KEY).score, f


def same(a, b):
    return np.allclose(a.to_numpy(float), b.reindex(a.index).to_numpy(float), equal_nan=True,
                       rtol=0, atol=1e-9)


class Parameters(unittest.TestCase):
    def test_fitted_quantities_use_training_rows_only(self):
        mask = INPUTS.split != "train"
        for name in ("B_train", "B_static", "C_online"):
            with self.subTest(name):
                _, a = scores(INPUTS, name)
                _, b = scores(scramble(mask), name)
                self.assertEqual(a, b)

    def test_negative_control_original_parameters_do_depend_on_test(self):
        _, a = scores(INPUTS, "original")
        _, b = scores(scramble(INPUTS.split == "test"), "original")
        self.assertNotEqual(a["scale_quantiles"], b["scale_quantiles"])


class FutureData(unittest.TestCase):
    def cut_points(self, name):
        t = INPUTS.match_datetime_utc
        pool = t[INPUTS.split != "train"] if name.startswith("B_") else t[t > P.burn_in_end(INPUTS)]
        return pool.quantile([0.05, 0.5, 0.9], interpolation="nearest")

    def test_scores_before_cut_ignore_later_rows(self):
        for name in ("B_train", "B_static", "C_online"):
            base, _ = scores(INPUTS, name)
            for cut in self.cut_points(name):
                with self.subTest(pipeline=name, cut=str(cut)):
                    new, _ = scores(scramble(INPUTS.match_datetime_utc >= cut), name)
                    before = INPUTS[INPUTS.match_datetime_utc < cut].set_index(P.KEY).index
                    self.assertTrue(same(base.loc[before], new))

    def test_same_kickoff_rows_do_not_affect_each_other(self):
        """Scramble every row of one kickoff time except one; that row's score must not move."""
        for name in ("B_train", "C_online"):
            base, _ = scores(INPUTS, name)
            test_rows = INPUTS[INPUTS.split == "test"]
            busiest = test_rows.match_datetime_utc.value_counts().index[0]
            block = test_rows[test_rows.match_datetime_utc == busiest]
            for _, row in block.groupby("position_group").tail(1).iterrows():
                with self.subTest(pipeline=name, position=row.position_group):
                    mask = (INPUTS.match_datetime_utc == busiest) & ~(
                        (INPUTS.match_id == row.match_id) & (INPUTS.player_id == row.player_id))
                    new, _ = scores(scramble(mask), name)
                    key = (row.match_id, row.player_id)
                    np.testing.assert_allclose(new.loc[key], base.loc[key], atol=1e-9)

    def test_negative_control_original_score_uses_future_rows(self):
        cut = INPUTS.match_datetime_utc[INPUTS.split == "test"].quantile(0.5,
                                                                         interpolation="nearest")
        base, _ = scores(INPUTS, "original")
        new, _ = scores(scramble(INPUTS.match_datetime_utc >= cut), "original")
        before = INPUTS[INPUTS.match_datetime_utc < cut].set_index(P.KEY).index
        self.assertFalse(same(base.loc[before], new))

    def test_negative_control_original_normalizer_uses_same_kickoff_rows(self):
        """After warm-up, changing OTHER rows with the same timestamp moves a row's z-score."""
        t = pd.date_range("2024-01-01", periods=80, freq="D", tz="UTC")
        df = pd.DataFrame({"g": "X", "t": list(t) + [t[-1] + pd.Timedelta("1D")] * 6,
                           "v": np.arange(86, dtype=float)})
        before, _ = P.S3.expanding_robust_zscore(df, "v", "g", "t")
        changed = df.copy()
        changed.loc[80:84, "v"] = -1000.0  # must cross the median to move any quantile
        after, _ = P.S3.expanding_robust_zscore(changed, "v", "g", "t")
        self.assertNotAlmostEqual(before.iloc[85], after.iloc[85])

    def test_predictions_before_cut_ignore_later_rows(self):
        """Ratings, smoothers, baselines: scramble later SCORES, earlier states must not move."""
        for name in HELD_OUT:
            res = result(name)
            scored = res["scored"].copy()
            cut = scored.match_datetime_utc[scored.split == "test"].quantile(
                0.4, interpolation="nearest")
            later = scored.match_datetime_utc >= cut
            scored.loc[later, "score"] = np.random.default_rng(1).uniform(0, 100, later.sum())
            d, raw, mats, _ = P.predictors(scored, res["fitted"])
            early = (d.match_datetime_utc < cut).to_numpy()
            base_raw = res["d"]
            self.assertTrue((d[P.KEY].to_numpy() == base_raw[P.KEY].to_numpy()).all())
            for key, x in raw.items():
                with self.subTest(pipeline=name, predictor=key):
                    np.testing.assert_allclose(x[early], res["raw"][key][early], atol=1e-9)
            for key, mat in mats.items():
                with self.subTest(pipeline=name, predictor=key):
                    np.testing.assert_allclose(mat[early], res["mats"][key][early], atol=1e-9)


class Selection(unittest.TestCase):
    def test_test_season_changes_neither_alpha_nor_calibration_nor_validation_predictions(self):
        for name in ("B_train", "B_static", "C_online"):
            with self.subTest(name):
                a = result(name)
                b = P.run_pipeline(scramble(INPUTS.split == "test", seed=3), name)
                self.assertEqual(a["alphas"], b["alphas"])
                self.assertEqual(a["params"], b["params"])
                va = P.usable_rows(a["d"], "validation", 3, True)
                vb = P.usable_rows(b["d"], "validation", 3, True)
                np.testing.assert_array_equal(va, vb)
                for key in a["preds"][3]:
                    np.testing.assert_allclose(a["preds"][3][key][va], b["preds"][3][key][vb],
                                               atol=1e-9)

    def test_retro_alpha_ignores_test_scores(self):
        res = result("A_retro")
        scored = res["scored"].copy()
        t = scored.split == "test"
        scored.loc[t, "score"] = np.random.default_rng(2).uniform(0, 100, t.sum())
        d, _, mats, _ = P.predictors(scored, res["fitted"])
        fit, sel = P.usable_rows(d, "train", 3, True), P.usable_rows(d, "validation", 3, True)
        for key, mat in mats.items():
            j, _ = P.select_alpha(mat, d.y3.to_numpy(float), fit, sel)
            self.assertEqual(float(P.GRID[j]), res["alphas"][key], key)


class Boundaries(unittest.TestCase):
    def test_targets_and_calibration_rows_stay_inside_their_split(self):
        for name in HELD_OUT:
            d = result(name)["d"]
            by_player = {p: g for p, g in d.groupby("player_id", sort=False)}
            for h in P.HORIZONS:
                for split in ("train", "validation", "test"):
                    m = P.usable_rows(d, split, h, True)
                    with self.subTest(pipeline=name, split=split, horizon=h):
                        self.assertTrue((d[f"end_split{h}"][m] == split).all())
                        # independent check: walk each player's rows explicitly
                        for i in np.flatnonzero(m)[::97]:
                            g = by_player[d.player_id[i]]
                            pos = g.index.get_loc(i)
                            window = g.iloc[pos + 1: pos + 1 + h]
                            self.assertEqual(len(window), h)
                            self.assertEqual(set(window.split), {split})
                            np.testing.assert_allclose(window.score.mean(), d[f"y{h}"][i])

    def test_calibration_parameters_refit_from_training_rows(self):
        for name in HELD_OUT:
            res = result(name)
            d = res["d"]
            for h in P.HORIZONS:
                fit = ((d.split == "train") & (d[f"end_split{h}"] == "train")).to_numpy()
                for key, x in res["raw"].items():
                    slope, icpt = np.polyfit(x[fit], d[f"y{h}"].to_numpy(float)[fit], 1)
                    a, b = res["params"][h][key]
                    np.testing.assert_allclose([a, b], [icpt, slope], rtol=1e-6, atol=1e-6,
                                               err_msg=f"{name} {h} {key}")

    def test_online_burn_in_rows_never_used(self):
        res = result("C_online")
        self.assertTrue((res["d"].match_datetime_utc > P.burn_in_end(INPUTS)).all())


class Engine(unittest.TestCase):
    def test_same_match_row_order_is_irrelevant_and_matches_production_engine(self):
        res = result("B_train")
        scored = res["scored"][res["scored"].usable]
        shuffled = scored.sample(frac=1.0, random_state=5)
        d, raw, _, _ = P.predictors(shuffled, res["fitted"])
        for key in raw:
            np.testing.assert_allclose(raw[key], res["raw"][key], atol=1e-9, err_msg=key)
        # the production engine freezes all pre-match states of a match before updating
        import build_dynamic_player_rating as engine
        frame = scored.rename(columns={"score": "final_stage3_score_candidate"}).sort_values(
            ["match_datetime_utc", "match_id"])
        saved = dict(engine.POSITION_BASELINE)
        engine.POSITION_BASELINE.update(res["fitted"]["offsets"])
        try:
            for v in "ABC":
                out = run_variant(frame, v).set_index(P.KEY).post_match_player_rating
                got = res["d"][P.KEY].assign(x=res["raw"][f"variant_{v}"]).set_index(P.KEY).x
                np.testing.assert_allclose(got, out.loc[got.index], atol=1e-9, err_msg=v)
        finally:
            engine.POSITION_BASELINE.update(saved)

    def test_one_row_per_player_per_match(self):
        self.assertFalse(INPUTS.duplicated(P.KEY).any())
        self.assertFalse(INPUTS.duplicated(["player_id", "match_datetime_utc"]).any())

    def test_matched_ewma_equivalence_in_every_pipeline(self):
        for name in HELD_OUT:
            res = result(name)
            with self.subTest(name):
                self.assertEqual(res["aux"]["clipped"]["A"], 0)
                np.testing.assert_allclose(res["preds"][3]["variant_A"],
                                           res["preds"][3]["matched_ewma"], atol=1e-8)


class Evaluation(unittest.TestCase):
    def test_common_cohort_identical_for_all_methods(self):
        for name in HELD_OUT:
            res = result(name)
            for h in P.HORIZONS:
                for split in ("validation", "test"):
                    m = E.cohort(res, split, h)
                    with self.subTest(pipeline=name, split=split, horizon=h):
                        self.assertGreater(m.sum(), 0)
                        self.assertTrue(all(np.isfinite(p[m]).all()
                                            for p in res["preds"][h].values()))
                        np.testing.assert_array_equal(m, P.usable_rows(res["d"], split, h, True))

    def test_bootstrap_deterministic_and_matches_existing_implementation(self):
        res = result("A_retro")
        m = E.cohort(res, "test", 3)
        d, y = res["d"], res["d"].y3.to_numpy(float)
        run = [E.compare(E.Clusters(d.player_id[m].to_numpy()), res["preds"][3], y, m,
                         "variant_A", "last5") for _ in range(2)]
        self.assertEqual(run[0], run[1])
        c = d.loc[m, ["player_id", "y3"]].assign(a=res["preds"][3]["variant_A"][m],
                                                 b=res["preds"][3]["last5"][m])
        diffs, _ = E.bootstrap_diff(c, "a", "b", "y3", n_boot=200)
        cl = E.Clusters(d.player_id[m].to_numpy(), n_boot=200)
        np.testing.assert_allclose(cl.mae(c.a.to_numpy(), c.y3.to_numpy())
                                   - cl.mae(c.b.to_numpy(), c.y3.to_numpy()), diffs, atol=1e-10)

    def test_original_pipeline_reproduces_frozen_results(self):
        if not (P.PROCESSED / "player_match_performance.parquet").exists() or not (
                P.BASE / "outputs/tables/stage5_primary_method_comparison.csv").exists():
            self.skipTest("needs the first-stage outputs built from the authorized data")
        res = result("original")
        old = pd.read_parquet(P.PROCESSED / "player_match_performance.parquet")
        old = old[old.score_eligible & old.final_stage3_score_candidate.notna()]
        new = res["scored"].set_index(P.KEY).score
        np.testing.assert_allclose(old.set_index(P.KEY).final_stage3_score_candidate,
                                   new.reindex(old.set_index(P.KEY).index), atol=1e-12)
        frozen = pd.read_csv(P.BASE / "outputs/tables/stage5_primary_method_comparison.csv")
        d = res["d"]
        m = (d.split == "test").to_numpy() & d.y3.notna().to_numpy()
        for _, r in frozen.iterrows():
            mae = np.mean(np.abs(res["preds"][3][r.method][m] - d.y3[m]))
            self.assertAlmostEqual(round(mae, 3), r.MAE, places=3, msg=r.method)

    def test_full_rebuild_deterministic(self):
        a, _ = scores(INPUTS, "B_train")
        b, _ = scores(INPUTS, "B_train")
        pd.testing.assert_series_equal(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
