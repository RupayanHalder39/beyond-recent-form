"""Checks the algebra stated in the paper against the implementation, on random inputs. No data needed."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/prospective_validation/scripts"))
import pipeline as P  # noqa: E402

ALPHA = P.K_BASE / P.RATING_SCALE


class Algebra(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        n = 200
        self.score = rng.uniform(20, 80, n)
        self.offset = np.full(n, 1.1)
        self.weight = rng.choice([0.4, 0.7, 1.0], n)
        self.elo = rng.normal(0, 80, n)
        self.new = np.zeros(n, bool)
        self.new[[0, 90]] = True

    def smoother(self, x, step, start=50.0):
        out = np.empty(len(x))
        for i in range(len(x)):
            if self.new[i]:
                state = start
            state = (1 - step[i]) * state + step[i] * x[i]
            out[i] = state
        return out

    def rating(self, variant):
        r, clipped = P.ratings(self.score, self.new, self.offset, self.weight, self.elo, variant)
        return 50 + (r - P.INITIAL_RATING) / P.RATING_SCALE, clipped

    def test_variant_a_is_exponential_smoothing(self):  # Equation (9)
        state, clipped = self.rating("A")
        self.assertEqual(clipped, 0)
        np.testing.assert_allclose(state, self.smoother(self.score - self.offset, ALPHA * self.weight), atol=1e-9)

    def test_variant_b_smooths_an_opponent_adjusted_input(self):  # Equation (10)
        state, clipped = self.rating("B")
        self.assertEqual(clipped, 0)
        x = self.score - self.offset - P.OPPONENT_SCALE * self.elo
        np.testing.assert_allclose(state, self.smoother(x, ALPHA * self.weight), atol=1e-9)

    def test_variant_c_changes_only_the_step(self):  # Equation (10)
        seen = np.empty(len(self.score))
        for i in range(len(seen)):
            n = 0 if self.new[i] else n + 1
            seen[i] = n
        step = ALPHA * self.weight * np.array([P.history_decay(int(k)) for k in seen])
        x = self.score - self.offset - P.OPPONENT_SCALE * self.elo
        np.testing.assert_allclose(self.rating("C")[0], self.smoother(x, step), atol=1e-9)

    def test_prior50_splits_into_pull_and_adjusted_average(self):  # Equations (12)-(14)
        a, s = 0.09, self.score[:90]
        m = 50.0
        for t, value in enumerate(s, 1):
            m = (1 - a) * m + a * value
            w = (1 - a) ** np.arange(t - 1, -1, -1)
            adjusted = np.sum(w * s[:t]) / np.sum(w)
            self.assertAlmostEqual(m, (1 - a) ** t * 50 + (1 - (1 - a) ** t) * adjusted, places=9)

    def test_shrunk_rate_is_a_weighted_average(self):  # Equations (1)-(2)
        count = pd.Series([0.0, 2.0, 9.0])
        minutes = pd.Series([5.0, 45.0, 90.0])
        prior = pd.Series([1.5, 1.5, 1.5])
        q = P.S3.shrink_rate(count, minutes, prior, k=8.0)
        weight = minutes / (minutes + 90 * 8)
        np.testing.assert_allclose(q, weight * 90 * count / minutes + (1 - weight) * prior)


if __name__ == "__main__":
    unittest.main(verbosity=2)
