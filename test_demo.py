import math
import unittest

from demo import (CHERRY, ORANGE, PHONE, cosine, dot, scaled_dot, softmax,
                  variance_stats)


class DemoTests(unittest.TestCase):
    def test_dot_exact(self):
        self.assertEqual(dot(CHERRY, ORANGE), 12)
        self.assertEqual(dot(CHERRY, PHONE), 3)
        self.assertEqual(dot(ORANGE, PHONE), 0)

    def test_cosine(self):
        self.assertAlmostEqual(cosine(CHERRY, ORANGE), 4 / math.sqrt(17))
        self.assertAlmostEqual(cosine(CHERRY, PHONE), 1 / math.sqrt(17))
        self.assertAlmostEqual(cosine(ORANGE, PHONE), 0.0)

    def test_softmax_sums_to_one(self):
        scores = [scaled_dot(CHERRY, k) for k in (CHERRY, ORANGE, PHONE)]
        self.assertAlmostEqual(sum(softmax(scores)), 1.0)
        self.assertAlmostEqual(sum(softmax([1000.0, 1001.0])), 1.0)

    def test_scaled_dot_formula(self):
        self.assertAlmostEqual(scaled_dot(CHERRY, ORANGE), 12 / math.sqrt(2))
        self.assertAlmostEqual(scaled_dot([1] * 4, [2] * 4), 8 / 2)

    def test_length_effect(self):
        doubled = [2 * x for x in ORANGE]
        self.assertEqual(dot(CHERRY, doubled), 2 * dot(CHERRY, ORANGE))
        self.assertAlmostEqual(cosine(CHERRY, doubled), cosine(CHERRY, ORANGE))

    def test_variance_scaling(self):
        stats = [variance_stats(dk) for dk in (4, 64, 512)]
        raw = [r for r, _ in stats]
        self.assertEqual(raw, sorted(raw))
        for _, scaled in stats:
            self.assertAlmostEqual(scaled, 1.0, delta=0.2)

    def test_variance_is_deterministic(self):
        self.assertEqual(variance_stats(64), variance_stats(64))


if __name__ == "__main__":
    unittest.main()
