import unittest

import numpy as np

from app.services.score_normalization import cohort_stats, snorm, similarity


class SimilarityTest(unittest.TestCase):
    def test_identical_and_opposite(self):
        a = np.array([1.0, 0.0])
        self.assertAlmostEqual(similarity(a, a), 1.0)
        self.assertAlmostEqual(similarity(a, -a), 0.0)  # distancia 2 -> similitud 0


class CohortStatsTest(unittest.TestCase):
    def test_hand_computed(self):
        # e = (1,0); cohorte: (1,0) -> dist 0 -> sim 1.0; (0,1) -> dist sqrt2 -> sim 1 - sqrt2/2
        e = np.array([1.0, 0.0])
        cohort = np.array([[1.0, 0.0], [0.0, 1.0]])
        s2 = 1 - np.sqrt(2) / 2
        mean, std = cohort_stats(e, cohort)
        self.assertAlmostEqual(mean, (1.0 + s2) / 2)
        # desvío muestral (ddof=1), igual que torch.std en la evaluación
        self.assertAlmostEqual(std, abs(1.0 - s2) / np.sqrt(2))

    def test_requires_two_cohort_signatures(self):
        with self.assertRaises(ValueError):
            cohort_stats(np.array([1.0, 0.0]), np.array([[1.0, 0.0]]))


class SnormTest(unittest.TestCase):
    def test_hand_computed(self):
        # 0.5 * [(0.8-0.6)/0.1 + (0.8-0.5)/0.2] = 0.5 * (2 + 1.5) = 1.75
        self.assertAlmostEqual(snorm(0.8, (0.5, 0.2), (0.6, 0.1)), 1.75)

    def test_symmetric(self):
        a, b = (0.5, 0.2), (0.6, 0.1)
        self.assertAlmostEqual(snorm(0.7, a, b), snorm(0.7, b, a))

    def test_zero_std_rejected(self):
        with self.assertRaises(ValueError):
            snorm(0.7, (0.5, 0.0), (0.6, 0.1))


if __name__ == "__main__":
    unittest.main()
