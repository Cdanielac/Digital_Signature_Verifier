import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Model.build_reference_scores import eer_point, es_habil, similitud  # noqa: E402


class EerPointTest(unittest.TestCase):
    def test_perfect_separation_has_zero_eer(self):
        eer, _ = eer_point([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.2])
        self.assertAlmostEqual(eer, 0.0)

    def test_threshold_separates_classes(self):
        _, thr = eer_point([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.2])
        self.assertTrue(0.3 < thr <= 0.8)

    def test_overlap_gives_positive_eer(self):
        eer, _ = eer_point([1, 1, 0, 0], [0.9, 0.5, 0.6, 0.1])
        self.assertAlmostEqual(eer, 0.5)


class SkilledPairTest(unittest.TestCase):
    def test_same_person_negative_is_skilled(self):
        self.assertTrue(es_habil("d/persona01/genuina_01.jpeg", "d/persona01/falsa_01.jpeg", 0))

    def test_other_person_negative_is_not_skilled(self):
        self.assertFalse(es_habil("d/persona01/genuina_01.jpeg", "d/persona02/genuina_01.jpeg", 0))

    def test_positive_is_not_skilled_forgery(self):
        self.assertFalse(es_habil("d/persona01/a.jpeg", "d/persona01/b.jpeg", 1))


class SimilitudTest(unittest.TestCase):
    def test_identical_embeddings_give_one(self):
        self.assertAlmostEqual(similitud([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_opposite_embeddings_give_zero(self):
        self.assertAlmostEqual(similitud([1.0, 0.0], [-1.0, 0.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
