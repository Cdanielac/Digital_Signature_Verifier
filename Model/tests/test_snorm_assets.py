import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Model.build_snorm_assets import eer_point, es_habil  # noqa: E402


class EerPointTest(unittest.TestCase):
    def test_perfect_separation_has_zero_eer(self):
        eer, _ = eer_point([1, 1, 0, 0], [2.0, 1.5, -1.0, -2.0])
        self.assertAlmostEqual(eer, 0.0)

    def test_threshold_separates_classes(self):
        _, thr = eer_point([1, 1, 0, 0], [2.0, 1.5, -1.0, -2.0])
        self.assertTrue(-1.0 < thr <= 1.5)

    def test_overlap_gives_positive_eer(self):
        eer, _ = eer_point([1, 1, 0, 0], [2.0, 0.0, 1.0, -2.0])
        self.assertAlmostEqual(eer, 0.5)


class SkilledPairTest(unittest.TestCase):
    def test_same_person_negative_is_skilled(self):
        self.assertTrue(es_habil("d/persona01/genuina_01.jpeg", "d/persona01/falsa_01.jpeg", 0))

    def test_other_person_negative_is_not_skilled(self):
        self.assertFalse(es_habil("d/persona01/genuina_01.jpeg", "d/persona02/genuina_01.jpeg", 0))

    def test_positive_is_not_skilled_forgery(self):
        self.assertFalse(es_habil("d/persona01/a.jpeg", "d/persona01/b.jpeg", 1))


if __name__ == "__main__":
    unittest.main()
