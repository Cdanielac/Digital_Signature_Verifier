import unittest

from app.services.decision import doubt_zone, three_way_verdict
from app.services.reference_service import load_reference_scores


class DoubtZoneOracleTest(unittest.TestCase):
    """Bordes esperados sobre la referencia real (CV Exp 8, similitud cruda)."""

    ORACULOS = {0.05: (0.61, 0.73), 0.10: (0.63, 0.71), 0.15: (0.64, 0.70), 0.20: (0.65, 0.69)}

    def test_edges_per_tolerance(self):
        ref = load_reference_scores()
        for tol, (lo, hi) in self.ORACULOS.items():
            zona = doubt_zone(ref["genuine"], ref["skilled_forgery"], tol)
            self.assertIsNotNone(zona, tol)
            self.assertEqual((round(zona[0], 2), round(zona[1], 2)), (lo, hi), tol)


class DoubtZoneRuleTest(unittest.TestCase):
    def test_quantile_definition(self):
        genuine = list(range(10, 110))  # 10..109
        skilled = list(range(0, 100))   # 0..99
        lo, hi = doubt_zone(genuine, skilled, 0.10)
        self.assertAlmostEqual(lo, 19.9)   # cuantil 10 % de genuinas
        self.assertAlmostEqual(hi, 89.1)   # cuantil 90 % de hábiles

    def test_no_overlap_returns_none(self):
        self.assertIsNone(doubt_zone([5.0, 6.0, 7.0], [0.0, 1.0, 2.0], 0.10))

    def test_lo_equal_hi_returns_none(self):
        self.assertIsNone(doubt_zone([2.0, 2.0], [2.0, 2.0], 0.10))


class ThreeWayVerdictTest(unittest.TestCase):
    ZONA = (1.5, 2.8)

    def test_edges(self):
        self.assertEqual(three_way_verdict(2.8, self.ZONA, 2.11), "genuina")      # == hi
        self.assertEqual(three_way_verdict(1.5, self.ZONA, 2.11), "dudosa")       # == lo
        self.assertEqual(three_way_verdict(1.4999, self.ZONA, 2.11), "falsificada")
        self.assertEqual(three_way_verdict(2.7999, self.ZONA, 2.11), "dudosa")

    def test_far_values(self):
        self.assertEqual(three_way_verdict(5.0, self.ZONA, 2.11), "genuina")
        self.assertEqual(three_way_verdict(-1.0, self.ZONA, 2.11), "falsificada")

    def test_no_zone_is_binary_at_threshold(self):
        self.assertEqual(three_way_verdict(2.11, None, 2.11), "genuina")
        self.assertEqual(three_way_verdict(2.1099, None, 2.11), "falsificada")


if __name__ == "__main__":
    unittest.main()
