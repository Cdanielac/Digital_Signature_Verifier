import json
import os
import unittest

from components.decision import (
    TOLERANCIAS,
    doubt_zone,
    etiqueta_veredicto,
    three_way_verdict,
    zone_share,
    zone_text,
)

REF_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "Backend", "app", "reference", "reference_scores.json"
)
with open(REF_PATH, encoding="utf-8") as f:
    REF = json.load(f)


class ZoneOracleTest(unittest.TestCase):
    """Mismos bordes que el backend, sobre la referencia real."""

    ORACULOS = {0.05: (0.61, 0.73), 0.10: (0.63, 0.71), 0.15: (0.64, 0.70), 0.20: (0.65, 0.69)}

    def test_edges_per_tolerance(self):
        for tol, (lo, hi) in self.ORACULOS.items():
            zona = doubt_zone(REF["genuine"], REF["skilled_forgery"], tol)
            self.assertEqual((round(zona[0], 2), round(zona[1], 2)), (lo, hi), tol)

    def test_offered_tolerances(self):
        self.assertEqual(TOLERANCIAS, (0.05, 0.10, 0.15, 0.20))

    def test_share_in_zone_matches_measured_table(self):
        zona = doubt_zone(REF["genuine"], REF["skilled_forgery"], 0.10)
        gen, hab = zone_share(REF["genuine"], REF["skilled_forgery"], zona)
        self.assertAlmostEqual(gen, 0.45, delta=0.01)
        self.assertAlmostEqual(hab, 0.51, delta=0.01)


class VerdictTest(unittest.TestCase):
    ZONA = (0.63, 0.71)

    def test_edges(self):
        self.assertEqual(three_way_verdict(0.71, self.ZONA, 0.668), "genuina")
        self.assertEqual(three_way_verdict(0.63, self.ZONA, 0.668), "dudosa")
        self.assertEqual(three_way_verdict(0.6299, self.ZONA, 0.668), "falsificada")

    def test_no_zone_is_binary(self):
        self.assertIsNone(doubt_zone([0.8, 0.9], [0.1, 0.2], 0.10))
        self.assertEqual(three_way_verdict(0.668, None, 0.668), "genuina")
        self.assertEqual(three_way_verdict(0.667, None, 0.668), "falsificada")

    def test_labels(self):
        self.assertEqual(etiqueta_veredicto("dudosa"), "Dudosa")
        self.assertEqual(etiqueta_veredicto("genuina"), "Genuina")
        self.assertEqual(etiqueta_veredicto("falsificada"), "Falsificada")


class ZoneTextTest(unittest.TestCase):
    def test_text_mentions_edges_tolerance_and_source(self):
        txt = zone_text((0.6281, 0.7134), 0.10, 0.45, 0.41)
        self.assertIn("[0,628; 0,713)", txt)
        self.assertIn("10 %", txt)
        self.assertIn("Exp 8", txt)
        self.assertIn("45 %", txt)
        self.assertIn("41 %", txt)


if __name__ == "__main__":
    unittest.main()
