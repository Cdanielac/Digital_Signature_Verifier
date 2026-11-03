import unittest
from datetime import datetime

from components.history import history_entry

RESULT = {
    "similitud": 0.7123,
    "distancia": 0.5754,
    "threshold_aplicado": 0.668,
    "es_genuina": True,
}


class HistoryEntryTest(unittest.TestCase):
    def test_entry_fields(self):
        entry = history_entry(RESULT, "a.jpg", "b.jpg", datetime(2026, 10, 31, 14, 5, 9))
        self.assertEqual(entry["Hora"], "14:05:09")
        self.assertEqual(entry["Firma 1"], "a.jpg")
        self.assertEqual(entry["Firma 2"], "b.jpg")
        self.assertNotIn("Puntaje", entry)
        self.assertEqual(entry["Similitud"], 0.7123)
        self.assertEqual(entry["Distancia"], 0.5754)
        self.assertEqual(entry["Umbral"], 0.668)
        self.assertEqual(entry["Veredicto"], "Genuina")

    def test_columns_in_order(self):
        cols = list(history_entry(RESULT, "a", "b", datetime(2026, 1, 1)))
        self.assertEqual(
            cols,
            ["Hora", "Firma 1", "Firma 2", "Similitud", "Distancia", "Umbral", "Tolerancia", "Veredicto"],
        )

    def test_forged_verdict(self):
        res = dict(RESULT, similitud=0.5, es_genuina=False)
        entry = history_entry(res, "a", "b", datetime(2026, 1, 1))
        self.assertEqual(entry["Veredicto"], "Falsificada")

    def test_three_way_verdict_and_tolerance(self):
        entry = history_entry(RESULT, "a", "b", datetime(2026, 1, 1), veredicto="dudosa", tolerancia=0.10)
        self.assertEqual(entry["Veredicto"], "Dudosa")
        self.assertEqual(entry["Tolerancia"], "10 %")

    def test_binary_mode_has_no_tolerance(self):
        entry = history_entry(RESULT, "a", "b", datetime(2026, 1, 1))
        self.assertEqual(entry["Tolerancia"], "—")

    def test_tolerance_column_after_threshold(self):
        cols = list(history_entry(RESULT, "a", "b", datetime(2026, 1, 1)))
        self.assertEqual(cols.index("Tolerancia"), cols.index("Umbral") + 1)

    def test_entry_holds_no_image_data(self):
        res = dict(RESULT, imagen_normalizada_1="AAAA", imagen_normalizada_2="BBBB")
        entry = history_entry(res, "a", "b", datetime(2026, 1, 1))
        self.assertFalse(any("imagen" in k.lower() for k in entry))


if __name__ == "__main__":
    unittest.main()
