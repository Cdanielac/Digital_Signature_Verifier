import unittest
from datetime import datetime

from components.charts import error_rates_text
from components.history import history_entry, is_genuine

RESULT = {"similitud": 0.7123, "distancia": 0.5754, "threshold_aplicado": 0.668, "es_genuina": True}


class VerdictTest(unittest.TestCase):
    def test_boundary_is_genuine(self):
        self.assertTrue(is_genuine(0.668, 0.668))
        self.assertFalse(is_genuine(0.6679, 0.668))


class HistoryEntryTest(unittest.TestCase):
    def test_entry_fields(self):
        entry = history_entry(RESULT, "a.jpg", "b.jpg", datetime(2026, 10, 31, 14, 5, 9))
        self.assertEqual(entry["Hora"], "14:05:09")
        self.assertEqual(entry["Firma 1"], "a.jpg")
        self.assertEqual(entry["Firma 2"], "b.jpg")
        self.assertEqual(entry["Similitud"], 0.7123)
        self.assertEqual(entry["Distancia"], 0.5754)
        self.assertEqual(entry["Umbral"], 0.668)
        self.assertEqual(entry["Veredicto"], "Genuina")

    def test_forged_verdict(self):
        res = dict(RESULT, similitud=0.5, es_genuina=False)
        entry = history_entry(res, "a", "b", datetime(2026, 1, 1))
        self.assertEqual(entry["Veredicto"], "Falsificada")

    def test_entry_holds_no_image_data(self):
        res = dict(RESULT, imagen_normalizada_1="AAAA", imagen_normalizada_2="BBBB")
        entry = history_entry(res, "a", "b", datetime(2026, 1, 1))
        self.assertFalse(any("imagen" in k.lower() for k in entry))


class ErrorRatesTextTest(unittest.TestCase):
    def test_sentence(self):
        text = error_rates_text(0.3646, 0.2116, 0.668)
        self.assertIn("Con umbral 0,668", text)
        self.assertIn("36,5 %", text)
        self.assertIn("21,2 %", text)
        self.assertIn("falsificaciones hábiles", text)
        self.assertIn("validación cruzada del Exp 8", text)


if __name__ == "__main__":
    unittest.main()
