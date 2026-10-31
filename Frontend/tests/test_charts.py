import json
import unittest

import altair as alt

from components.charts import (
    distribution_chart,
    error_rates,
    error_rates_text,
    format_es,
    gauge_chart,
    is_genuine,
)

GENUINE = [0.9, 0.8, 0.7, 0.6]
SKILLED = [0.7, 0.5, 0.4, 0.3]


class ErrorRatesTest(unittest.TestCase):
    def test_far_and_frr_basic(self):
        far, frr = error_rates(GENUINE, SKILLED, 0.65)
        self.assertAlmostEqual(far, 0.25)  # solo 0.7 de las hábiles >= 0.65
        self.assertAlmostEqual(frr, 0.25)  # solo 0.6 de las genuinas < 0.65

    def test_boundary_equal_to_threshold(self):
        # Igual al umbral => se acepta (FAR la cuenta; FRR no la cuenta).
        far, frr = error_rates([0.7, 0.9], [0.7, 0.2], 0.7)
        self.assertAlmostEqual(far, 0.5)
        self.assertAlmostEqual(frr, 0.0)

    def test_extreme_thresholds(self):
        self.assertEqual(error_rates(GENUINE, SKILLED, 0.0), (1.0, 0.0))
        self.assertEqual(error_rates(GENUINE, SKILLED, 1.0), (0.0, 1.0))

    def test_empty_lists_rejected(self):
        with self.assertRaises(ValueError):
            error_rates([], SKILLED, 0.5)
        with self.assertRaises(ValueError):
            error_rates(GENUINE, [], 0.5)


class FormatTest(unittest.TestCase):
    def test_decimal_comma(self):
        self.assertEqual(format_es(0.668), "0,668")
        self.assertEqual(format_es(0.3646 * 100, 1), "36,5")


class DistributionChartTest(unittest.TestCase):
    def setUp(self):
        self.chart = distribution_chart(GENUINE, SKILLED, 0.668, result=0.71)
        self.spec = self.chart.to_dict()
        self.text = json.dumps(self.spec, ensure_ascii=False)

    def test_is_layered_altair_chart(self):
        self.assertIsInstance(self.chart, alt.LayerChart)
        self.assertGreaterEqual(len(self.spec["layer"]), 4)

    def test_density_by_class_with_spanish_labels(self):
        self.assertIn('"density"', self.text)
        self.assertIn("Firmas genuinas", self.text)
        self.assertIn("Falsificaciones hábiles", self.text)
        self.assertIn('"groupby": ["Clase"]', self.text.replace("\n", ""))

    def test_threshold_and_result_marks(self):
        self.assertEqual(self.text.count('"type": "rule"'), 2)
        self.assertIn("Umbral 0,668", self.text)
        self.assertIn("Resultado 0,710", self.text)

    def test_without_result_only_threshold_rule(self):
        text = json.dumps(distribution_chart(GENUINE, SKILLED, 0.5).to_dict(), ensure_ascii=False)
        self.assertEqual(text.count('"type": "rule"'), 1)
        self.assertNotIn("Resultado", text)

    def test_x_axis_is_unit_interval(self):
        self.assertIn('"domain": [0, 1]', json.dumps(self.spec))


class GaugeChartTest(unittest.TestCase):
    def test_zones_threshold_and_marker(self):
        chart = gauge_chart(0.71, 0.668)
        self.assertIsInstance(chart, alt.LayerChart)
        text = json.dumps(chart.to_dict(), ensure_ascii=False)
        self.assertIn("Falsificada", text)
        self.assertIn("Genuina", text)
        self.assertIn("Umbral 0,668", text)
        self.assertIn("0,710", text)
        self.assertIn('"type": "rect"', text)
        self.assertIn('"type": "rule"', text)

    def test_zone_boundaries_follow_threshold(self):
        text = json.dumps(gauge_chart(0.2, 0.4).to_dict(), ensure_ascii=False)
        self.assertIn("0.4", text)


class VerdictTest(unittest.TestCase):
    def test_boundary_is_genuine(self):
        self.assertTrue(is_genuine(0.668, 0.668))
        self.assertFalse(is_genuine(0.6679, 0.668))


class ErrorRatesTextTest(unittest.TestCase):
    def test_sentence(self):
        text = error_rates_text(0.3646, 0.2116, 0.668)
        self.assertIn("Con umbral 0,668", text)
        self.assertIn("36,5 %", text)
        self.assertIn("21,2 %", text)
        self.assertIn("falsificaciones hábiles", text)
        self.assertIn("validación cruzada del Exp 9", text)


if __name__ == "__main__":
    unittest.main()
