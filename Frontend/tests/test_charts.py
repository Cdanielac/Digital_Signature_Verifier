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
    score_domain,
    slider_range,
)

# Puntajes S-norm de ejemplo (no acotados a [0, 1]).
GENUINE = [4.5, 3.8, 2.4, 1.9]
SKILLED = [2.5, 1.2, 0.4, -0.6]


class ErrorRatesTest(unittest.TestCase):
    def test_far_and_frr_basic(self):
        far, frr = error_rates(GENUINE, SKILLED, 2.0)
        self.assertAlmostEqual(far, 0.25)  # solo 2.5 de las hábiles >= 2.0
        self.assertAlmostEqual(frr, 0.25)  # solo 1.9 de las genuinas < 2.0

    def test_boundary_equal_to_threshold(self):
        # Igual al umbral => se acepta (FAR la cuenta; FRR no la cuenta).
        far, frr = error_rates([2.0, 3.0], [2.0, 0.2], 2.0)
        self.assertAlmostEqual(far, 0.5)
        self.assertAlmostEqual(frr, 0.0)

    def test_extreme_thresholds(self):
        self.assertEqual(error_rates(GENUINE, SKILLED, -100.0), (1.0, 0.0))
        self.assertEqual(error_rates(GENUINE, SKILLED, 100.0), (0.0, 1.0))

    def test_empty_lists_rejected(self):
        with self.assertRaises(ValueError):
            error_rates([], SKILLED, 0.5)
        with self.assertRaises(ValueError):
            error_rates(GENUINE, [], 0.5)


class FormatTest(unittest.TestCase):
    def test_decimal_comma(self):
        self.assertEqual(format_es(0.668), "0,668")
        self.assertEqual(format_es(0.3646 * 100, 1), "36,5")
        self.assertEqual(format_es(2.11, 2), "2,11")


class DomainTest(unittest.TestCase):
    def test_score_domain_covers_data_and_extras(self):
        lo, hi = score_domain(GENUINE, SKILLED, extra=(7.3, 2.11))
        self.assertLessEqual(lo, -0.6)
        self.assertGreaterEqual(hi, 7.3)
        self.assertEqual(lo, int(lo))  # redondeado hacia afuera a enteros
        self.assertEqual(hi, int(hi))

    def test_score_domain_ignores_none(self):
        self.assertEqual(score_domain([1.0, 2.0], [0.5], extra=(None,)), (0.0, 2.0))

    def test_slider_range_uses_percentiles_rounded_outward(self):
        genuine = [float(x) for x in range(0, 101)]  # 0..100
        skilled = [50.0]
        lo, hi = slider_range(genuine, skilled)
        # P1 ~ 1, P99 ~ 99: se redondea hacia afuera
        self.assertLessEqual(lo, 1.0)
        self.assertGreaterEqual(hi, 99.0)
        self.assertEqual(lo, float(int(lo)))

    def test_slider_range_contains_reference_threshold(self):
        lo, hi = slider_range(GENUINE, SKILLED, include=(2.11,))
        self.assertLessEqual(lo, 2.11)
        self.assertGreaterEqual(hi, 2.11)


class DistributionChartTest(unittest.TestCase):
    def setUp(self):
        self.chart = distribution_chart(GENUINE, SKILLED, 2.11, result=3.5)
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
        self.assertIn("Umbral 2,11", self.text)
        self.assertIn("Resultado 3,50", self.text)

    def test_without_result_only_threshold_rule(self):
        text = json.dumps(distribution_chart(GENUINE, SKILLED, 0.5).to_dict(), ensure_ascii=False)
        self.assertEqual(text.count('"type": "rule"'), 1)
        self.assertNotIn("Resultado", text)

    def test_x_axis_domain_comes_from_data_not_unit_interval(self):
        lo, hi = score_domain(GENUINE, SKILLED, extra=(2.11, 3.5))
        self.assertIn(f'"domain": {json.dumps([lo, hi])}', json.dumps(self.spec))
        self.assertNotIn('"domain": [0, 1]', json.dumps(self.spec))
        self.assertIn("S-norm", self.text)

    def test_result_outside_data_range_still_inside_domain(self):
        text = json.dumps(distribution_chart(GENUINE, SKILLED, 2.11, result=9.2).to_dict())
        self.assertIn("10", text)  # el dominio se amplía para contener el resultado


class GaugeChartTest(unittest.TestCase):
    def test_zones_threshold_and_marker(self):
        chart = gauge_chart(3.5, 2.11, domain=(-1.0, 7.0))
        self.assertIsInstance(chart, alt.LayerChart)
        text = json.dumps(chart.to_dict(), ensure_ascii=False)
        self.assertIn("Falsificada", text)
        self.assertIn("Genuina", text)
        self.assertIn("Umbral 2,11", text)
        self.assertIn("3,50", text)
        self.assertIn("Puntaje S-norm", text)
        self.assertIn('"type": "rect"', text)
        self.assertIn('"type": "rule"', text)

    def test_zone_boundaries_follow_threshold(self):
        text = json.dumps(gauge_chart(0.2, 0.4, domain=(-1.0, 2.0)).to_dict(), ensure_ascii=False)
        self.assertIn("0.4", text)
        self.assertIn('"domain": [-1.0, 2.0]', text)

    def test_default_domain_contains_result_and_threshold(self):
        text = json.dumps(gauge_chart(8.4, 2.11).to_dict())
        self.assertIn("9", text)


class VerdictTest(unittest.TestCase):
    def test_boundary_is_genuine(self):
        self.assertTrue(is_genuine(2.11, 2.11))
        self.assertFalse(is_genuine(2.1099, 2.11))

    def test_negative_scores(self):
        self.assertFalse(is_genuine(-0.3, 2.11))


class ErrorRatesTextTest(unittest.TestCase):
    def test_sentence(self):
        text = error_rates_text(0.3051, 0.2676, 2.11)
        self.assertIn("Con umbral 2,11", text)
        self.assertIn("30,5 %", text)
        self.assertIn("26,8 %", text)
        self.assertIn("falsificaciones hábiles", text)
        self.assertIn("validación cruzada del Exp 9a", text)


if __name__ == "__main__":
    unittest.main()


class ZoneChartsTest(unittest.TestCase):
    ZONA = (1.53, 2.85)

    def test_gauge_labels_zone_and_keeps_result(self):
        spec = json.dumps(gauge_chart(2.2, 2.11, domain=(-1, 6), zone=self.ZONA).to_dict())
        self.assertIn("Zona de duda", spec)
        self.assertIn("Resultado 2,20", spec)

    def test_gauge_without_zone_unchanged(self):
        spec = json.dumps(gauge_chart(2.2, 2.11, domain=(-1, 6)).to_dict())
        self.assertNotIn("Zona de duda", spec)
        self.assertIn("Umbral 2,11", spec)

    def test_distribution_labels_zone_and_keeps_result(self):
        spec = json.dumps(distribution_chart(GENUINE, SKILLED, 2.11, result=2.2, zone=self.ZONA).to_dict())
        self.assertIn("Zona de duda", spec)
        self.assertIn("Resultado 2,20", spec)
        self.assertNotIn("Umbral 2,11", spec)

    def test_distribution_without_zone_unchanged(self):
        spec = json.dumps(distribution_chart(GENUINE, SKILLED, 2.11, result=2.2).to_dict())
        self.assertNotIn("Zona de duda", spec)
        self.assertIn("Umbral 2,11", spec)
