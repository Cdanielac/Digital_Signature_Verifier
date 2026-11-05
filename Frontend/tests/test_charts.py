import json
import unittest

import altair as alt
import numpy as np

from components.charts import (
    density_curves,
    distribution_chart,
    error_rates,
    error_rates_text,
    format_es,
    gauge_chart,
    is_genuine,
    score_domain,
)

# Similitudes de ejemplo (Exp 8, escala 0-1).
GENUINE = [0.85, 0.78, 0.72, 0.66]
SKILLED = [0.70, 0.62, 0.55, 0.45]


class ErrorRatesTest(unittest.TestCase):
    def test_far_and_frr_basic(self):
        far, frr = error_rates(GENUINE, SKILLED, 0.7)
        self.assertAlmostEqual(far, 0.25)  # solo 0.70 de las hábiles >= 0.7
        self.assertAlmostEqual(frr, 0.25)  # solo 0.66 de las genuinas < 0.7

    def test_boundary_equal_to_threshold(self):
        # Igual al umbral => se acepta (FAR la cuenta; FRR no la cuenta).
        far, frr = error_rates([0.7, 0.8], [0.7, 0.2], 0.7)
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
        self.assertEqual(format_es(0.7, 2), "0,70")


class DomainTest(unittest.TestCase):
    def test_score_domain_covers_data_and_extras(self):
        lo, hi = score_domain(GENUINE, SKILLED, extra=(0.93, 0.668))
        self.assertLessEqual(lo, 0.45)
        self.assertGreaterEqual(hi, 0.93)
        # redondeado hacia afuera a múltiplos de 0.05
        self.assertAlmostEqual(lo / 0.05, round(lo / 0.05))
        self.assertAlmostEqual(hi / 0.05, round(hi / 0.05))

    def test_score_domain_ignores_none(self):
        self.assertEqual(score_domain([0.31, 0.42], [0.5], extra=(None,)), (0.30, 0.50))

    def test_score_domain_tight_to_data(self):
        self.assertEqual(score_domain(GENUINE, SKILLED, extra=(0.668,)), (0.45, 0.85))


class DistributionChartTest(unittest.TestCase):
    def setUp(self):
        self.chart = distribution_chart(GENUINE, SKILLED, 0.668, result=0.8)
        self.spec = self.chart.to_dict()
        self.text = json.dumps(self.spec, ensure_ascii=False)

    def test_is_layered_altair_chart(self):
        self.assertIsInstance(self.chart, alt.LayerChart)
        self.assertGreaterEqual(len(self.spec["layer"]), 4)

    def test_density_by_class_with_spanish_labels(self):
        self.assertIn("Firmas genuinas", self.text)
        self.assertIn("Falsificaciones hábiles", self.text)

    def test_density_precomputed_without_vega_transforms(self):
        # La densidad se calcula en Python: el navegador solo dibuja (sin transform_density).
        self.assertNotIn('"density"', self.text)
        self.assertNotIn('"transform"', self.text)

    def test_density_areas_are_not_stacked(self):
        areas = [l for l in self.spec["layer"] if l["mark"]["type"] == "area"]
        self.assertEqual(len(areas), 1)
        self.assertIsNone(areas[0]["encoding"]["y"]["stack"])


    def test_threshold_and_result_marks(self):
        self.assertEqual(self.text.count('"type": "rule"'), 2)
        self.assertIn("Umbral 0,668", self.text)
        self.assertIn("Resultado 0,800", self.text)

    def test_without_result_only_threshold_rule(self):
        text = json.dumps(distribution_chart(GENUINE, SKILLED, 0.668).to_dict(), ensure_ascii=False)
        self.assertEqual(text.count('"type": "rule"'), 1)
        self.assertNotIn("Resultado", text)

    def test_x_axis_domain_comes_from_data_not_unit_interval(self):
        lo, hi = score_domain(GENUINE, SKILLED, extra=(0.668, 0.8))
        self.assertIn(f'"domain": {json.dumps([lo, hi])}', json.dumps(self.spec))
        self.assertNotIn('"domain": [0, 1]', json.dumps(self.spec))
        self.assertIn("Similitud", self.text)
        self.assertNotIn("S-norm", self.text)

    def test_result_outside_data_range_still_inside_domain(self):
        text = json.dumps(distribution_chart(GENUINE, SKILLED, 0.668, result=0.99).to_dict())
        self.assertIn("1.0", text)  # el dominio se amplía para contener el resultado


class GaugeChartTest(unittest.TestCase):
    def test_zones_threshold_and_marker(self):
        chart = gauge_chart(0.8, 0.668, domain=(0.3, 1.0))
        self.assertIsInstance(chart, alt.LayerChart)
        text = json.dumps(chart.to_dict(), ensure_ascii=False)
        self.assertIn("Falsificada", text)
        self.assertIn("Genuina", text)
        self.assertIn("Umbral 0,668", text)
        self.assertIn("0,800", text)
        self.assertIn("Similitud", text)
        self.assertIn('"type": "rect"', text)
        self.assertIn('"type": "rule"', text)

    def test_zone_boundaries_follow_threshold(self):
        text = json.dumps(gauge_chart(0.5, 0.668, domain=(0.3, 1.0)).to_dict(), ensure_ascii=False)
        self.assertIn("0.668", text)
        self.assertIn('"domain": [0.3, 1.0]', text)

    def test_default_domain_contains_result_and_threshold(self):
        text = json.dumps(gauge_chart(0.97, 0.668).to_dict())
        self.assertIn("1.0", text)


class VerdictTest(unittest.TestCase):
    def test_boundary_is_genuine(self):
        self.assertTrue(is_genuine(0.668, 0.668))
        self.assertFalse(is_genuine(0.6679, 0.668))

    def test_low_scores(self):
        self.assertFalse(is_genuine(0.3, 0.668))


class ErrorRatesTextTest(unittest.TestCase):
    def test_sentence(self):
        text = error_rates_text(0.3257, 0.2729, 0.668)
        self.assertIn("Con umbral 0,668", text)
        self.assertIn("32,6 %", text)
        self.assertIn("27,3 %", text)
        self.assertIn("falsificaciones hábiles", text)
        self.assertIn("validación cruzada del Exp 8", text)

class DensityCurvesTest(unittest.TestCase):
    def test_one_curve_per_class_on_the_domain(self):
        df = density_curves(GENUINE, SKILLED, (0.3, 1.0), steps=50)
        self.assertEqual(sorted(df["Clase"].unique()), ["Falsificaciones hábiles", "Firmas genuinas"])
        self.assertEqual(len(df), 100)
        self.assertAlmostEqual(df["similitud"].min(), 0.3)
        self.assertAlmostEqual(df["similitud"].max(), 1.0)
        self.assertTrue((df["densidad"] >= 0).all())

    def test_each_curve_integrates_to_about_one(self):
        df = density_curves(GENUINE, SKILLED, (-1.0, 2.0), steps=2000)
        for _, curva in df.groupby("Clase"):
            area = np.trapezoid(curva["densidad"], curva["similitud"])
            self.assertAlmostEqual(area, 1.0, places=2)

    def test_constant_values_do_not_break(self):
        df = density_curves([0.7, 0.7], [0.5], (0.0, 1.0), steps=20)
        self.assertTrue(np.isfinite(df["densidad"]).all())

    def test_empty_class_rejected(self):
        with self.assertRaises(ValueError):
            density_curves([], SKILLED, (0.0, 1.0))

if __name__ == "__main__":
    unittest.main()


class ZoneChartsTest(unittest.TestCase):
    ZONA = (0.63, 0.71)

    def test_gauge_labels_zone_and_keeps_result(self):
        spec = json.dumps(gauge_chart(0.7, 0.668, domain=(0.3, 1.0), zone=self.ZONA).to_dict())
        self.assertIn("Zona de duda", spec)
        self.assertIn("Resultado 0,700", spec)

    def test_gauge_without_zone_unchanged(self):
        spec = json.dumps(gauge_chart(0.7, 0.668, domain=(0.3, 1.0)).to_dict())
        self.assertNotIn("Zona de duda", spec)
        self.assertIn("Umbral 0,668", spec)

    def test_distribution_labels_zone_and_keeps_result(self):
        spec = json.dumps(distribution_chart(GENUINE, SKILLED, 0.668, result=0.7, zone=self.ZONA).to_dict())
        self.assertIn("Zona de duda", spec)
        self.assertIn("Resultado 0,700", spec)
        self.assertNotIn("Umbral 0,668", spec)

    def test_distribution_without_zone_unchanged(self):
        spec = json.dumps(distribution_chart(GENUINE, SKILLED, 0.668, result=0.7).to_dict())
        self.assertNotIn("Zona de duda", spec)
        self.assertIn("Umbral 0,668", spec)

    def test_distribution_legend_can_be_hidden(self):
        con = json.dumps(distribution_chart(GENUINE, SKILLED, 0.668).to_dict())
        sin = json.dumps(distribution_chart(GENUINE, SKILLED, 0.668, legend=False).to_dict())
        self.assertIn('"legend": {"orient": "top"', con)
        self.assertNotIn('"orient": "top"', sin)
