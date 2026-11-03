"""Smoke de la página de verificación con Streamlit AppTest (sin backend)."""

import base64
import io
import json
import os
import unittest
from unittest import mock

from PIL import Image
from streamlit.testing.v1 import AppTest

_buf = io.BytesIO()
Image.new("L", (30, 20), 255).save(_buf, format="PNG")
PNG = _buf.getvalue()
PNG_B64 = base64.b64encode(PNG).decode("ascii")

PAGE = os.path.join(os.path.dirname(__file__), "..", "pages", "verification.py")
REF_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "Backend", "app", "reference", "reference_scores.json"
)
with open(REF_PATH, encoding="utf-8") as f:
    REF = json.load(f)


def _last(similitud):
    return {
        "result": {
            "similitud": similitud, "distancia": round(2 * (1 - similitud), 4),
            "threshold_aplicado": 0.668, "es_genuina": similitud >= 0.668,
            "imagen_normalizada_1": PNG_B64, "imagen_normalizada_2": PNG_B64,
        },
        "name1": "genuina_01.jpeg", "name2": "falsa_03.jpeg", "bytes1": PNG, "bytes2": PNG,
    }


def _app(similitud):
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.session_state["token"] = "t"
    at.session_state["last_result"] = _last(similitud)
    return at


def _run(at, ref=REF):
    import streamlit as st

    st.cache_data.clear()
    target = mock.Mock(return_value=ref) if ref is not None else mock.Mock(side_effect=RuntimeError("sin backend"))
    with mock.patch("components.api_client.get_reference_scores", target):
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


class VerificationPageTest(unittest.TestCase):
    def test_doubtful_with_zone_on(self):
        # Zona de duda al 10 % calculada de la referencia: [0.628, 0.713).
        at = _run(_app(0.70))
        self.assertEqual(len(at.warning), 1)
        self.assertIn("Dudosa", at.warning[0].value)
        self.assertEqual(len(at.success), 0)
        self.assertEqual(len(at.error), 0)

    def test_genuine_at_threshold_with_zone_off(self):
        at = _app(0.67)
        at.run()  # primera corrida para crear el widget
        at = _run(at)
        at.toggle(key="zona_duda").set_value(False)
        at = _run(at)
        self.assertEqual(len(at.success), 1)
        self.assertIn("genuina", at.success[0].value)
        self.assertEqual(len(at.warning), 0)

    def test_slider_is_in_similarity_units(self):
        at = _app(0.67)
        at.run()
        at = _run(at)
        at.toggle(key="zona_duda").set_value(False)
        at = _run(at)
        slider = at.slider[0]
        self.assertEqual(slider.label, "Umbral de similitud")
        self.assertEqual((slider.min, slider.max), (0.0, 1.0))
        self.assertAlmostEqual(slider.value, 0.668)

    def test_high_similarity_is_genuine(self):
        at = _run(_app(0.80))
        self.assertEqual(len(at.success), 1)
        self.assertIn("genuina", at.success[0].value)

    def test_low_similarity_is_forged(self):
        at = _run(_app(0.55))
        self.assertEqual(len(at.error), 1)
        self.assertIn("falsificada", at.error[0].value)

    def test_metrics_have_no_puntaje(self):
        at = _run(_app(0.80))
        labels = [m.label for m in at.metric]
        self.assertIn("Similitud", labels)
        self.assertIn("Distancia", labels)
        self.assertNotIn("Puntaje normalizado", labels)

    def test_reference_failure_falls_back_to_binary(self):
        at = _run(_app(0.70), ref=None)
        self.assertEqual(len(at.warning), 0)
        self.assertEqual(len(at.success), 1)  # 0.70 >= 0.668 en binario
        self.assertTrue(any("no disponible" in c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
