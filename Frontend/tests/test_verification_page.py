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


def _card(at):
    cards = [m.value for m in at.markdown if 'role="status"' in m.value]
    assert len(cards) == 1, cards
    return cards[0]


class VerificationPageTest(unittest.TestCase):
    def test_doubtful_with_zone_on(self):
        # Zona de duda al 10 % calculada de la referencia: [0.628, 0.713).
        at = _run(_app(0.70))
        card = _card(at)
        self.assertIn("Requiere revisión pericial", card)
        self.assertIn("Zona de duda: [0,628; 0,713)", card)
        self.assertEqual(len(at.warning), 0)

    def test_genuine_at_threshold_with_zone_off(self):
        at = _app(0.67)
        at.run()  # primera corrida para crear el widget
        at = _run(at)
        at.toggle(key="zona_duda").set_value(False)
        at = _run(at)
        self.assertIn("Las firmas coinciden", _card(at))
        self.assertIn("Umbral aplicado: 0,668", _card(at))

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
        self.assertIn("Las firmas coinciden", _card(at))

    def test_low_similarity_is_forged(self):
        at = _run(_app(0.55))
        self.assertIn("Las firmas no coinciden", _card(at))

    def test_card_shows_similarity_and_distance(self):
        card = _card(_run(_app(0.80)))
        self.assertIn("Índice de similitud", card)
        self.assertIn("0,800", card)
        self.assertIn("Distancia: 0,400", card)
        self.assertNotIn("Puntaje normalizado", card)

    def test_reference_failure_falls_back_to_binary(self):
        at = _run(_app(0.70), ref=None)
        self.assertIn("Las firmas coinciden", _card(at))  # 0.70 >= 0.668 en binario
        self.assertTrue(any("no disponible" in c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
