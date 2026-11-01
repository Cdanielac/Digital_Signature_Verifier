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


def _last(puntaje):
    return {
        "result": {
            "puntaje": puntaje, "similitud": 0.7072, "distancia": 0.5857,
            "threshold_aplicado": 2.11, "es_genuina": puntaje >= 2.11,
            "imagen_normalizada_1": PNG_B64, "imagen_normalizada_2": PNG_B64,
        },
        "name1": "genuina_01.jpeg", "name2": "falsa_03.jpeg", "bytes1": PNG, "bytes2": PNG,
    }


def _app(puntaje):
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.session_state["token"] = "t"
    at.session_state["last_result"] = _last(puntaje)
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
        at = _run(_app(2.2005))
        self.assertEqual(len(at.warning), 1)
        self.assertIn("Dudosa", at.warning[0].value)
        self.assertEqual(len(at.success), 0)
        self.assertEqual(len(at.error), 0)

    def test_genuine_with_zone_off(self):
        at = _app(2.2005)
        at.run()  # primera corrida para crear el widget
        at = _run(at)
        at.toggle(key="zona_duda").set_value(False)
        at = _run(at)
        self.assertEqual(len(at.success), 1)
        self.assertIn("genuina", at.success[0].value)
        self.assertEqual(len(at.warning), 0)

    def test_high_score_is_genuine(self):
        at = _run(_app(3.5))
        self.assertEqual(len(at.success), 1)
        self.assertIn("genuina", at.success[0].value)

    def test_low_score_is_forged(self):
        at = _run(_app(1.0))
        self.assertEqual(len(at.error), 1)
        self.assertIn("falsificada", at.error[0].value)

    def test_reference_failure_falls_back_to_binary(self):
        at = _run(_app(2.2005), ref=None)
        self.assertEqual(len(at.warning), 0)
        self.assertEqual(len(at.success), 1)  # 2.2005 >= 2.11 en binario
        self.assertTrue(any("no disponible" in c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
