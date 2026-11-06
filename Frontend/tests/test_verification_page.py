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
        notes = [m.value for m in at.markdown if 'role="note"' in m.value]
        self.assertTrue(any("Zona de duda no disponible" in n for n in notes))


def _html(at):
    return " ".join(m.value for m in at.markdown)


class DecisionCardTest(unittest.TestCase):
    def test_zone_description_is_visible_not_a_tooltip(self):
        at = _run(_app(0.70))
        self.assertIn("se marcan como dudosas en lugar de forzar una respuesta", _html(at))
        self.assertNotIn("dudosos", _html(at))
        self.assertFalse(at.toggle(key="zona_duda").proto.help)

    def test_tolerance_helper_visible_with_zone_on(self):
        at = _run(_app(0.70))
        self.assertIn("Menor tolerancia = zona de duda más ancha. Con la zona activa, el umbral no se usa.", _html(at))
        self.assertEqual(at.radio(key="tolerancia_zona").label, "Tolerancia")
        self.assertEqual(len(at.slider), 0)

    def test_slider_helper_shows_real_default_with_zone_off(self):
        at = _app(0.67)
        at.run()
        at = _run(at)
        at.toggle(key="zona_duda").set_value(False)
        at = _run(at)
        self.assertIn("Por defecto 0,668 (punto EER del Exp 8). Más alto → más estricto; más bajo → más permisivo.", _html(at))
        self.assertEqual(len(at.radio), 0)
        self.assertFalse(at.slider[0].proto.help)


class VerifyButtonTest(unittest.TestCase):
    def test_button_always_visible_and_disabled_without_files(self):
        at = _run(_app(0.70))
        boton = [b for b in at.button if b.label == "Verificar firmas"]
        self.assertEqual(len(boton), 1)
        self.assertTrue(boton[0].proto.disabled)
        self.assertEqual(boton[0].proto.type, "primary")
        self.assertIn("Formatos aceptados: PNG o JPG.", [c.value for c in at.caption])

    def test_button_visible_without_any_result(self):
        at = AppTest.from_file(PAGE, default_timeout=30)
        at.session_state["token"] = "t"
        at = _run(at)
        self.assertTrue(any(b.label == "Verificar firmas" for b in at.button))


class SectionsTest(unittest.TestCase):
    def test_section_cards_and_headings(self):
        html = _html(_run(_app(0.70)))
        for titulo in ("Posición del resultado", "Comparación con la validación cruzada",
                       "Imágenes analizadas", "Superposición de las dos firmas"):
            self.assertIn(titulo, html)

    def test_distribution_legend_uses_real_counts(self):
        html = _html(_run(_app(0.70)))
        self.assertIn(f"Genuinas ({len(REF['genuine'])})", html)
        self.assertIn(f"Falsificaciones hábiles ({len(REF['skilled_forgery'])})", html)
        self.assertNotIn("1125", html.replace(str(len(REF["genuine"])), ""))

    def test_image_grid_has_four_captions(self):
        at = _run(_app(0.70))
        captions = [i.proto.imgs[0].caption for i in at.get("imgs")]
        self.assertEqual(
            captions[:4],
            ["Firma 1 — original", "Firma 1 — normalizada", "Firma 2 — original", "Firma 2 — normalizada"],
        )

    def test_overlay_legend_and_api_expander(self):
        at = _run(_app(0.70))
        html = _html(at)
        for texto in ("Firma 1", "Firma 2", "Trazos que coinciden"):
            self.assertIn(texto, html)
        # Las imágenes de prueba están en blanco: no hay trazo para alinear.
        self.assertIn("se muestran sin alinear", html)
        self.assertEqual([e.label for e in at.expander], ["Respuesta completa de la API"])


class SystemMessagesTest(unittest.TestCase):
    def test_api_error_card_escapes_detail(self):
        at = AppTest.from_file(PAGE, default_timeout=30)
        at.session_state["token"] = "t"
        at.session_state["last_error"] = '<img src=x onerror="a()">'
        html = _html(_run(at))
        self.assertIn("No se pudo completar la verificación", html)
        self.assertIn("Detalle: &lt;img src=x", html)
        self.assertNotIn("<img src=x", html)

    def test_threshold_change_note_shows_real_values(self):
        at = _app(0.67)
        at.run()
        at = _run(at)
        at.toggle(key="zona_duda").set_value(False)
        at = _run(at)
        at.slider[0].set_value(0.7)
        at = _run(at)
        notes = [m.value for m in at.markdown if 'role="note"' in m.value]
        self.assertTrue(any("El umbral cambió después de verificar" in n and "0,668" in n and "0,700" in n for n in notes))


def _fila(nombre="a.png", veredicto="Genuina"):
    return {
        "Hora": "10:42:15", "Firma 1": nombre, "Firma 2": "b.png", "Similitud": 0.78,
        "Distancia": 0.44, "Umbral": 0.668, "Tolerancia": "10 %", "Veredicto": veredicto,
    }


class HistoryTabTest(unittest.TestCase):
    def _app_hist(self, filas):
        at = AppTest.from_file(PAGE, default_timeout=30)
        at.session_state["token"] = "t"
        at.session_state["history"] = filas
        return at

    def test_empty_state_with_action_and_no_demo_button(self):
        at = _run(self._app_hist([]))
        html = _html(at)
        self.assertIn("Todavía no hay verificaciones en esta sesión", html)
        labels = [b.label for b in at.button]
        self.assertIn("Ir a verificar", labels)
        self.assertNotIn("Ver ejemplo con datos", labels)
        self.assertNotIn("Borrar historial", labels)

    def test_empty_state_action_goes_to_verification(self):
        at = _run(self._app_hist([]))
        with mock.patch("streamlit.switch_page") as switch,                 mock.patch("components.api_client.get_reference_scores", return_value=REF):
            [b for b in at.button if b.label == "Ir a verificar"][0].click().run()
        switch.assert_called_once_with("pages/verification.py")

    def test_rows_pills_and_escaped_names(self):
        filas = [_fila("<b>x</b>.png", "Dudosa"), _fila("ok.png", "Genuina")]
        at = _run(self._app_hist(filas))
        html = _html(at)
        self.assertIn("1 coincide<", html)
        self.assertIn("1 dudosa<", html)
        self.assertIn("0 no coinciden", html)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;.png", html)
        self.assertNotIn("<b>x</b>", html)
        self.assertEqual(len(at.dataframe), 0)

    def test_newest_row_first(self):
        # La lista guarda el orden de inserción; la tabla muestra la más reciente primero.
        filas = [_fila("vieja.png"), _fila("nueva.png")]
        html = _html(_run(self._app_hist(filas)))
        self.assertLess(html.index("nueva.png"), html.index("vieja.png"))

    def test_clear_history_button(self):
        at = _run(self._app_hist([_fila()]))
        self.assertIn("Borrar historial", [b.label for b in at.button])
        with mock.patch("components.api_client.get_reference_scores", return_value=REF):
            at.button(key="history_clear").click().run()
        self.assertEqual(at.session_state["history"], [])
        self.assertIn("Todavía no hay verificaciones en esta sesión", _html(at))


if __name__ == "__main__":
    unittest.main()
