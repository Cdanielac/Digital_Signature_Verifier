"""Primitivas HTML compartidas: banners, notas, tarjetas de mensaje y pasos (funciones puras)."""

import unittest

from components import ui


class BannerTest(unittest.TestCase):
    def test_error_banner(self):
        html = ui.banner_html("error", "Credenciales inválidas. Revisá el email y la contraseña.")
        self.assertIn('role="alert"', html)
        self.assertIn("#FDECEA", html)
        self.assertIn("Credenciales inválidas. Revisá el email y la contraseña.", html)

    def test_success_banner(self):
        html = ui.banner_html("success", "Usuario registrado. Ya podés ingresar.")
        self.assertIn('role="status"', html)
        self.assertIn("#E3F5F2", html)

    def test_text_is_escaped(self):
        html = ui.banner_html("error", "<script>alert(1)</script>")
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            ui.banner_html("otro", "x")


class NoteTest(unittest.TestCase):
    def test_warning_and_info_notes(self):
        warn = ui.note_html("warning", "Zona de duda no disponible", "texto")
        self.assertIn('role="note"', warn)
        self.assertIn("#FFF4DB", warn)
        self.assertIn("Zona de duda no disponible", warn)
        info = ui.note_html("info", "El umbral cambió después de verificar", "texto")
        self.assertIn("#EEF3FB", info)

    def test_note_escapes_body(self):
        self.assertIn("&lt;b&gt;", ui.note_html("info", "t", "<b>x</b>"))


class MessageCardTest(unittest.TestCase):
    def test_login_required_card(self):
        html = ui.message_card_html(
            "login", "Necesitás iniciar sesión",
            "Para verificar firmas primero tenés que ingresar con tu cuenta.",
        )
        self.assertIn("Necesitás iniciar sesión", html)
        self.assertIn("Para verificar firmas primero", html)
        self.assertNotIn("Detalle:", html)

    def test_error_card_escapes_detail(self):
        html = ui.message_card_html(
            "error", "No se pudo completar la verificación", "texto", detail='<img src=x onerror="a()">'
        )
        self.assertIn("Detalle:", html)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img", html)


class StepsTest(unittest.TestCase):
    def test_three_numbered_steps(self):
        html = ui.steps_html()
        for text in ("Cargá dos firmas", "La red siamesa las compara", "Recibís un veredicto"):
            self.assertIn(text, html)
        self.assertIn("<ol", html)


class SectionHelpersTest(unittest.TestCase):
    def test_section_title(self):
        self.assertIn("Posición del resultado", ui.section_title_html("Posición del resultado"))

    def test_distribution_header_uses_given_counts(self):
        html = ui.distribution_header_html(7, 3)
        self.assertIn("Genuinas (7)", html)
        self.assertIn("Falsificaciones hábiles (3)", html)
        self.assertIn("Comparación con la validación cruzada", html)
        self.assertNotIn("1125", html)

    def test_overlay_text_uses_real_overlay_colors(self):
        from components import overlay

        html = ui.overlay_text_html()
        self.assertIn(overlay.hex_color(overlay.COLOR_FIRMA_1), html)
        self.assertIn(overlay.hex_color(overlay.COLOR_FIRMA_2), html)
        self.assertIn(overlay.hex_color(overlay.COLOR_COINCIDENCIA), html)
        for texto in ("Firma 1", "Firma 2", "Trazos que coinciden", "Superposición de las dos firmas"):
            self.assertIn(texto, html)


class OverlayAlignmentTextTest(unittest.TestCase):
    def test_describes_the_applied_correction(self):
        from components.overlay import Alignment

        html = ui.overlay_text_html(Alignment(aligned=True, angle=-20.0, scale=1.2))
        self.assertIn("20,0° en sentido horario", html)
        self.assertIn("×1,20", html)
        self.assertIn("el modelo compara las imágenes sin alinear", html)

    def test_counterclockwise_correction(self):
        from components.overlay import Alignment

        html = ui.overlay_text_html(Alignment(aligned=True, angle=7.5, scale=1.0))
        self.assertIn("7,5° en sentido antihorario", html)

    def test_negligible_rotation_is_not_described_as_a_turn(self):
        from components.overlay import Alignment

        html = ui.overlay_text_html(Alignment(aligned=True, angle=0.0, scale=1.05))
        self.assertIn("no necesitó giro", html)
        self.assertNotIn("sentido", html)

    def test_reports_when_alignment_was_not_possible(self):
        from components.overlay import Alignment

        html = ui.overlay_text_html(Alignment(aligned=False))
        self.assertIn("se muestran sin alinear", html)


class ScopedCssTest(unittest.TestCase):
    def test_css_targets_the_keys_used_by_the_pages(self):
        from components import branding

        for clave in ("auth_card", "session_header", "logout_btn", "login_required",
                      "decision_card", "tolerancia_zona", "api_card", "card_", "history_clear", "history_go"):
            self.assertIn(f"st-key-{clave}", branding._CSS)


if __name__ == "__main__":
    unittest.main()
