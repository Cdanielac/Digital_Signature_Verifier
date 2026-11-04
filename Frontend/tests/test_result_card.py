"""Tarjeta de resultado y vista previa de carga: constructores HTML puros."""

import base64
import io
import unittest

from PIL import Image

from components.result_card import result_card_html
from components.upload_preview import file_name_html, preview_html


def _png(size=(30, 20)):
    buf = io.BytesIO()
    Image.new("L", size, 255).save(buf, format="PNG")
    return buf.getvalue()


class ResultCardTest(unittest.TestCase):
    def test_genuine_variant(self):
        html = result_card_html("genuina", 0.87, 0.26, 0.668, None)
        self.assertIn("Las firmas coinciden", html)
        self.assertIn("#0B7468", html)
        self.assertIn("#E3F5F2", html)
        self.assertIn("#0E8C7F", html)
        self.assertIn('role="status"', html)
        self.assertIn("RESULTADO", html)

    def test_forged_variant(self):
        html = result_card_html("falsificada", 0.55, 0.9, 0.668, None)
        self.assertIn("Las firmas no coinciden", html)
        self.assertIn("#FDECEA", html)
        self.assertIn("#C2410C", html)

    def test_doubtful_variant_has_note_and_zone(self):
        html = result_card_html("dudosa", 0.70, 0.6, 0.668, (0.628, 0.713))
        self.assertIn("Requiere revisión pericial", html)
        self.assertIn("#8A5300", html)
        self.assertIn("#FFF4DB", html)
        self.assertIn("el sistema no decide con la tolerancia elegida", html)
        self.assertIn("Zona de duda: [0,628; 0,713)", html)
        self.assertNotIn("Umbral aplicado", html)

    def test_icons_differ_between_variants(self):
        icons = {v: result_card_html(v, 0.5, 0.5, 0.668, None) for v in ("genuina", "dudosa", "falsificada")}
        paths = {v: h.split("<svg", 1)[1].split("</svg>")[0] for v, h in icons.items()}
        self.assertEqual(len(set(paths.values())), 3)

    def test_threshold_metadata_without_zone(self):
        html = result_card_html("genuina", 0.87, 0.26, 0.668, None)
        self.assertIn("Umbral aplicado: 0,668", html)
        self.assertIn("Distancia: 0,260", html)
        self.assertIn("Modelo: Exp 8", html)
        self.assertIn("0,870", html)
        self.assertNotIn("Zona de duda", html)

    def test_bar_width_is_clamped(self):
        self.assertIn("width:100.0%", result_card_html("genuina", 1.7, 0.0, 0.668, None))
        self.assertIn("width:0.0%", result_card_html("falsificada", -0.2, 2.0, 0.668, None))

    def test_invalid_verdict_raises(self):
        with self.assertRaises(ValueError):
            result_card_html("<script>", 0.5, 0.5, 0.668, None)


class UploadPreviewTest(unittest.TestCase):
    def test_file_name_is_escaped(self):
        html = file_name_html('<img src=x onerror=alert(1)>.png')
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img", html)

    def test_preview_embeds_png_data_uri(self):
        html = preview_html(_png())
        self.assertIn("data:image/png;base64,", html)
        self.assertIn("height:200px", html)
        self.assertIn("object-fit:contain", html)

    def test_unreadable_image_returns_none(self):
        self.assertIsNone(preview_html(b"not an image"))
        self.assertIsNone(preview_html(b""))


if __name__ == "__main__":
    unittest.main()
