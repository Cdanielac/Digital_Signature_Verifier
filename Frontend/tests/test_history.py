import unittest
from datetime import datetime

from components.history import (
    history_counts,
    history_empty_html,
    history_header_html,
    history_entry,
    history_table_html,
)

RESULT = {
    "similitud": 0.7123,
    "distancia": 0.5754,
    "threshold_aplicado": 0.668,
    "es_genuina": True,
}


class HistoryEntryTest(unittest.TestCase):
    def test_entry_fields(self):
        entry = history_entry(RESULT, "a.jpg", "b.jpg", datetime(2026, 10, 31, 14, 5, 9))
        self.assertEqual(entry["Hora"], "14:05:09")
        self.assertEqual(entry["Firma 1"], "a.jpg")
        self.assertEqual(entry["Firma 2"], "b.jpg")
        self.assertNotIn("Puntaje", entry)
        self.assertEqual(entry["Similitud"], 0.7123)
        self.assertEqual(entry["Distancia"], 0.5754)
        self.assertEqual(entry["Umbral"], 0.668)
        self.assertEqual(entry["Veredicto"], "Genuina")

    def test_columns_in_order(self):
        cols = list(history_entry(RESULT, "a", "b", datetime(2026, 1, 1)))
        self.assertEqual(
            cols,
            ["Hora", "Firma 1", "Firma 2", "Similitud", "Distancia", "Umbral", "Tolerancia", "Veredicto"],
        )

    def test_forged_verdict(self):
        res = dict(RESULT, similitud=0.5, es_genuina=False)
        entry = history_entry(res, "a", "b", datetime(2026, 1, 1))
        self.assertEqual(entry["Veredicto"], "Falsificada")

    def test_three_way_verdict_and_tolerance(self):
        entry = history_entry(RESULT, "a", "b", datetime(2026, 1, 1), veredicto="dudosa", tolerancia=0.10)
        self.assertEqual(entry["Veredicto"], "Dudosa")
        self.assertEqual(entry["Tolerancia"], "10 %")

    def test_binary_mode_has_no_tolerance(self):
        entry = history_entry(RESULT, "a", "b", datetime(2026, 1, 1))
        self.assertEqual(entry["Tolerancia"], "—")

    def test_tolerance_column_after_threshold(self):
        cols = list(history_entry(RESULT, "a", "b", datetime(2026, 1, 1)))
        self.assertEqual(cols.index("Tolerancia"), cols.index("Umbral") + 1)

    def test_entry_holds_no_image_data(self):
        res = dict(RESULT, imagen_normalizada_1="AAAA", imagen_normalizada_2="BBBB")
        entry = history_entry(res, "a", "b", datetime(2026, 1, 1))
        self.assertFalse(any("imagen" in k.lower() for k in entry))


def _fila(veredicto, nombre1="a.png", nombre2="b.jpg", tol="10 %"):
    return {
        "Hora": "10:42:15", "Firma 1": nombre1, "Firma 2": nombre2, "Similitud": 0.6941,
        "Distancia": 0.6118, "Umbral": 0.668, "Tolerancia": tol, "Veredicto": veredicto,
    }


ENTRADAS = [_fila("Dudosa"), _fila("Genuina"), _fila("Genuina"), _fila("Falsificada")]


class HistoryViewTest(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(history_counts(ENTRADAS), (2, 1, 1))
        self.assertEqual(history_counts([]), (0, 0, 0))

    def test_header_has_title_subtitle_and_pills(self):
        html = history_header_html((2, 1, 1))
        self.assertIn("Verificaciones de esta sesión", html)
        self.assertIn("Más reciente primero. No se guardan imágenes, solo métricas. Se borra al cerrar la sesión.", html)
        self.assertIn("2 coinciden", html)
        self.assertIn("1 dudosa<", html)
        self.assertIn("1 no coincide<", html)

    def test_pills_pluralize(self):
        uno = history_header_html((1, 1, 1))
        self.assertIn("1 coincide<", uno)
        self.assertIn("1 dudosa<", uno)
        self.assertIn("1 no coincide<", uno)
        varios = history_header_html((2, 0, 3))
        self.assertIn("2 coinciden<", varios)
        self.assertIn("0 dudosas<", varios)
        self.assertIn("3 no coinciden<", varios)

    def test_table_columns_and_badges(self):
        html = history_table_html(ENTRADAS)
        for col in ("Hora", "Firma 1", "Firma 2", "Similitud", "Distancia", "Umbral", "Tolerancia", "Veredicto"):
            self.assertIn(f">{col}</th>", html)
        for badge, tint in (("Coinciden", "#E3F5F2"), ("Dudosa", "#FFF4DB"), ("No coinciden", "#FDECEA")):
            self.assertIn(badge, html)
            self.assertIn(tint, html)
        self.assertEqual(html.count("<tr"), 1 + len(ENTRADAS))

    def test_numbers_use_decimal_comma(self):
        html = history_table_html([_fila("Genuina")])
        self.assertIn("0,694", html)
        self.assertIn("0,612", html)
        self.assertIn("0,668", html)
        self.assertNotIn("0.694", html)

    def test_file_names_and_cells_are_escaped(self):
        html = history_table_html([_fila("Genuina", nombre1="<img src=x onerror=a()>.png", nombre2='"><script>1</script>')])
        self.assertNotIn("<img", html)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;img src=x", html)

    def test_empty_state(self):
        html = history_empty_html()
        self.assertIn("Todavía no hay verificaciones en esta sesión", html)
        self.assertIn("Cada vez que verifiques un par de firmas, el resultado va a aparecer acá.", html)
        self.assertIn("<svg", html)
        self.assertNotIn("Ver ejemplo", html)


if __name__ == "__main__":
    unittest.main()
