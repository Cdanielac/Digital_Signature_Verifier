import unittest

import numpy as np
from PIL import Image

from components.overlay import COLOR_FIRMA_1, COLOR_FIRMA_2, build_overlay


def synthetic(stroke_box):
    """Gris 'L' 60x40 con fondo blanco y un trazo negro rectangular."""
    arr = np.full((40, 60), 255, dtype=np.uint8)
    x0, y0, x1, y1 = stroke_box
    arr[y0:y1, x0:x1] = 0
    return Image.fromarray(arr)


def lum(rgb):
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


class OverlayTest(unittest.TestCase):
    def setUp(self):
        self.a = synthetic((5, 5, 25, 15))     # trazo 1
        self.b = synthetic((15, 5, 35, 15))    # trazo 2 (solapa en x 15..25)
        self.out = build_overlay(self.a, self.b)

    def test_shape_and_mode(self):
        self.assertEqual(self.out.mode, "RGB")
        self.assertEqual(self.out.size, self.a.size)

    def test_background_is_white(self):
        self.assertEqual(self.out.getpixel((50, 35)), (255, 255, 255))

    def test_exclusive_strokes_use_their_colors(self):
        self.assertEqual(self.out.getpixel((8, 10)), COLOR_FIRMA_1)
        self.assertEqual(self.out.getpixel((30, 10)), COLOR_FIRMA_2)

    def test_overlap_is_darker_than_both(self):
        overlap = self.out.getpixel((20, 10))
        self.assertLess(lum(overlap), lum(COLOR_FIRMA_1))
        self.assertLess(lum(overlap), lum(COLOR_FIRMA_2))

    def test_different_sizes_are_aligned(self):
        small = self.b.resize((30, 20))
        out = build_overlay(self.a, small)
        self.assertEqual(out.size, self.a.size)

    def test_colors_are_distinct_blue_and_orange(self):
        r1, _, b1 = COLOR_FIRMA_1
        r2, _, b2 = COLOR_FIRMA_2
        self.assertGreater(b1, r1)  # azul
        self.assertGreater(r2, b2)  # naranja


class LegendColorsTest(unittest.TestCase):
    def test_hex_color(self):
        from components.overlay import hex_color

        self.assertEqual(hex_color((42, 120, 214)), "#2A78D6")

    def test_coincidence_color_is_the_overlay_of_both_full_strokes(self):
        from components.overlay import COLOR_COINCIDENCIA

        full = synthetic((0, 0, 60, 40))
        px = build_overlay(full, full).getpixel((5, 5))
        self.assertEqual(COLOR_COINCIDENCIA, px)


if __name__ == "__main__":
    unittest.main()
