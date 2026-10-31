import unittest

from PIL import Image

from Model.src.transforms import PadToSquare


class PadToSquareTest(unittest.TestCase):
    def test_imagen_apaisada_queda_cuadrada_y_centrada(self):
        img = Image.new("RGB", (300, 200), (0, 0, 0))
        out = PadToSquare()(img)
        self.assertEqual(out.size, (300, 300))
        # Contenido original centrado: filas 50..249 negras, el resto blanco.
        self.assertEqual(out.getpixel((150, 150)), (0, 0, 0))
        self.assertEqual(out.getpixel((0, 50)), (0, 0, 0))
        self.assertEqual(out.getpixel((299, 249)), (0, 0, 0))
        self.assertEqual(out.getpixel((150, 49)), (255, 255, 255))
        self.assertEqual(out.getpixel((150, 250)), (255, 255, 255))

    def test_imagen_cuadrada_no_cambia(self):
        img = Image.new("RGB", (100, 100), (10, 20, 30))
        out = PadToSquare()(img)
        self.assertEqual(out.size, (100, 100))
        self.assertEqual(out.getpixel((0, 0)), (10, 20, 30))

    def test_imagen_vertical_se_rellena_a_los_lados(self):
        img = Image.new("RGB", (100, 200), (0, 0, 0))
        out = PadToSquare()(img)
        self.assertEqual(out.size, (200, 200))
        self.assertEqual(out.getpixel((10, 100)), (255, 255, 255))
        self.assertEqual(out.getpixel((100, 100)), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
