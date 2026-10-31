import os
import tempfile
import unittest

from PIL import Image

from Model.src.generar_pares import generar_pares


def _crear_dataset(base, n_personas=3, n_genuinas=10, n_falsas=5):
    for i in range(n_personas):
        carpeta = os.path.join(base, f"persona{i+1:02d}")
        os.makedirs(carpeta)
        for j in range(n_genuinas):
            Image.new("L", (30, 20), 255).save(os.path.join(carpeta, f"genuina_{j}.png"))
        for j in range(n_falsas):
            Image.new("L", (30, 20), 255).save(os.path.join(carpeta, f"falsa_{j}.png"))


def _habiles(pares):
    """Pares genuina-falsa (label 0 con una imagen 'falsa')."""
    return [p for p in pares if p[2] == 0 and ("falsa" in os.path.basename(p[0]) or "falsa" in os.path.basename(p[1]))]


class GenerarParesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        _crear_dataset(self.tmp.name)
        self.personas = sorted(os.listdir(self.tmp.name))

    def test_default_limita_a_35_habiles_por_persona(self):
        pares = generar_pares(self.personas[:1], self.tmp.name, modo="train")
        self.assertEqual(len(_habiles(pares)), 35)

    def test_train_all_skilled_usa_todas_las_combinaciones(self):
        pares = generar_pares(self.personas[:1], self.tmp.name, modo="train", all_skilled=True)
        self.assertEqual(len(_habiles(pares)), 50)

    def test_test_siempre_limita_a_35(self):
        pares = generar_pares(self.personas[:1], self.tmp.name, modo="test", all_skilled=True)
        self.assertEqual(len(_habiles(pares)), 35)

    def test_positivos_no_cambian(self):
        pares = generar_pares(self.personas[:1], self.tmp.name, modo="train", all_skilled=True)
        self.assertEqual(len([p for p in pares if p[2] == 1]), 45)


if __name__ == "__main__":
    unittest.main()
