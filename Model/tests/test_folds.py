import os
import tempfile
import unittest

from Model.src.folds import fold_splits, listar_personas

# Personas de test por fold del Exp 8 original (EXPERIMENTS.md, carpetas sin ceros).
FOLDS_ORIGINALES = [
    {1, 2, 8, 17, 24},
    {7, 10, 14, 18, 21},
    {11, 12, 13, 20, 23},
    {3, 5, 6, 9, 25},
    {4, 15, 16, 19, 22},
]


def _crear_dataset(base, con_ceros):
    for i in range(1, 26):
        os.makedirs(os.path.join(base, f"persona{i:02d}" if con_ceros else f"persona{i}"))
    os.makedirs(os.path.join(base, "otra_carpeta"))
    open(os.path.join(base, "persona_notas.txt"), "w").close()


def _numeros(personas):
    return {int(p[len("persona"):]) for p in personas}


class FoldSplitsTest(unittest.TestCase):
    def _assert_folds_originales(self, con_ceros):
        with tempfile.TemporaryDirectory() as base:
            _crear_dataset(base, con_ceros)
            splits = fold_splits(base)
            self.assertEqual(len(splits), 5)
            for (train, test), esperado in zip(splits, FOLDS_ORIGINALES):
                self.assertEqual(_numeros(test), esperado)
                self.assertEqual(len(train), 20)
                self.assertFalse(set(train) & set(test))

    def test_folds_sin_ceros_reproducen_exp8(self):
        self._assert_folds_originales(con_ceros=False)

    def test_folds_con_ceros_reproducen_exp8(self):
        self._assert_folds_originales(con_ceros=True)

    def test_devuelve_nombres_reales_de_carpeta(self):
        with tempfile.TemporaryDirectory() as base:
            _crear_dataset(base, con_ceros=True)
            personas = listar_personas(base)
            self.assertEqual(len(personas), 25)
            self.assertTrue(all(os.path.isdir(os.path.join(base, p)) for p in personas))
            self.assertEqual(personas[:3], ["persona01", "persona10", "persona11"])


if __name__ == "__main__":
    unittest.main()
