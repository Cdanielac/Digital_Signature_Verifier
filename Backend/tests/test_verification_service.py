import io
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image, ImageDraw

from app.services import verification_service as vs


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


E1, E2 = _unit([1, 0.2, 0]), _unit([0.9, 0.1, 0.3])
SIM = 1.0 - float(np.linalg.norm(E1.astype(np.float32) - E2.astype(np.float32))) / 2.0


def _png_bytes():
    img = Image.new("L", (300, 200), 255)
    ImageDraw.Draw(img).line([(20, 100), (280, 60)], fill=0, width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeModel:
    def eval(self):
        return self

    def __call__(self, x1, x2):
        return (
            torch.tensor([E1], dtype=torch.float32),
            torch.tensor([E2], dtype=torch.float32),
        )


class VerifySignaturesTest(unittest.TestCase):
    def _run(self, **kwargs):
        png = _png_bytes()
        with mock.patch.object(vs, "model", FakeModel()):
            return vs.verify_signatures(png, png, **kwargs)

    def test_returns_raw_similarity_fields(self):
        res = self._run(threshold=0.5)
        self.assertAlmostEqual(res["similitud"], SIM, places=3)
        self.assertAlmostEqual(res["distancia"], 2 * (1 - SIM), places=3)
        self.assertEqual(res["threshold_aplicado"], 0.5)
        self.assertNotIn("puntaje", res)
        self.assertIn("imagen_normalizada_1", res)
        self.assertIn("imagen_normalizada_2", res)

    def test_decision_uses_similarity_threshold(self):
        above = self._run(threshold=SIM + 0.01)
        below = self._run(threshold=SIM - 0.01)
        self.assertFalse(above["es_genuina"])
        self.assertTrue(below["es_genuina"])

    def test_equal_to_threshold_is_genuine(self):
        res = self._run(threshold=round(SIM, 4) - 1e-6)
        self.assertTrue(res["es_genuina"])

    def test_default_threshold_is_exp8(self):
        self.assertEqual(vs.DEFAULT_THRESHOLD, 0.668)

    def test_returns_three_way_verdict_and_zone(self):
        res = self._run()
        self.assertIn(res["veredicto"], ("genuina", "dudosa", "falsificada"))
        self.assertEqual(res["tolerancia"], 0.10)
        lo, hi = res["zona_duda"]
        self.assertAlmostEqual(lo, 0.63, places=2)
        self.assertAlmostEqual(hi, 0.71, places=2)

    def test_es_genuina_stays_binary_at_threshold(self):
        res = self._run(threshold=0.5, tolerancia=0.2)
        self.assertEqual(res["es_genuina"], bool(res["similitud"] >= 0.5))
        self.assertEqual(res["tolerancia"], 0.2)

    def test_missing_model_raises_clear_error(self):
        png = _png_bytes()
        with mock.patch.object(vs, "model", None):
            with self.assertRaises(RuntimeError) as ctx:
                vs.verify_signatures(png, png)
        self.assertIn("siamese_resnet_final.pth", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
