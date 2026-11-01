import io
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image, ImageDraw

from app.services import verification_service as vs
from app.services.score_normalization import cohort_stats, snorm


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


COHORT = np.stack(
    [_unit(v) for v in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1])]
).astype(np.float32)


def _png_bytes():
    img = Image.new("L", (300, 200), 255)
    ImageDraw.Draw(img).line([(20, 100), (280, 60)], fill=0, width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class ScorePairTest(unittest.TestCase):
    def test_matches_manual_snorm(self):
        e1, e2 = _unit([1, 0.2, 0]), _unit([0.9, 0.1, 0.3])
        dist, sim, puntaje = vs.score_pair(e1, e2, COHORT)
        self.assertAlmostEqual(dist, float(np.linalg.norm(e1 - e2)))
        self.assertAlmostEqual(sim, 1 - dist / 2)
        expected = snorm(sim, cohort_stats(e1, COHORT), cohort_stats(e2, COHORT))
        self.assertAlmostEqual(puntaje, expected)

    def test_symmetric(self):
        e1, e2 = _unit([1, 0.2, 0]), _unit([0.1, 0.9, 0.3])
        self.assertAlmostEqual(
            vs.score_pair(e1, e2, COHORT)[2], vs.score_pair(e2, e1, COHORT)[2]
        )


class FakeModel:
    def eval(self):
        return self

    def __call__(self, x1, x2):
        return (
            torch.tensor([_unit([1, 0.2, 0])], dtype=torch.float32),
            torch.tensor([_unit([0.9, 0.1, 0.3])], dtype=torch.float32),
        )


class VerifySignaturesTest(unittest.TestCase):
    def test_returns_snorm_fields(self):
        png = _png_bytes()
        with mock.patch.object(vs, "model", FakeModel()), mock.patch.object(vs, "cohort", COHORT):
            res = vs.verify_signatures(png, png, threshold=0.5)
        e1 = _unit([1, 0.2, 0]).astype(np.float32)
        e2 = _unit([0.9, 0.1, 0.3]).astype(np.float32)
        _, sim, puntaje = vs.score_pair(e1, e2, COHORT)
        self.assertAlmostEqual(res["puntaje"], puntaje, places=3)
        self.assertAlmostEqual(res["similitud"], sim, places=3)
        self.assertEqual(res["threshold_aplicado"], 0.5)
        self.assertEqual(res["es_genuina"], bool(res["puntaje"] >= 0.5))
        self.assertIn("distancia", res)
        self.assertIn("imagen_normalizada_1", res)

    def test_decision_uses_snorm_threshold(self):
        png = _png_bytes()
        with mock.patch.object(vs, "model", FakeModel()), mock.patch.object(vs, "cohort", COHORT):
            base = vs.verify_signatures(png, png, threshold=0.0)
            above = vs.verify_signatures(png, png, threshold=base["puntaje"] + 0.01)
            below = vs.verify_signatures(png, png, threshold=base["puntaje"] - 0.01)
        self.assertFalse(above["es_genuina"])
        self.assertTrue(below["es_genuina"])

    def test_returns_three_way_verdict_and_zone(self):
        png = _png_bytes()
        with mock.patch.object(vs, "model", FakeModel()), mock.patch.object(vs, "cohort", COHORT):
            res = vs.verify_signatures(png, png)
        self.assertIn(res["veredicto"], ("genuina", "dudosa", "falsificada"))
        self.assertEqual(res["tolerancia"], 0.10)
        lo, hi = res["zona_duda"]
        self.assertEqual((lo, hi), (round(lo, 4), round(hi, 4)))
        self.assertAlmostEqual(lo, 1.53, places=2)
        self.assertAlmostEqual(hi, 2.85, places=2)

    def test_es_genuina_stays_binary_at_threshold(self):
        png = _png_bytes()
        with mock.patch.object(vs, "model", FakeModel()), mock.patch.object(vs, "cohort", COHORT):
            res = vs.verify_signatures(png, png, threshold=0.5, tolerancia=0.2)
        self.assertEqual(res["es_genuina"], bool(res["puntaje"] >= 0.5))
        self.assertEqual(res["tolerancia"], 0.2)

    def test_missing_cohort_raises_clear_error(self):
        png = _png_bytes()
        with mock.patch.object(vs, "model", FakeModel()), mock.patch.object(vs, "cohort", None):
            with self.assertRaises(RuntimeError) as ctx:
                vs.verify_signatures(png, png)
        self.assertIn("Cohorte de normalización no encontrada", str(ctx.exception))
        self.assertIn("build_snorm_assets.py", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
