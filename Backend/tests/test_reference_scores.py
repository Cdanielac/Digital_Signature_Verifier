import json
import os
import tempfile
import unittest

from app.services import reference_service


def _write_json(data):
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


VALID = {
    "source": "test",
    "model": "Exp 9a fold models (out-of-fold), S-norm",
    "score": "snorm",
    "threshold_default": 2.11,
    "genuine": [3.1, 2.4],
    "skilled_forgery": [0.4, -0.5, 1.6],
}


class LoadReferenceScoresTest(unittest.TestCase):
    def test_loads_valid_file(self):
        path = _write_json(VALID)
        self.addCleanup(os.remove, path)
        data = reference_service.load_reference_scores(path)
        self.assertEqual(data["genuine"], [3.1, 2.4])
        self.assertEqual(data["threshold_default"], 2.11)

    def test_rejects_missing_keys(self):
        path = _write_json({"genuine": [0.9]})
        self.addCleanup(os.remove, path)
        with self.assertRaises(ValueError):
            reference_service.load_reference_scores(path)

    def test_accepts_snorm_scores_outside_unit_interval(self):
        path = _write_json(dict(VALID, genuine=[4.5, -1.2]))
        self.addCleanup(os.remove, path)
        self.assertEqual(reference_service.load_reference_scores(path)["genuine"], [4.5, -1.2])

    def test_rejects_non_numeric_scores(self):
        bad = dict(VALID, genuine=["alto"])
        path = _write_json(bad)
        self.addCleanup(os.remove, path)
        with self.assertRaises(ValueError):
            reference_service.load_reference_scores(path)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            reference_service.load_reference_scores("no_existe.json")

    def test_shipped_file_has_expected_shape(self):
        data = reference_service.load_reference_scores()
        self.assertGreater(len(data["genuine"]), 1000)
        self.assertGreater(len(data["skilled_forgery"]), 500)
        self.assertEqual(data["score"], "snorm")
        self.assertEqual(len(data["genuine_similarity"]), len(data["genuine"]))
        self.assertEqual(len(data["thresholds_per_fold"]), 5)
        mean_g = sum(data["genuine"]) / len(data["genuine"])
        mean_f = sum(data["skilled_forgery"]) / len(data["skilled_forgery"])
        self.assertGreater(mean_g, mean_f)


class ReferenceRouteTest(unittest.TestCase):
    def test_route_returns_reference_scores(self):
        from fastapi.testclient import TestClient

        from app.core.dependencies import get_current_user
        from app.main import app

        app.dependency_overrides[get_current_user] = lambda: object()
        self.addCleanup(app.dependency_overrides.clear)
        # Sin context manager: no dispara el startup (no requiere MongoDB).
        client = TestClient(app)
        resp = client.get("/verification/reference-scores")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("genuine", body)
        self.assertIn("skilled_forgery", body)

    def test_route_requires_auth(self):
        from fastapi.testclient import TestClient

        from app.main import app

        resp = TestClient(app).get("/verification/reference-scores")
        self.assertIn(resp.status_code, (401, 403))


if __name__ == "__main__":
    unittest.main()
