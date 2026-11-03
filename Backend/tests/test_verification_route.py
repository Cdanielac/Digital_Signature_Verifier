import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.dependencies import get_current_user
from app.routes import verification as route


class _Usuario:
    email = "t@t.com"


def _servicio_falso(b1, b2, threshold=0.668, tolerancia=0.10):
    return {"similitud": 0.7, "distancia": 0.6, "threshold_aplicado": threshold, "es_genuina": True,
            "veredicto": "dudosa", "zona_duda": [0.6281, 0.7134], "tolerancia": tolerancia}


class VerificationRouteTest(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(route.router)
        app.dependency_overrides[get_current_user] = lambda: _Usuario()
        self.client = TestClient(app)
        self.files = {"file1": ("a.png", b"x", "image/png"), "file2": ("b.png", b"y", "image/png")}

    def _post(self, **params):
        with mock.patch.object(route, "verify_signatures", side_effect=_servicio_falso) as m:
            resp = self.client.post("/verification/", files=self.files, params=params)
        return resp, m

    def test_default_tolerance_is_10_percent(self):
        resp, m = self._post()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(m.call_args.args[3] if len(m.call_args.args) > 3 else m.call_args.kwargs["tolerancia"], 0.10)
        body = resp.json()
        self.assertEqual(body["veredicto"], "dudosa")
        self.assertEqual(body["zona_duda"], [0.6281, 0.7134])
        self.assertEqual(body["tolerancia"], 0.10)
        self.assertNotIn("puntaje", body)
        self.assertEqual(body["similitud"], 0.7)

    def test_default_threshold_is_exp8(self):
        resp, m = self._post()
        self.assertEqual(resp.json()["threshold_aplicado"], 0.668)

    def test_custom_tolerance_is_forwarded(self):
        resp, _ = self._post(tolerancia=0.2)
        self.assertEqual(resp.json()["tolerancia"], 0.2)

    def test_invalid_tolerance_is_422(self):
        for t in (0, -0.1, 0.5, 0.9):
            resp, m = self._post(tolerancia=t)
            self.assertEqual(resp.status_code, 422, t)
            m.assert_not_called()


if __name__ == "__main__":
    unittest.main()
