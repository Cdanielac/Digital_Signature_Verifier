import inspect
import unittest

from app.routes import verification as verification_route
from app.services.reference_service import load_reference_scores
from app.services.verification_service import DEFAULT_THRESHOLD


class DefaultThresholdTest(unittest.TestCase):
    def test_threshold_is_exp8_default_from_reference(self):
        # Única fuente de verdad: el JSON generado por Model/build_reference_scores.py
        # (umbral 0.668 de la tesis, Exp 8, en similitud cruda).
        self.assertEqual(DEFAULT_THRESHOLD, load_reference_scores()["threshold_default"])
        self.assertEqual(DEFAULT_THRESHOLD, 0.668)

    def test_route_uses_service_default(self):
        default = inspect.signature(verification_route.verify).parameters["threshold"].default
        self.assertEqual(default, DEFAULT_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
