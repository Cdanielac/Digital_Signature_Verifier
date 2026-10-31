import inspect
import unittest

from app.routes import verification as verification_route
from app.services.reference_service import load_reference_scores
from app.services.verification_service import DEFAULT_THRESHOLD


class DefaultThresholdTest(unittest.TestCase):
    def test_threshold_is_snorm_default_from_reference(self):
        # Única fuente de verdad: el JSON generado por Model/build_snorm_assets.py
        # (media de los umbrales EER de S-norm de los 5 folds del Exp 9a).
        self.assertEqual(DEFAULT_THRESHOLD, load_reference_scores()["threshold_default"])

    def test_route_uses_service_default(self):
        default = inspect.signature(verification_route.verify).parameters["threshold"].default
        self.assertEqual(default, DEFAULT_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
