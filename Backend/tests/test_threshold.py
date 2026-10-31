import inspect
import unittest

from app.routes import verification as verification_route
from app.services.verification_service import DEFAULT_THRESHOLD


class DefaultThresholdTest(unittest.TestCase):
    def test_exp9_threshold(self):
        # Media de los umbrales EER de los 5 folds del Exp 9a (distancia 0.5802).
        self.assertAlmostEqual(DEFAULT_THRESHOLD, 0.710, places=3)

    def test_route_uses_service_default(self):
        default = inspect.signature(verification_route.verify).parameters["threshold"].default
        self.assertEqual(default, DEFAULT_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
