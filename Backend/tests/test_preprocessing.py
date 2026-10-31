import base64
import io
import unittest

import numpy as np
from PIL import Image, ImageDraw

from app.services.preprocessing import OUT_H, OUT_W, normalize_signature


def make_photo(ink=(40, 40, 160), background=(150, 145, 140), size=(1600, 1000)):
    """Synthetic 'photo': colored stroke on a gray, off-center background."""
    img = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(img)
    draw.line([(900, 700), (1050, 400), (1200, 650), (1400, 450)], fill=ink, width=12)
    return img


class NormalizeSignatureTest(unittest.TestCase):
    def test_output_matches_training_format(self):
        out = normalize_signature(make_photo())
        self.assertEqual(out.mode, "L")
        self.assertEqual(out.size, (OUT_W, OUT_H))
        self.assertEqual((OUT_W, OUT_H), (300, 200))

    def test_background_becomes_white_and_stroke_dark(self):
        a = np.asarray(normalize_signature(make_photo()))
        self.assertGreater((a > 240).mean(), 0.7)
        self.assertLess(a.min(), 50)

    def test_stroke_is_cropped_and_fills_the_canvas(self):
        a = np.asarray(normalize_signature(make_photo()))
        ys, xs = np.where(a < 128)
        fills_width = xs.max() - xs.min() >= OUT_W * 0.9
        fills_height = ys.max() - ys.min() >= OUT_H * 0.9
        self.assertTrue(fills_width or fills_height)

    def test_ink_color_does_not_change_the_result(self):
        blue = np.asarray(normalize_signature(make_photo(ink=(40, 40, 160)))).astype(int)
        black = np.asarray(normalize_signature(make_photo(ink=(30, 30, 30)))).astype(int)
        self.assertLess(np.abs(blue - black).mean(), 5)

    def test_lighting_gradient_is_not_mistaken_for_ink(self):
        photo = np.asarray(make_photo(background=(200, 200, 200))).astype(float)
        shadow = np.linspace(1.0, 0.45, photo.shape[1])[None, :, None]
        shaded = Image.fromarray((photo * shadow).astype(np.uint8))
        a = np.asarray(normalize_signature(shaded))
        self.assertGreater((a > 240).mean(), 0.7)

    def test_blank_image_returns_white_canvas(self):
        out = normalize_signature(Image.new("RGB", (800, 600), (200, 200, 200)))
        self.assertEqual(np.asarray(out).min(), 255)


class VerifySignaturesTest(unittest.TestCase):
    def test_returns_normalized_images_as_png_base64(self):
        from app.services.verification_service import verify_signatures

        buf = io.BytesIO()
        make_photo().save(buf, "JPEG")
        result = verify_signatures(buf.getvalue(), buf.getvalue())

        self.assertAlmostEqual(result["similitud"], 1.0, places=3)
        for key in ("imagen_normalizada_1", "imagen_normalizada_2"):
            img = Image.open(io.BytesIO(base64.b64decode(result[key])))
            self.assertEqual(img.format, "PNG")
            self.assertEqual(img.size, (OUT_W, OUT_H))


if __name__ == "__main__":
    unittest.main()
