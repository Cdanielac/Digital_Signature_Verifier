import math
import unittest

import numpy as np
from PIL import Image, ImageDraw

from components.overlay import align_signature

W, H = 300, 200


def _signature(width=W, height=H):
    """Firma sintética asimétrica: trazo ondulado, lazo y rúbrica (no tiene simetrías)."""
    img = Image.new("L", (width, height), 255)
    d = ImageDraw.Draw(img)
    puntos = [(20 + i * 2.6, 95 + 45 * math.sin(i / 8) * math.cos(i / 31)) for i in range(100)]
    d.line(puntos, fill=0, width=5)
    d.ellipse((60, 40, 100, 80), outline=0, width=5)
    d.line([(40, 160), (270, 150)], fill=0, width=4)
    return img


def _fit_like_backend(img):
    """Recorta al trazo y ajusta a 300x200 centrado, como Backend/app/services/preprocessing.py."""
    arr = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(arr < 128)
    recorte = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    escala = min(W / recorte.width, H / recorte.height)
    recorte = recorte.resize((max(1, int(recorte.width * escala)), max(1, int(recorte.height * escala))))
    lienzo = Image.new("L", (W, H), 255)
    lienzo.paste(recorte, ((W - recorte.width) // 2, (H - recorte.height) // 2))
    return lienzo


def _rotated(img, degrees):
    return _fit_like_backend(img.rotate(degrees, resample=Image.BICUBIC, expand=True, fillcolor=255))


def _iou(a, b):
    ma = np.asarray(a.convert("L")) < 128
    mb = np.asarray(b.convert("L")) < 128
    return (ma & mb).sum() / max(1, (ma | mb).sum())


def _dilated_iou(a, b, radius=2):
    """IoU tolerante a 1-2 px de diferencia (los trazos finos casi nunca solapan exacto)."""
    from PIL import ImageFilter

    size = 2 * radius + 1
    return _iou(a.filter(ImageFilter.MinFilter(size)), b.filter(ImageFilter.MinFilter(size)))


class AlignSignatureTest(unittest.TestCase):
    def setUp(self):
        self.reference = _fit_like_backend(_signature())

    def test_rotated_copy_is_realigned(self):
        moving = _rotated(_signature(), 20)
        aligned, info = align_signature(self.reference, moving)
        before = _dilated_iou(self.reference, moving)
        after = _dilated_iou(self.reference, aligned)
        self.assertTrue(info.aligned)
        self.assertGreater(after, 0.6)
        self.assertGreater(after, before + 0.2)

    def test_reports_the_correction_angle(self):
        # Firma 2 girada 20° antihorario: hay que aplicarle unos -20°.
        _, info = align_signature(self.reference, _rotated(_signature(), 20))
        self.assertAlmostEqual(info.angle, -20, delta=4)
        _, info = align_signature(self.reference, _rotated(_signature(), -12))
        self.assertAlmostEqual(info.angle, 12, delta=4)

    def test_smaller_copy_is_scaled_up(self):
        # Una firma girada ocupa un recuadro mayor y el normalizador la achica: la escala lo compensa.
        moving = Image.new("L", (W, H), 255)
        moving.paste(self.reference.resize((210, 140)), (45, 30))
        aligned, info = align_signature(self.reference, moving)
        self.assertAlmostEqual(info.scale, 300 / 210, delta=0.08)
        self.assertGreater(_dilated_iou(self.reference, aligned), 0.6)

    def test_identical_images_need_no_correction(self):
        aligned, info = align_signature(self.reference, self.reference.copy())
        self.assertAlmostEqual(info.angle, 0, delta=1)
        self.assertAlmostEqual(info.scale, 1, delta=0.03)
        self.assertGreater(_iou(self.reference, aligned), 0.9)

    def test_shifted_copy_is_recentered(self):
        moving = Image.new("L", (W, H), 255)
        moving.paste(_signature().resize((200, 133)), (0, 0))
        aligned, _ = align_signature(self.reference, moving)
        self.assertGreater(_dilated_iou(self.reference, aligned), 0.6)

    def test_output_matches_reference_size_and_mode(self):
        aligned, _ = align_signature(self.reference, _rotated(_signature(), 10).resize((150, 100)))
        self.assertEqual(aligned.size, self.reference.size)
        self.assertEqual(aligned.mode, "L")

    def test_blank_image_is_returned_without_alignment(self):
        blank = Image.new("L", (W, H), 255)
        aligned, info = align_signature(self.reference, blank)
        self.assertFalse(info.aligned)
        self.assertEqual(aligned.size, self.reference.size)
        aligned, info = align_signature(blank, self.reference)
        self.assertFalse(info.aligned)


if __name__ == "__main__":
    unittest.main()
