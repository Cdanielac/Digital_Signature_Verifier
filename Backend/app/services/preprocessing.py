"""Normalización de firmas previa a la inferencia.

El modelo se entrenó con `Model/firmas_normalizadas`, generadas con el notebook de Colab
`Model/Copia_de_Normalizador_de_imagenes.ipynb` (celda 4): escala de grises, binarización
de Otsu, filtro de contornos pequeños, recorte al trazo y ajuste a 300x200 centrado sobre
fondo blanco. Este módulo replica ese pipeline para que las fotos que carga el usuario
lleguen al modelo en el mismo formato que el dataset de entrenamiento.

Única diferencia con el notebook: antes de binarizar se corrige la iluminación despareja
(sombras o degradados de fotos de celular), que de otro modo Otsu confunde con tinta.
En imágenes bien iluminadas, como las del dataset, la corrección casi no altera el resultado.

Validado con los 5 modelos de fold del Exp 8, fuera de fold y con los mismos 2400 pares
de `Model/build_reference_scores.py` (2026-11-06): sobre las fotos crudas, AUC 0.837
(0.787 solo con falsificaciones hábiles) frente a 0.847 (0.799) con las imágenes
normalizadas originales; umbral EER en similitud 0.663. Un filtro de manchas relativo al
área de tinta no mejoró estas cifras, por eso se mantiene el filtro del notebook.
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

OUT_W, OUT_H = 300, 200
MIN_CONTOUR_AREA = 10  # mismo valor que el notebook original
BACKGROUND_WIDTH = 400  # resolución a la que se estima el fondo (más rápido en fotos grandes)


def normalize_signature(img: Image.Image) -> Image.Image:
    gray = np.asarray(ImageOps.exif_transpose(img).convert("L"))
    gray = _flatten_lighting(gray)

    _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cropped = _clean_margin(binarized)

    canvas = np.full((OUT_H, OUT_W), 255, dtype=np.uint8)
    if cropped is None:
        return Image.fromarray(canvas)

    # Ajuste a 300x200 manteniendo la proporción y centrado, como en el notebook.
    h, w = cropped.shape
    scale = min(OUT_W / w, OUT_H / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x_off, y_off = (OUT_W - new_w) // 2, (OUT_H - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = 255 - resized
    return Image.fromarray(canvas)


def _flatten_lighting(gray: np.ndarray) -> np.ndarray:
    """Divide por una estimación difuminada del fondo para eliminar sombras y degradados."""
    h, w = gray.shape
    small_h = max(1, int(BACKGROUND_WIDTH * h / w))
    small = cv2.resize(gray, (BACKGROUND_WIDTH, small_h), interpolation=cv2.INTER_AREA)
    background = cv2.GaussianBlur(small, (0, 0), sigmaX=BACKGROUND_WIDTH / 30)
    background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, background, scale=255)


def _clean_margin(binary: np.ndarray):
    """Descarta contornos pequeños (ruido) y recorta al rectángulo que contiene la firma."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]
    if not valid:
        return None
    mask = np.zeros_like(binary)
    cv2.drawContours(mask, valid, -1, color=255, thickness=cv2.FILLED)
    cleaned = cv2.bitwise_and(binary, mask)
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(cleaned))
    return cleaned[y:y + h, x:x + w]
