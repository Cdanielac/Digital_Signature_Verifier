"""Superposición de dos firmas normalizadas en dos colores (función pura, sin Streamlit).

Los trazos de la firma 1 salen en azul y los de la firma 2 en naranja (par seguro para
daltonismo, mismos tonos que los gráficos); donde coinciden el color se oscurece porque
se combinan por multiplicación sobre fondo blanco.
"""

import numpy as np
from PIL import Image

COLOR_FIRMA_1 = (42, 120, 214)   # azul
COLOR_FIRMA_2 = (235, 104, 52)   # naranja

# Color donde coinciden dos trazos plenos: el producto de ambos colores (mezcla multiplicativa).
COLOR_COINCIDENCIA = tuple(round(a * b / 255) for a, b in zip(COLOR_FIRMA_1, COLOR_FIRMA_2))


def hex_color(rgb) -> str:
    """'#RRGGBB' de una tupla RGB (para las leyendas HTML, que usan los colores reales)."""
    return "#{:02X}{:02X}{:02X}".format(*rgb)


LEYENDA = (
    "Azul: firma 1 · Naranja: firma 2 · Oscuro: zonas donde ambos trazos coinciden. "
    "Fondo blanco."
)


def _tinta(img: Image.Image, size) -> np.ndarray:
    """Intensidad de tinta 0..1 (1 = trazo negro) de una imagen en escala de grises."""
    gris = img.convert("L")
    if gris.size != size:
        gris = gris.resize(size, Image.LANCZOS)
    return 1.0 - np.asarray(gris, dtype=np.float32) / 255.0


def build_overlay(img1: Image.Image, img2: Image.Image,
                  color1=COLOR_FIRMA_1, color2=COLOR_FIRMA_2) -> Image.Image:
    """Devuelve una imagen RGB con ambos trazos superpuestos (mezcla multiplicativa)."""
    tinta1 = _tinta(img1, img1.size)[..., None]
    tinta2 = _tinta(img2, img1.size)[..., None]
    c1 = 1.0 - np.array(color1, dtype=np.float32) / 255.0
    c2 = 1.0 - np.array(color2, dtype=np.float32) / 255.0
    salida = 255.0 * (1.0 - tinta1 * c1) * (1.0 - tinta2 * c2)
    return Image.fromarray(np.rint(salida).clip(0, 255).astype(np.uint8))
