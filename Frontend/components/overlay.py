"""Superposición de dos firmas normalizadas en dos colores (función pura, sin Streamlit).

Los trazos de la firma 1 salen en azul y los de la firma 2 en naranja (par seguro para
daltonismo, mismos tonos que los gráficos); donde coinciden el color se oscurece porque
se combinan por multiplicación sobre fondo blanco.
"""

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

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


# Alineación solo para la superposición: el modelo compara las imágenes sin alinear.
MIN_INK = 30.0            # tinta total mínima (en píxeles plenos) para estimar la pose
SCALE_LIMITS = (0.5, 2.0)
COARSE_ANGLES = range(-45, 46, 3)
SEARCH_FACTOR = 2         # la búsqueda del ángulo se hace a media resolución (más rápido)
BLUR_RADIUS = 2           # difumina los trazos para que la búsqueda tolere diferencias finas


@dataclass(frozen=True)
class Alignment:
    """Corrección aplicada a la firma 2: ángulo en grados (positivo = antihorario) y escala."""
    aligned: bool
    angle: float = 0.0
    scale: float = 1.0


def _pose(tinta: np.ndarray):
    """Centro de masa de la tinta, su dispersión (traza de la covarianza) y su eje principal."""
    total = float(tinta.sum())
    if total < MIN_INK:
        return None
    ys, xs = np.indices(tinta.shape)
    cx, cy = (tinta * xs).sum() / total, (tinta * ys).sum() / total
    dx, dy = xs - cx, ys - cy
    mu20, mu02 = (tinta * dx * dx).sum() / total, (tinta * dy * dy).sum() / total
    mu11 = (tinta * dx * dy).sum() / total
    eje = math.degrees(0.5 * math.atan2(2 * mu11, mu20 - mu02))
    return (cx, cy), mu20 + mu02, eje


def _warp(img: Image.Image, angle: float, scale: float, origen, destino, size) -> Image.Image:
    """Gira `angle` grados (antihorario) y escala la imagen alrededor de `origen`, que queda en `destino`."""
    rad = math.radians(angle)
    a, b = math.cos(rad) / scale, -math.sin(rad) / scale
    d, e = math.sin(rad) / scale, math.cos(rad) / scale
    # PIL pide la transformación inversa: para cada píxel de salida, de dónde leer en la entrada.
    c = origen[0] - a * destino[0] - b * destino[1]
    f = origen[1] - d * destino[0] - e * destino[1]
    return img.transform(size, Image.AFFINE, (a, b, c, d, e, f), resample=Image.BILINEAR, fillcolor=255)


def _similarity(ref: np.ndarray, otra: np.ndarray) -> float:
    norma = math.sqrt(float((ref * ref).sum()) * float((otra * otra).sum()))
    return float((ref * otra).sum()) / norma if norma else 0.0


def align_signature(reference: Image.Image, moving: Image.Image):
    """Gira, escala y desplaza `moving` para que sus trazos queden sobre los de `reference`.

    El centro y la escala salen de los momentos de la tinta; el ángulo, de buscar el giro que
    maximiza el solapamiento de los trazos difuminados. Devuelve (imagen alineada, Alignment).
    Si alguna imagen no tiene tinta suficiente, devuelve `moving` redimensionada y sin alinear.
    """
    size = reference.size
    gris_ref = reference.convert("L")
    gris_mov = moving.convert("L")
    if gris_mov.size != size:
        gris_mov = gris_mov.resize(size, Image.LANCZOS)

    pose_ref, pose_mov = _pose(_tinta(gris_ref, size)), _pose(_tinta(gris_mov, size))
    if pose_ref is None or pose_mov is None:
        return gris_mov, Alignment(aligned=False)

    (c_ref, disp_ref, eje_ref), (c_mov, disp_mov, eje_mov) = pose_ref, pose_mov
    scale = min(max(math.sqrt(disp_ref / disp_mov), SCALE_LIMITS[0]), SCALE_LIMITS[1])

    # Búsqueda a media resolución sobre trazos difuminados.
    k = SEARCH_FACTOR
    chico = (max(1, size[0] // k), max(1, size[1] // k))
    ref_chica = _tinta(gris_ref.resize(chico, Image.LANCZOS).filter(ImageFilter.GaussianBlur(BLUR_RADIUS)), chico)
    mov_chica = gris_mov.resize(chico, Image.LANCZOS).filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    c_ref_k, c_mov_k = (c_ref[0] / k, c_ref[1] / k), (c_mov[0] / k, c_mov[1] / k)

    def puntaje(angulo):
        girada = _warp(mov_chica, angulo, scale, c_mov_k, c_ref_k, chico)
        return _similarity(ref_chica, _tinta(girada, chico))

    # El eje principal sugiere giros fuera del rango grueso (con su ambigüedad de signo y 180°).
    diferencia = (eje_mov - eje_ref + 90) % 180 - 90
    semillas = set(COARSE_ANGLES) | {round(diferencia), -round(diferencia)}
    mejor = max(semillas, key=puntaje)
    fino = [mejor + paso * 0.5 for paso in range(-5, 6)]
    angle = max(fino, key=puntaje)

    alineada = _warp(gris_mov, angle, scale, c_mov, c_ref, size)
    return alineada, Alignment(aligned=True, angle=float(angle), scale=float(scale))


def build_overlay(img1: Image.Image, img2: Image.Image,
                  color1=COLOR_FIRMA_1, color2=COLOR_FIRMA_2) -> Image.Image:
    """Devuelve una imagen RGB con ambos trazos superpuestos (mezcla multiplicativa)."""
    tinta1 = _tinta(img1, img1.size)[..., None]
    tinta2 = _tinta(img2, img1.size)[..., None]
    c1 = 1.0 - np.array(color1, dtype=np.float32) / 255.0
    c2 = 1.0 - np.array(color2, dtype=np.float32) / 255.0
    salida = 255.0 * (1.0 - tinta1 * c1) * (1.0 - tinta2 * c2)
    return Image.fromarray(np.rint(salida).clip(0, 255).astype(np.uint8))
