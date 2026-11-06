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
INK_LEVEL = 0.1           # tinta mínima de un píxel para contar como trazo al medir el recuadro
CANVAS_MARGIN = 8         # margen (px) cuando el lienzo de la superposición tiene que agrandarse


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


def _estimate(reference: Image.Image, moving: Image.Image):
    """Pose de ambas firmas y corrección (ángulo, escala) para llevar `moving` sobre `reference`.

    El centro y la escala salen de los momentos de la tinta; el ángulo, de buscar el giro que
    maximiza el solapamiento de los trazos difuminados. Devuelve None si falta tinta.
    """
    size = reference.size
    gris_ref = reference.convert("L")
    gris_mov = moving.convert("L")
    if gris_mov.size != size:
        gris_mov = gris_mov.resize(size, Image.LANCZOS)

    pose_ref, pose_mov = _pose(_tinta(gris_ref, size)), _pose(_tinta(gris_mov, size))
    if pose_ref is None or pose_mov is None:
        return gris_ref, gris_mov, None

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
    angle = max((mejor + paso * 0.5 for paso in range(-5, 6)), key=puntaje)
    return gris_ref, gris_mov, (c_ref, c_mov, float(angle), float(scale))


def align_signature(reference: Image.Image, moving: Image.Image):
    """Gira, escala y desplaza `moving` sobre `reference`, en un lienzo del tamaño de `reference`.

    Lo que cae fuera de ese lienzo se pierde; para la superposición usar `aligned_pair`.
    Devuelve (imagen alineada, Alignment). Sin tinta suficiente, `moving` redimensionada y sin alinear.
    """
    gris_ref, gris_mov, pose = _estimate(reference, moving)
    if pose is None:
        return gris_mov, Alignment(aligned=False)
    c_ref, c_mov, angle, scale = pose
    alineada = _warp(gris_mov, angle, scale, c_mov, c_ref, gris_ref.size)
    return alineada, Alignment(aligned=True, angle=angle, scale=scale)


def _forward(punto, angle, scale, origen, destino):
    """Dónde cae `punto` de la firma 2 después de girarla y escalarla (inversa de `_warp`)."""
    rad = math.radians(angle)
    dx, dy = punto[0] - origen[0], punto[1] - origen[1]
    return (destino[0] + scale * (math.cos(rad) * dx + math.sin(rad) * dy),
            destino[1] + scale * (-math.sin(rad) * dx + math.cos(rad) * dy))


def aligned_pair(reference: Image.Image, moving: Image.Image):
    """Ambas firmas sobre un lienzo común que se agranda lo necesario para no recortar ningún trazo.

    La referencia queda entera y sin escalar; la firma 2 se gira, escala y desplaza sobre ella.
    Devuelve (referencia, firma 2 alineada, Alignment); sin tinta suficiente, ambas sin alinear.
    """
    gris_ref, gris_mov, pose = _estimate(reference, moving)
    if pose is None:
        return gris_ref, gris_mov, Alignment(aligned=False)
    c_ref, c_mov, angle, scale = pose
    w, h = gris_ref.size

    # Esquinas del recuadro de la tinta de la firma 2, ya transformadas: marcan cuánto agrandar.
    ys, xs = np.nonzero(_tinta(gris_mov, gris_mov.size) > INK_LEVEL)
    esquinas = [_forward((x, y), angle, scale, c_mov, c_ref)
                for x in (xs.min(), xs.max() + 1) for y in (ys.min(), ys.max() + 1)]
    x0 = min(0, math.floor(min(x for x, _ in esquinas)) - CANVAS_MARGIN)
    y0 = min(0, math.floor(min(y for _, y in esquinas)) - CANVAS_MARGIN)
    x1 = max(w, math.ceil(max(x for x, _ in esquinas)) + CANVAS_MARGIN)
    y1 = max(h, math.ceil(max(y for _, y in esquinas)) + CANVAS_MARGIN)
    lienzo = (x1 - x0, y1 - y0)

    ref_lienzo = Image.new("L", lienzo, 255)
    ref_lienzo.paste(gris_ref, (-x0, -y0))
    destino = (c_ref[0] - x0, c_ref[1] - y0)
    mov_lienzo = _warp(gris_mov, angle, scale, c_mov, destino, lienzo)
    return ref_lienzo, mov_lienzo, Alignment(aligned=True, angle=angle, scale=scale)


def build_overlay(img1: Image.Image, img2: Image.Image,
                  color1=COLOR_FIRMA_1, color2=COLOR_FIRMA_2) -> Image.Image:
    """Devuelve una imagen RGB con ambos trazos superpuestos (mezcla multiplicativa)."""
    tinta1 = _tinta(img1, img1.size)[..., None]
    tinta2 = _tinta(img2, img1.size)[..., None]
    c1 = 1.0 - np.array(color1, dtype=np.float32) / 255.0
    c2 = 1.0 - np.array(color2, dtype=np.float32) / 255.0
    salida = 255.0 * (1.0 - tinta1 * c1) * (1.0 - tinta2 * c2)
    return Image.fromarray(np.rint(salida).clip(0, 255).astype(np.uint8))
