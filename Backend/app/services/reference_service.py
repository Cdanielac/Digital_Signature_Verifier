"""Servicio de puntajes de referencia (validación cruzada del Exp 9a, puntaje S-norm).

Carga una sola vez el JSON generado por `Model/build_snorm_assets.py`, con los puntajes
S-norm out-of-fold de pares genuinos y de falsificaciones hábiles (más el umbral por
defecto y las similitudes crudas, a modo informativo). El frontend los usa para situar el
resultado de una verificación dentro de la distribución esperada. El umbral por defecto
del backend sale de este mismo archivo (única fuente de verdad).
"""

import json
import math
import os
from functools import lru_cache

REFERENCE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "reference", "reference_scores.json"
)

_REQUIRED_KEYS = ("genuine", "skilled_forgery", "threshold_default")


def load_reference_scores(path: str = REFERENCE_PATH) -> dict:
    """Lee y valida el JSON de referencia. Lanza FileNotFoundError o ValueError."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    missing = [k for k in _REQUIRED_KEYS if k not in data]
    if missing:
        raise ValueError(f"Faltan claves en el archivo de referencia: {missing}")

    for key in ("genuine", "skilled_forgery"):
        scores = data[key]
        if not isinstance(scores, list) or not scores:
            raise ValueError(f"'{key}' debe ser una lista no vacía")
        # S-norm no está acotado a [0, 1]: solo se exigen números finitos.
        if any(isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) for s in scores):
            raise ValueError(f"'{key}' debe contener solo números finitos")
    return data


@lru_cache(maxsize=1)
def get_reference_scores() -> dict:
    """Versión cacheada para el endpoint (el archivo no cambia en runtime)."""
    return load_reference_scores()


@lru_cache(maxsize=16)
def get_doubt_zone(tolerance: float):
    """Zona de duda (lo, hi) o None para una tolerancia, calculada con la referencia (cacheada)."""
    from app.services.decision import doubt_zone

    ref = get_reference_scores()
    return doubt_zone(ref["genuine"], ref["skilled_forgery"], tolerance)
