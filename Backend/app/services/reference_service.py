"""Servicio de puntajes de referencia (validación cruzada del Exp 9a).

Carga una sola vez el JSON generado por `Model/build_reference_scores.py`, con las
similitudes out-of-fold de pares genuinos y de falsificaciones hábiles. El frontend las
usa para situar el resultado de una verificación dentro de la distribución esperada.
"""

import json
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
        if any(not 0.0 <= s <= 1.0 for s in scores):
            raise ValueError(f"'{key}' contiene similitudes fuera de [0, 1]")
    return data


@lru_cache(maxsize=1)
def get_reference_scores() -> dict:
    """Versión cacheada para el endpoint (el archivo no cambia en runtime)."""
    return load_reference_scores()
