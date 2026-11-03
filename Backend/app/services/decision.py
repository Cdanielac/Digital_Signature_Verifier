"""Zona de duda y veredicto de tres vías (solo numpy, sin torch).

A partir de las similitudes crudas out-of-fold de la validación cruzada del Exp 8:

  borde superior `hi` = cuantil (1 - tol) de las falsificaciones hábiles
                        -> como máximo `tol` de las hábiles queda por encima
  borde inferior `lo` = cuantil tol de las genuinas
                        -> como máximo `tol` de las genuinas queda por debajo

Veredicto: similitud >= hi -> genuina; similitud < lo -> falsificada; en medio -> dudosa
(requiere revisión pericial). Si lo >= hi (las distribuciones no se solapan) no hay zona
de duda y el veredicto es binario en el umbral. Cuantiles con la interpolación lineal por
defecto de numpy; el frontend replica esta misma regla.
"""

import numpy as np

GENUINA = "genuina"
DUDOSA = "dudosa"
FALSIFICADA = "falsificada"


def doubt_zone(genuine, skilled, tolerance: float):
    """(lo, hi) de la zona de duda para una tolerancia, o None si no hay zona (lo >= hi)."""
    lo = float(np.quantile(np.asarray(genuine, dtype=float), tolerance))
    hi = float(np.quantile(np.asarray(skilled, dtype=float), 1.0 - tolerance))
    return (lo, hi) if lo < hi else None


def three_way_verdict(similitud: float, zone, threshold: float) -> str:
    """'genuina' | 'dudosa' | 'falsificada'. Sin zona: binario en `threshold`."""
    if zone is None:
        return GENUINA if similitud >= threshold else FALSIFICADA
    lo, hi = zone
    if similitud >= hi:
        return GENUINA
    if similitud < lo:
        return FALSIFICADA
    return DUDOSA
