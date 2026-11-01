"""Zona de duda y veredicto de tres vías (lógica pura, sin Streamlit).

Replica la regla del backend (`Backend/app/services/decision.py`) para recalcular la zona
localmente a partir de las distribuciones de referencia del Exp 9a, igual que ya se
recalcula el veredicto al mover el umbral:

  hi = cuantil (1 - tol) de las falsificaciones hábiles
  lo = cuantil tol de las genuinas
  puntaje >= hi -> genuina; puntaje < lo -> falsificada; en medio -> dudosa.
  Si lo >= hi no hay zona y el veredicto es binario en el umbral.
"""

import numpy as np

# Tolerancias ofrecidas en la interfaz.
TOLERANCIAS = (0.05, 0.10, 0.15, 0.20)
TOLERANCIA_DEFECTO = 0.10

_ETIQUETAS = {"genuina": "Genuina", "dudosa": "Dudosa", "falsificada": "Falsificada"}


def doubt_zone(genuine, skilled, tolerance):
    """(lo, hi) de la zona de duda, o None si no hay zona (lo >= hi)."""
    lo = float(np.quantile(np.asarray(genuine, dtype=float), tolerance))
    hi = float(np.quantile(np.asarray(skilled, dtype=float), 1.0 - tolerance))
    return (lo, hi) if lo < hi else None


def three_way_verdict(puntaje, zone, threshold):
    """'genuina' | 'dudosa' | 'falsificada'. Sin zona: binario en `threshold`."""
    if zone is None:
        return "genuina" if puntaje >= threshold else "falsificada"
    lo, hi = zone
    if puntaje >= hi:
        return "genuina"
    if puntaje < lo:
        return "falsificada"
    return "dudosa"


def etiqueta_veredicto(veredicto):
    """Texto de presentación ('Genuina', 'Dudosa', 'Falsificada')."""
    return _ETIQUETAS[veredicto]


def zone_share(genuine, skilled, zone):
    """(fracción de genuinas, fracción de hábiles) de la referencia que caen en [lo, hi)."""
    lo, hi = zone
    g = np.asarray(genuine, dtype=float)
    s = np.asarray(skilled, dtype=float)
    return float(np.mean((g >= lo) & (g < hi))), float(np.mean((s >= lo) & (s < hi)))


def _es(value, decimals):
    return f"{value:.{decimals}f}".replace(".", ",")


def zone_text(zone, tolerance, share_genuine, share_skilled):
    """Explicación de los bordes de la zona y del porcentaje de referencia que cae dentro."""
    lo, hi = zone
    tol = f"{tolerance * 100:.0f} %"
    return (
        f"Zona de duda [{_es(lo, 2)}; {_es(hi, 2)}): fuera de ella, como máximo {tol} de "
        f"falsificaciones hábiles aceptadas y {tol} de genuinas rechazadas (validación "
        f"cruzada del Exp 9a). En la referencia caen en la zona el {share_genuine * 100:.0f} % "
        f"de las genuinas y el {share_skilled * 100:.0f} % de las falsificaciones hábiles."
    )
