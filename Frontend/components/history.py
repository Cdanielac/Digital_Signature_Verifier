"""Lógica pura del historial de la sesión y del veredicto (sin Streamlit).

El historial vive solo en `st.session_state`: guarda métricas y nombres de archivo,
nunca imágenes ni datos de las firmas.
"""

from datetime import datetime


def is_genuine(similitud: float, threshold: float) -> bool:
    """Veredicto para un umbral dado: similitud >= umbral => genuina."""
    return similitud >= threshold


def history_entry(result: dict, nombre1: str, nombre2: str, ahora: datetime) -> dict:
    """Fila del historial a partir de la respuesta de la API (solo campos escalares)."""
    return {
        "Hora": ahora.strftime("%H:%M:%S"),
        "Firma 1": nombre1,
        "Firma 2": nombre2,
        "Similitud": result["similitud"],
        "Distancia": result["distancia"],
        "Umbral": result["threshold_aplicado"],
        "Veredicto": "Genuina" if result["es_genuina"] else "Falsificada",
    }
