"""Lógica pura del historial de la sesión (sin Streamlit).

El historial vive solo en `st.session_state`: guarda métricas y nombres de archivo,
nunca imágenes ni datos de las firmas.
"""

from datetime import datetime


def history_entry(
    result: dict,
    nombre1: str,
    nombre2: str,
    ahora: datetime,
    veredicto: str | None = None,
    tolerancia: float | None = None,
) -> dict:
    """Fila del historial a partir de la respuesta de la API (solo campos escalares).

    `veredicto` ('genuina' | 'dudosa' | 'falsificada') es el de la interfaz al verificar;
    sin él se usa el binario de la API. `tolerancia` solo se informa con zona de duda activa.
    """
    if veredicto is None:
        veredicto = "genuina" if result["es_genuina"] else "falsificada"
    return {
        "Hora": ahora.strftime("%H:%M:%S"),
        "Firma 1": nombre1,
        "Firma 2": nombre2,
        "Puntaje": result["puntaje"],
        "Similitud": result["similitud"],
        "Distancia": result["distancia"],
        "Umbral": result["threshold_aplicado"],
        "Tolerancia": f"{tolerancia * 100:.0f} %" if tolerancia is not None else "—",
        "Veredicto": veredicto.capitalize(),
    }
