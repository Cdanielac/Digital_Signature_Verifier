"""Lógica pura del historial de la sesión (sin Streamlit).

El historial vive solo en `st.session_state`: guarda métricas y nombres de archivo,
nunca imágenes ni datos de las firmas.
"""

import html
from datetime import datetime

from components.branding import (
    ACCENT_TEXT,
    BORDER,
    ERROR_TEXT,
    ERROR_TINT,
    INK_SECONDARY,
    MONO,
    NAVY,
    SUCCESS_TINT,
    SURFACE_MUTED,
    WARN_TEXT,
    WARN_TINT,
)
from components.charts import format_es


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
        "Similitud": result["similitud"],
        "Distancia": result["distancia"],
        "Umbral": result["threshold_aplicado"],
        "Tolerancia": f"{tolerancia * 100:.0f} %" if tolerancia is not None else "—",
        "Veredicto": veredicto.capitalize(),
    }


# --- Presentación (HTML) -------------------------------------------------------------------
# Todo valor de la tabla se escapa: los nombres de archivo los controla el usuario.

_BADGES = {  # veredicto del historial -> (texto, fondo, color)
    "Genuina": ("Coinciden", SUCCESS_TINT, ACCENT_TEXT),
    "Dudosa": ("Dudosa", WARN_TINT, WARN_TEXT),
    "Falsificada": ("No coinciden", ERROR_TINT, ERROR_TEXT),
}
_COLUMNAS = (  # (clave de la fila, encabezado, alineación a la derecha)
    ("Hora", "Hora", False), ("Firma 1", "Firma 1", False), ("Firma 2", "Firma 2", False),
    ("Similitud", "Similitud", True), ("Distancia", "Distancia", True), ("Umbral", "Umbral", True),
    ("Tolerancia", "Tolerancia", False), ("Veredicto", "Veredicto", False),
)
_NUMERICAS = ("Similitud", "Distancia", "Umbral")
_MONOESPACIADAS = ("Hora", "Similitud", "Distancia", "Umbral", "Tolerancia")


def history_counts(entries) -> tuple:
    """(coinciden, dudosas, no coinciden) del historial."""
    veredictos = [e["Veredicto"] for e in entries]
    return (veredictos.count("Genuina"), veredictos.count("Dudosa"), veredictos.count("Falsificada"))


def _pill(texto, bg, color):
    return (
        f'<span style="display:inline-flex;align-items:center;gap:6px;min-height:32px;padding:0 12px;'
        f'border-radius:16px;background:{bg};color:{color};font-size:14px;font-weight:700">{texto}</span>'
    )


def history_header_html(counts) -> str:
    """Título, subtítulo y pastillas de conteo por veredicto."""
    n_gen, n_dud, n_fal = (int(n) for n in counts)
    pills = (
        _pill(f"{n_gen} {'coincide' if n_gen == 1 else 'coinciden'}", SUCCESS_TINT, ACCENT_TEXT)
        + _pill(f"{n_dud} {'dudosa' if n_dud == 1 else 'dudosas'}", WARN_TINT, WARN_TEXT)
        + _pill(f"{n_fal} {'no coincide' if n_fal == 1 else 'no coinciden'}", ERROR_TINT, ERROR_TEXT)
    )
    return (
        '<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;'
        'margin-bottom:8px"><div style="display:flex;flex-direction:column;gap:4px">'
        f'<div style="font-size:22px;font-weight:700;color:{NAVY}">Verificaciones de esta sesión</div>'
        f'<span style="font-size:14px;color:{INK_SECONDARY}">Más reciente primero. No se guardan imágenes, '
        'solo métricas. Se borra al cerrar la sesión.</span></div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:10px">{pills}</div></div>'
    )


def _celda(clave, valor) -> str:
    estilo = "padding:14px 16px;"
    if clave in _MONOESPACIADAS:
        estilo += MONO
    if clave in ("Similitud", "Distancia", "Umbral"):
        estilo += "text-align:right;"
    if clave == "Veredicto":
        texto, bg, color = _BADGES[valor]
        contenido = (
            f'<span style="display:inline-flex;align-items:center;min-height:28px;padding:0 12px;'
            f'border-radius:14px;background:{bg};color:{color};font-weight:700">{texto}</span>'
        )
    elif clave in _NUMERICAS:
        contenido = format_es(valor, 3)
    else:
        contenido = html.escape(str(valor))
    return f'<td style="{estilo}">{contenido}</td>'


def history_table_html(entries) -> str:
    """Tabla del historial en el orden recibido (la página pasa la más reciente primero)."""
    encabezado = "".join(
        f'<th scope="col" style="padding:14px 16px;font-weight:700;border-bottom:1px solid {BORDER};'
        f'{"text-align:right;" if derecha else ""}">{titulo}</th>'
        for _, titulo, derecha in _COLUMNAS
    )
    filas = "".join(
        '<tr style="border-bottom:1px solid #EDF0F3">'
        + "".join(_celda(clave, e[clave]) for clave, _, _ in _COLUMNAS)
        + "</tr>"
        for e in entries
    )
    return (
        f'<div style="background:#FFFFFF;border:1px solid {BORDER};border-radius:16px;overflow-x:auto;margin:8px 0">'
        f'<table style="width:100%;min-width:900px;border-collapse:collapse;font-size:14px;color:{NAVY}">'
        f'<thead><tr style="background:{SURFACE_MUTED};text-align:left">{encabezado}</tr></thead>'
        f'<tbody>{filas}</tbody></table></div>'
    )


def history_empty_html() -> str:
    """Estado vacío: logo atenuado y mensaje (la acción "Ir a verificar" es un botón de la página)."""
    return (
        '<div style="display:flex;flex-direction:column;align-items:center;gap:16px;text-align:center;'
        'padding:24px 0 8px">'
        '<svg width="72" height="56" viewBox="10 30 180 140" fill="none" aria-hidden="true">'
        f'<path d="M100 55.1 A50 50 0 0 1 100 144.9 A50 50 0 0 1 100 55.1 Z" fill="{SUCCESS_TINT}"/>'
        '<circle cx="78" cy="100" r="50" stroke="#B8C0CC" stroke-width="8"/>'
        '<circle cx="122" cy="100" r="50" stroke="#B8C0CC" stroke-width="8"/></svg>'
        f'<div style="font-size:22px;font-weight:700;color:{NAVY}">Todavía no hay verificaciones en esta sesión</div>'
        f'<p style="margin:0;font-size:15px;color:{INK_SECONDARY};max-width:460px;line-height:1.5">'
        'Cada vez que verifiques un par de firmas, el resultado va a aparecer acá.</p></div>'
    )
