"""Primitivas HTML compartidas de las vistas web (banners, notas, tarjetas de mensaje, pasos).

Todo texto que llega como argumento se escapa con `html.escape`; los colores salen de las
constantes de `branding`. Las funciones son puras (sin Streamlit) para poder testearlas.
"""

import html

from components.charts import COLOR_FALSIFICADA, COLOR_GENUINA, format_es
from components.overlay import COLOR_COINCIDENCIA, COLOR_FIRMA_1, COLOR_FIRMA_2, hex_color
from components.branding import (
    ACCENT_TEXT,
    BORDER,
    ERROR_TEXT,
    ERROR_TINT,
    INFO_BORDER,
    INFO_TEXT,
    INFO_TINT,
    INK_SECONDARY,
    MONO,
    NAVY,
    SUCCESS_TINT,
    SURFACE_MUTED,
    WARN_BORDER,
    WARN_TEXT,
    WARN_TINT,
)

_ICON_CHECK = (
    '<path d="M5 12.5 L10 17.5 L19 7" stroke="{c}" stroke-width="2.6" stroke-linecap="round" '
    'stroke-linejoin="round"/>'
)
_ICON_CROSS = '<path d="M6.5 6.5 L17.5 17.5 M17.5 6.5 L6.5 17.5" stroke="{c}" stroke-width="2.6" stroke-linecap="round"/>'
_ICON_INFO = (
    '<circle cx="12" cy="12" r="9" stroke="{c}" stroke-width="2"/>'
    '<path d="M12 11 V16.5" stroke="{c}" stroke-width="2" stroke-linecap="round"/>'
    '<circle cx="12" cy="7.8" r="1.2" fill="{c}"/>'
)
_ICON_REFRESH = (
    '<path d="M4 12 a8 8 0 0 1 14 -5 M20 12 a8 8 0 0 1 -14 5" stroke="{c}" stroke-width="2" stroke-linecap="round"/>'
    '<path d="M18 3 V7 H14 M6 21 V17 H10" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
)
_ICON_LOCK = (
    f'<rect x="5" y="11" width="14" height="9" rx="2" stroke="{NAVY}" stroke-width="2"/>'
    f'<path d="M8 11 V8 a4 4 0 0 1 8 0 V11" stroke="{NAVY}" stroke-width="2" stroke-linecap="round"/>'
)
_ICON_WARNING = (
    f'<path d="M12 4 L21 19 H3 Z" stroke="{ERROR_TEXT}" stroke-width="2" stroke-linejoin="round"/>'
    f'<path d="M12 10 V13.5" stroke="{ERROR_TEXT}" stroke-width="2" stroke-linecap="round"/>'
    f'<circle cx="12" cy="16.3" r="1.1" fill="{ERROR_TEXT}"/>'
)


def _svg(size, inner, extra=""):
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" aria-hidden="true"{extra}>{inner}</svg>'


# Banners en línea (login/registro): tipo -> (rol, fondo, color, ícono).
_BANNERS = {
    "error": ("alert", ERROR_TINT, ERROR_TEXT, _ICON_CROSS.format(c=ERROR_TEXT)),
    "success": ("status", SUCCESS_TINT, ACCENT_TEXT, _ICON_CHECK.format(c=ACCENT_TEXT)),
}


def banner_html(kind, text):
    """Banner tintado de una línea. `text` se escapa."""
    if kind not in _BANNERS:
        raise ValueError(f"Tipo de banner desconocido: {kind!r}")
    role, bg, color, icon = _BANNERS[kind]
    return (
        f'<div role="{role}" style="display:flex;gap:10px;align-items:center;padding:12px 14px;'
        f'border-radius:10px;background:{bg};color:{color};font-size:14px;font-weight:600;margin-top:4px">'
        f'{_svg(18, icon)}<span>{html.escape(text)}</span></div>'
    )


_NOTE_ICON_STYLE = ' style="flex-shrink:0;margin-top:1px"'

# Notas del sistema (ancho completo): tipo -> (fondo, borde, color del título, ícono).
_NOTES = {
    "warning": (WARN_TINT, WARN_BORDER, WARN_TEXT, _ICON_INFO.format(c=WARN_TEXT)),
    "info": (INFO_TINT, INFO_BORDER, INFO_TEXT, _ICON_REFRESH.format(c=INFO_TEXT)),
}


def note_html(kind, title, text):
    """Nota informativa con título (ámbar para avisos, azul para cambios). Título y texto se escapan."""
    if kind not in _NOTES:
        raise ValueError(f"Tipo de nota desconocido: {kind!r}")
    bg, border, color, icon = _NOTES[kind]
    return (
        f'<div role="note" style="display:flex;gap:14px;align-items:flex-start;padding:18px 20px;'
        f'border-radius:12px;background:{bg};border:1px solid {border};margin:8px 0">'
        f'{_svg(22, icon, _NOTE_ICON_STYLE)}'
        '<div style="display:flex;flex-direction:column;gap:4px">'
        f'<strong style="font-size:15px;color:{color}">{html.escape(title)}</strong>'
        f'<span style="font-size:14px;line-height:1.5;color:{INK_SECONDARY}">{html.escape(text)}</span>'
        '</div></div>'
    )


# Tarjetas de mensaje: tipo -> (fondo del círculo, ícono).
_CARDS = {
    "login": ("#EEF1F5", _ICON_LOCK),
    "error": (ERROR_TINT, _ICON_WARNING),
}


def message_card_html(kind, title, text, detail=None):
    """Tarjeta de mensaje del sistema; `detail` (si hay) se muestra escapado como "Detalle: ..."."""
    if kind not in _CARDS:
        raise ValueError(f"Tipo de tarjeta desconocido: {kind!r}")
    bg, icon = _CARDS[kind]
    detalle = (
        f'<span style="{MONO}font-size:13px;color:{INK_SECONDARY};background:{SURFACE_MUTED};'
        f'padding:8px 12px;border-radius:8px;overflow-wrap:anywhere">Detalle: {html.escape(str(detail))}</span>'
        if detail is not None else ""
    )
    return (
        f'<div style="background:#FFFFFF;border:1px solid {BORDER};border-radius:16px;padding:28px;'
        'display:flex;flex-direction:column;align-items:flex-start;gap:14px;margin:8px 0">'
        f'<div style="width:48px;height:48px;border-radius:24px;background:{bg};display:flex;'
        f'align-items:center;justify-content:center">{_svg(24, icon)}</div>'
        f'<h3 style="margin:0;padding:0;font-size:19px;font-weight:700;color:{NAVY}">{html.escape(title)}</h3>'
        f'<p style="margin:0;font-size:14px;line-height:1.5;color:{INK_SECONDARY}">{html.escape(text)}</p>'
        f'{detalle}</div>'
    )


_STEPS = (
    ("Cargá dos firmas", "Una de referencia, conocida como auténtica, y otra a verificar."),
    ("La red siamesa las compara", "Normaliza ambas imágenes y calcula su similitud, entre 0 y 1."),
    ("Recibís un veredicto", "Coinciden, no coinciden o requiere revisión pericial."),
)


def steps_html():
    """Lista numerada de 3 pasos de la pantalla de ingreso (texto estático)."""
    items = "".join(
        '<li style="display:flex;gap:14px;align-items:flex-start">'
        f'<span style="width:32px;height:32px;border-radius:16px;background:{SUCCESS_TINT};color:{ACCENT_TEXT};'
        f'font-weight:800;font-size:15px;display:flex;align-items:center;justify-content:center;'
        f'flex-shrink:0">{n}</span>'
        '<div style="display:flex;flex-direction:column;gap:2px">'
        f'<strong style="font-size:16px;color:{NAVY}">{title}</strong>'
        f'<span style="font-size:15px;color:{INK_SECONDARY};line-height:1.5">{text}</span></div></li>'
        for n, (title, text) in enumerate(_STEPS, start=1)
    )
    return f'<ol style="margin:24px 0 0;padding:0;list-style:none;display:flex;flex-direction:column;gap:18px">{items}</ol>'


def section_title_html(text):
    """Título de sección de una tarjeta blanca (texto estático)."""
    return (
        f'<div role="heading" aria-level="2" style="font-size:20px;font-weight:700;color:{NAVY};'
        f'margin:0 0 8px">{html.escape(text)}</div>'
    )


def _swatch(color, label, fill=False):
    """Muestra de color de una leyenda: cuadrado con relleno translúcido o barra sólida."""
    if fill:
        box = f'width:14px;height:14px;border-radius:3px;background:{color}59;border:2px solid {color}'
    else:
        box = f'width:22px;height:6px;border-radius:3px;background:{color}'
    return (
        f'<span style="display:inline-flex;align-items:center;gap:8px"><span style="{box}"></span>'
        f'{html.escape(label)}</span>'
    )


def distribution_header_html(n_genuine, n_skilled):
    """Título del gráfico de distribución con su leyenda; los conteos son los reales de la referencia."""
    leyenda = (
        _swatch(COLOR_GENUINA, f"Genuinas ({int(n_genuine)})", fill=True)
        + _swatch(COLOR_FALSIFICADA, f"Falsificaciones hábiles ({int(n_skilled)})", fill=True)
    )
    return (
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px">'
        f'{section_title_html("Comparación con la validación cruzada")}'
        f'<div style="display:flex;flex-wrap:wrap;gap:18px;font-size:14px;color:{INK_SECONDARY}">{leyenda}</div>'
        '</div>'
    )


MIN_ANGLE_SHOWN = 0.25  # por debajo se redondea a 0,0° y no se describe como giro


def _alignment_text(alignment):
    """Explica la corrección aplicada a la firma 2 (solo visual; el modelo no la usa)."""
    if alignment is None:
        return ""
    if not alignment.aligned:
        return ("No se pudieron alinear (una de las firmas no tiene trazo suficiente): "
                "se muestran sin alinear.")
    if abs(alignment.angle) < MIN_ANGLE_SHOWN:
        giro = "no necesitó giro"
    else:
        sentido = "horario" if alignment.angle < 0 else "antihorario"
        giro = f"se giró {format_es(abs(alignment.angle), 1)}° en sentido {sentido}"
    return (f"Para compararlas, la firma 2 {giro} y se escaló ×{format_es(alignment.scale, 2)} "
            "hasta quedar sobre la firma 1. Es solo visual: el modelo compara las imágenes sin alinear.")


def overlay_text_html(alignment=None):
    """Texto de la tarjeta de superposición: título, explicación, alineación y leyenda con los colores reales."""
    items = "".join(
        f'<li>{_swatch(hex_color(color), label)}</li>'
        for color, label in (
            (COLOR_FIRMA_1, "Firma 1"), (COLOR_FIRMA_2, "Firma 2"), (COLOR_COINCIDENCIA, "Trazos que coinciden"),
        )
    )
    return (
        f'{section_title_html("Superposición de las dos firmas")}'
        f'<p style="margin:0 0 12px;font-size:14px;line-height:1.55;color:{INK_SECONDARY}">'
        'Ambas firmas normalizadas, una encima de la otra, para ver dónde coinciden los trazos.</p>'
        + (f'<p style="margin:0 0 12px;font-size:14px;line-height:1.55;color:{INK_SECONDARY}">'
           f'{_alignment_text(alignment)}</p>' if alignment is not None else '')
        +         '<ul style="margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:8px;font-size:14px">'
        f'{items}</ul>'
    )
