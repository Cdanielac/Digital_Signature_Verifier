"""Tarjeta de resultado de la verificación (HTML estático, solo valores numéricos y textos fijos)."""

from components.branding import BORDER, INK_SECONDARY, NAVY
from components.charts import format_es

# Variantes: texto (AA sobre blanco), fondo tenue, relleno de barra e ícono (distinto por forma).
_VARIANTS = {
    "genuina": {
        "title": "Las firmas coinciden",
        "text": "#0B7468", "tint": "#E3F5F2", "fill": "#0E8C7F",
        "icon": '<path d="M5 12.5 L10 17.5 L19 7" stroke="#0B7468" stroke-width="2.6" '
                'stroke-linecap="round" stroke-linejoin="round"/>',
    },
    "dudosa": {
        "title": "Requiere revisión pericial",
        "text": "#8A5300", "tint": "#FFF4DB", "fill": "#D98A00",
        "icon": '<path d="M9.5 9 C9.5 6.5 14.5 6.5 14.5 9.5 C14.5 11.8 12 11.8 12 14.2" stroke="#8A5300" '
                'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
                '<circle cx="12" cy="18.2" r="1.5" fill="#8A5300"/>',
    },
    "falsificada": {
        "title": "Las firmas no coinciden",
        "text": "#B3261E", "tint": "#FDECEA", "fill": "#C2410C",
        "icon": '<path d="M6.5 6.5 L17.5 17.5 M17.5 6.5 L6.5 17.5" stroke="#B3261E" '
                'stroke-width="2.6" stroke-linecap="round"/>',
    },
}
_DOUBT_NOTE = (
    "La similitud cae donde se solapan firmas genuinas y falsificaciones hábiles; "
    "el sistema no decide con la tolerancia elegida."
)
_MONO = "font-family:'IBM Plex Mono', monospace;"


def _pct(value) -> float:
    return round(min(max(float(value), 0.0), 1.0) * 100, 1)


def result_card_html(veredicto, similitud, distancia, threshold, zona) -> str:
    """Tarjeta de resultado. `zona` es (lo, hi) o None; con zona se omite el marcador de umbral."""
    if veredicto not in _VARIANTS:
        raise ValueError(f"Veredicto desconocido: {veredicto!r}")
    v = _VARIANTS[veredicto]

    if zona is not None:
        lo, hi = _pct(zona[0]), _pct(zona[1])
        overlay = (
            f'<div style="position:absolute;left:{lo}%;top:0;width:{max(hi - lo, 0.0)}%;height:12px;'
            'background:rgba(217,138,0,0.35);border-left:2px solid #8A5300;border-right:2px solid #8A5300"></div>'
        )
        threshold_meta = f"Zona de duda: [{format_es(zona[0], 3)}; {format_es(zona[1], 3)})"
    else:
        overlay = (
            f'<div style="position:absolute;left:{_pct(threshold)}%;top:-6px;width:2px;height:24px;'
            f'background:{NAVY}"></div>'
        )
        threshold_meta = f"Umbral aplicado: {format_es(threshold, 3)}"

    note = (
        f'<div style="font-size:14px;line-height:1.5;color:{INK_SECONDARY}">{_DOUBT_NOTE}</div>'
        if veredicto == "dudosa" else ""
    )
    return (
        f'<section role="status" aria-label="Resultado de la verificación: {v["title"]}" '
        f'style="background:#FFFFFF;border:1px solid {BORDER};border-radius:16px;padding:28px;'
        'display:flex;flex-wrap:wrap;gap:32px;align-items:center;margin:8px 0 16px">'
        '<div style="display:flex;align-items:center;gap:18px;flex:1 1 320px">'
        f'<div style="width:72px;height:72px;border-radius:36px;background:{v["tint"]};display:flex;'
        'align-items:center;justify-content:center;flex-shrink:0">'
        f'<svg width="38" height="38" viewBox="0 0 24 24" fill="none" aria-hidden="true">{v["icon"]}</svg></div>'
        '<div style="display:flex;flex-direction:column;gap:4px">'
        f'<div style="{_MONO}font-size:13px;letter-spacing:1px;color:{INK_SECONDARY}">RESULTADO</div>'
        f'<div style="font-size:34px;font-weight:800;letter-spacing:-0.5px;line-height:1.15;color:{v["text"]}">'
        f'{v["title"]}</div></div></div>'
        '<div style="flex:1 1 360px;display:flex;flex-direction:column;gap:12px">'
        '<div style="display:flex;justify-content:space-between;font-size:15px">'
        f'<span style="color:{INK_SECONDARY}">Índice de similitud</span>'
        f'<span style="font-weight:700;color:{NAVY}">{format_es(similitud, 3)}</span></div>'
        '<div style="position:relative;height:12px;border-radius:6px;background:#E5E8EC">'
        f'<div style="width:{_pct(similitud)}%;height:12px;border-radius:6px;background:{v["fill"]}"></div>'
        f'{overlay}</div>'
        f'<div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;{_MONO}'
        f'font-size:13px;color:{INK_SECONDARY}">'
        f'<span>{threshold_meta}</span><span>Distancia: {format_es(distancia, 3)}</span>'
        '<span>Modelo: Exp 8</span></div>'
        f'{note}</div></section>'
    )
