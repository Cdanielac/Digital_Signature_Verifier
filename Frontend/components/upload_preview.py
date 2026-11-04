"""Vista previa de las firmas cargadas dentro de la tarjeta de carga."""

import base64
import html
import io

from PIL import Image, UnidentifiedImageError

from components.branding import INK_SECONDARY

PREVIEW_HEIGHT = 200
_MAX_SIDE = 800  # se reduce antes de incrustar para no inflar el HTML


def file_name_html(name: str) -> str:
    """Nombre de archivo (controlado por el usuario) escapado, en tipografía mono."""
    return (
        "<div style=\"font-family:'IBM Plex Mono', monospace;font-size:13px;"
        f'color:{INK_SECONDARY};overflow-wrap:anywhere">[{html.escape(name)}]</div>'
    )


def preview_html(data: bytes):
    """Vista previa en un recuadro de 200 px; None si los bytes no son una imagen legible."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = img.convert("RGBA")
            img.thumbnail((_MAX_SIDE, _MAX_SIDE))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        f'<div style="height:{PREVIEW_HEIGHT}px;border-radius:12px;background:#FAFBFC;'
        'border:1px solid #DDE1E7;display:flex;align-items:center;justify-content:center;overflow:hidden">'
        f'<img src="data:image/png;base64,{encoded}" alt="Vista previa de la firma" '
        'style="max-width:100%;max-height:100%;object-fit:contain"></div>'
    )
