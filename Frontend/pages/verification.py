import base64
import io
from datetime import datetime

import streamlit as st
from PIL import Image

from components.branding import (
    INK_SECONDARY,
    render_footer,
    render_header,
    render_hero,
    setup_page,
    step_title,
)
from components.session import is_authenticated, render_login_required, render_session_header
from components.api_client import FALLBACK_THRESHOLD, get_reference_scores, verify
from components.charts import (
    distribution_chart,
    error_rates,
    error_rates_text,
    format_es,
    gauge_chart,
    score_domain,
)
from components.decision import (
    TOLERANCIA_DEFECTO,
    TOLERANCIAS,
    doubt_zone,
    three_way_verdict,
    zone_share,
    zone_text,
)
from components.history import (
    history_counts,
    history_empty_html,
    history_entry,
    history_header_html,
    history_table_html,
)
from components.overlay import aligned_pair, build_overlay
from components.result_card import result_card_html
from components.ui import (
    distribution_header_html,
    message_card_html,
    note_html,
    overlay_text_html,
    section_title_html,
)
from components.upload_preview import file_name_html, preview_html

setup_page()
if is_authenticated():
    render_session_header()
else:
    render_header()
render_hero(
    "PROTOTIPO · RED NEURONAL SIAMESA",
    "Verificá si dos firmas pertenecen a la misma persona",
    "Cargá una firma de referencia y la firma que querés verificar. El modelo compara "
    "ambas imágenes y calcula qué tan parecidas son.",
)


@st.cache_data(show_spinner=False)
def _referencia(token):
    # Si falla lanza excepción (así no se cachea el error); se captura al usarla.
    return get_reference_scores(token)


def _texto_ayuda(texto):
    """Texto de ayuda visible (no tooltip) de la tarjeta de decisión."""
    return f'<p style="margin:0;font-size:14px;line-height:1.5;color:{INK_SECONDARY}">{texto}</p>'


def _upload_card(number, title):
    """Tarjeta de carga: el uploader es la zona de arrastre y, al cargar, muestra la vista previa."""
    step_title(number, title)
    uploaded = st.file_uploader(
        f"Subir {title.lower()}", type=["jpg", "jpeg", "png"], label_visibility="collapsed",
        key=f"uploader_{number}",
    )
    if uploaded is not None:
        preview = preview_html(uploaded.getvalue())
        if preview is None:
            st.caption("No se pudo mostrar la vista previa de esta imagen.")
        else:
            st.markdown(preview, unsafe_allow_html=True)
        st.markdown(file_name_html(uploaded.name), unsafe_allow_html=True)
    return uploaded


if not is_authenticated():
    render_login_required()
    render_footer()
    st.stop()

# Último resultado y historial viven en session_state: el slider relanza el script y sin
# esto el resultado desaparecería. El historial no guarda imágenes, solo métricas.
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("history", [])

tab_verificacion, tab_historial = st.tabs(["Verificación", "Historial"])

# Referencia de la validación cruzada del Exp 8 (similitud cruda): da el valor por defecto
# del slider (0.668). Sin ella se usa la constante de respaldo.
try:
    ref = _referencia(st.session_state.token)
except Exception:
    ref = None
umbral_defecto = float(ref["threshold_default"]) if ref is not None else FALLBACK_THRESHOLD

with tab_verificacion:
    col_up1, col_up2 = st.columns(2)
    with col_up1.container(border=True, key="upload_card_1"):
        file1 = _upload_card(1, "Firma de referencia")
    with col_up2.container(border=True, key="upload_card_2"):
        file2 = _upload_card(2, "Firma a verificar")

    # Tarjeta de decisión. Zona de duda: veredicto de tres vías (genuina / dudosa / falsificada),
    # recalculado localmente desde la referencia del Exp 8; sin ella se vuelve al binario.
    tolerancia = TOLERANCIA_DEFECTO
    zona = None
    with st.container(border=True, key="decision_card"):
        col_zona, col_ctl = st.columns([1, 1.2], gap="large")
        with col_zona:
            usar_zona = st.toggle("Zona de duda", value=True, key="zona_duda")
            st.markdown(
                _texto_ayuda(
                    "Las similitudes intermedias, donde se solapan firmas genuinas y falsificaciones "
                    "hábiles, se marcan como dudosas en lugar de forzar una respuesta."
                ),
                unsafe_allow_html=True,
            )
        with col_ctl:
            if usar_zona:
                tolerancia = st.radio(
                    "Tolerancia",
                    options=TOLERANCIAS,
                    index=TOLERANCIAS.index(TOLERANCIA_DEFECTO),
                    format_func=lambda t: f"{t * 100:.0f} %",
                    horizontal=True,
                    key="tolerancia_zona",
                )
                st.markdown(
                    _texto_ayuda(
                        "Error máximo aceptado fuera de la zona. Menor tolerancia = zona de duda más "
                        "ancha. Con la zona activa, el umbral no se usa."
                    ),
                    unsafe_allow_html=True,
                )
                if ref is not None:
                    zona = doubt_zone(ref["genuine"], ref["skilled_forgery"], tolerancia)

            # Umbral por defecto = 0.668 (tesis, Exp 8, punto EER de la validación cruzada de 5 folds).
            # Subir el slider hace al sistema más estricto (rechaza más firmas como falsas).
            # Bajar el slider hace al sistema más permisivo (acepta más firmas como genuinas).
            if zona is not None:
                threshold = umbral_defecto
            else:
                threshold = st.slider(
                    "Umbral de similitud",
                    min_value=0.0,
                    max_value=1.0,
                    value=umbral_defecto,
                    step=0.001,
                    format="%.3f",
                )
                st.markdown(
                    _texto_ayuda(
                        f"Por defecto {format_es(umbral_defecto, 3)} (punto EER del Exp 8). "
                        "Más alto → más estricto; más bajo → más permisivo."
                    ),
                    unsafe_allow_html=True,
                )

    if usar_zona and zona is None:
        st.markdown(
            note_html(
                "warning",
                "Zona de duda no disponible",
                "No se pudo cargar la referencia del Exp 8 o las distribuciones no se solapan. "
                "Se usa el veredicto binario con el umbral.",
            ),
            unsafe_allow_html=True,
        )

    with st.container(horizontal=True, vertical_alignment="center"):
        verificar = st.button("Verificar firmas", type="primary", key="verify_btn", disabled=not (file1 and file2))
        st.caption("Formatos aceptados: PNG o JPG.")

    if verificar:
        result = verify(file1, file2, st.session_state.token, threshold, tolerancia)

        if "similitud" not in result:
            # Sin st.stop(): cortar el script dejaría vacía la pestaña del historial.
            st.session_state.last_result = None
            st.session_state.last_error = str(result.get("detail", result))
        else:
            st.session_state.last_error = None
            # Los bytes originales se guardan solo en memoria de la sesión para mostrarlos al relanzar.
            st.session_state.last_result = {
                "result": result,
                "name1": file1.name,
                "name2": file2.name,
                "bytes1": file1.getvalue(),
                "bytes2": file2.getvalue(),
            }
            veredicto_hist = three_way_verdict(result["similitud"], zona, threshold)
            st.session_state.history.append(
                history_entry(
                    result, file1.name, file2.name, datetime.now(),
                    veredicto=veredicto_hist,
                    tolerancia=tolerancia if zona is not None else None,
                )
            )

    if st.session_state.get("last_error") is not None:
        st.markdown(
            message_card_html(
                "error",
                "No se pudo completar la verificación",
                "El servidor respondió con un error. Revisá que las imágenes sean PNG o JPG y volvé a intentar.",
                detail=st.session_state.last_error,
            ),
            unsafe_allow_html=True,
        )

    last = st.session_state.last_result
    if last is not None:
        result = last["result"]
        similitud = result["similitud"]
        # El slider puede haber cambiado tras verificar: el veredicto se recalcula localmente
        # con la misma similitud ya obtenida, sin volver a llamar a la API.
        veredicto = three_way_verdict(similitud, zona, threshold)

        st.markdown(
            result_card_html(veredicto, similitud, result["distancia"], threshold, zona),
            unsafe_allow_html=True,
        )
        if zona is None and abs(threshold - result["threshold_aplicado"]) > 1e-9:
            st.markdown(
                note_html(
                    "info",
                    "El umbral cambió después de verificar",
                    f"El umbral pasó de {format_es(result['threshold_aplicado'], 3)} a "
                    f"{format_es(threshold, 3)}: el veredicto se recalculó con la misma similitud, "
                    "sin volver a consultar la API.",
                ),
                unsafe_allow_html=True,
            )

        with st.container(border=True, key="card_posicion"):
            st.markdown(section_title_html("Posición del resultado"), unsafe_allow_html=True)
            if ref is not None:
                dominio = score_domain(ref["genuine"], ref["skilled_forgery"], extra=(similitud, threshold))
            else:
                dominio = None
            st.altair_chart(gauge_chart(similitud, threshold, domain=dominio, zone=zona), use_container_width=True)

        with st.container(border=True, key="card_distribucion"):
            if ref is None:
                st.markdown(section_title_html("Comparación con la validación cruzada"), unsafe_allow_html=True)
                st.caption("No se pudo cargar la referencia del Exp 8; se omite el gráfico de distribución.")
            else:
                genuine, skilled = ref["genuine"], ref["skilled_forgery"]
                # La leyenda HTML lleva los conteos reales de la referencia.
                st.markdown(distribution_header_html(len(genuine), len(skilled)), unsafe_allow_html=True)
                st.altair_chart(
                    distribution_chart(genuine, skilled, threshold, result=similitud, zone=zona, legend=False),
                    use_container_width=True,
                )
                if zona is not None:
                    st.caption(zone_text(zona, tolerancia, *zone_share(genuine, skilled, zona)))
                else:
                    far, frr = error_rates(genuine, skilled, threshold)
                    st.caption(error_rates_text(far, frr, threshold))

        # Imagen original cargada vs. imagen normalizada que efectivamente recibe el modelo.
        with st.container(border=True, key="card_imagenes"):
            st.markdown(section_title_html("Imágenes analizadas"), unsafe_allow_html=True)
            st.caption(
                "El modelo compara las versiones normalizadas: escala de grises, fondo blanco, "
                "recorte al trazo y ajuste a 300×200, el mismo formato del dataset de entrenamiento."
            )
            imagenes = (
                (last["bytes1"], "Firma 1 — original"),
                (base64.b64decode(result["imagen_normalizada_1"]), "Firma 1 — normalizada"),
                (last["bytes2"], "Firma 2 — original"),
                (base64.b64decode(result["imagen_normalizada_2"]), "Firma 2 — normalizada"),
            )
            for columna, (imagen, pie) in zip(st.columns(4), imagenes):
                columna.image(imagen, caption=pie)

        with st.container(border=True, key="card_superposicion"):
            col_texto, col_imagen = st.columns([1, 1.5], vertical_alignment="center", gap="large")
            norm1 = Image.open(io.BytesIO(base64.b64decode(result["imagen_normalizada_1"])))
            norm2 = Image.open(io.BytesIO(base64.b64decode(result["imagen_normalizada_2"])))
            # Alineación solo para el gráfico: corrige giro, escala y posición de la firma 2.
            # El lienzo se agranda si hace falta: ningún trazo de las dos firmas queda recortado.
            lienzo1, lienzo2, alineacion = aligned_pair(norm1, norm2)
            col_texto.markdown(overlay_text_html(alineacion), unsafe_allow_html=True)
            col_imagen.image(build_overlay(lienzo1, lienzo2))

        with st.container(key="api_card"):
            with st.expander("Respuesta completa de la API"):
                st.json({k: v for k, v in result.items() if not k.startswith("imagen_normalizada")})

# Historial de la sesión (más reciente primero). Se pierde al cerrar la sesión.
with tab_historial:
    if st.session_state.history:
        st.markdown(history_header_html(history_counts(st.session_state.history)), unsafe_allow_html=True)
        st.markdown(history_table_html(list(reversed(st.session_state.history))), unsafe_allow_html=True)
        st.button("Borrar historial", key="history_clear", on_click=st.session_state.history.clear)
    else:
        with st.container(border=True, key="card_historial_vacio", horizontal_alignment="center"):
            st.markdown(history_empty_html(), unsafe_allow_html=True)
            # Las pestañas no se cambian por código: recargar la página vuelve a "Verificación".
            if st.button("Ir a verificar", type="primary", key="history_go"):
                st.switch_page("pages/verification.py")

render_footer()
