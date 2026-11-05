import base64
import io
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from components.branding import render_footer, render_header, render_hero, setup_page, step_title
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
from components.history import history_entry
from components.overlay import LEYENDA, build_overlay
from components.result_card import result_card_html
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

    # Zona de duda: veredicto de tres vías (genuina / dudosa / falsificada). Se recalcula
    # localmente desde la referencia del Exp 8; sin ella se vuelve al veredicto binario.
    col_zona, col_tol = st.columns(2)
    usar_zona = col_zona.toggle(
        "Zona de duda",
        value=True,
        key="zona_duda",
        help=(
            "Las similitudes intermedias, donde se solapan las firmas genuinas y las "
            "falsificaciones hábiles, se marcan como dudosos en lugar de forzar una respuesta."
        ),
    )
    tolerancia = col_tol.radio(
        "Tolerancia",
        options=TOLERANCIAS,
        index=TOLERANCIAS.index(TOLERANCIA_DEFECTO),
        format_func=lambda t: f"{t * 100:.0f} %",
        horizontal=True,
        key="tolerancia_zona",
        disabled=not usar_zona,
        help="Error máximo aceptado fuera de la zona. Menor tolerancia = zona de duda más ancha.",
    )
    zona = None
    if usar_zona:
        if ref is None:
            st.caption("Zona de duda no disponible (no se pudo cargar la referencia): se usa el veredicto binario.")
        else:
            zona = doubt_zone(ref["genuine"], ref["skilled_forgery"], tolerancia)
            if zona is None:
                st.caption("Zona de duda no disponible (las distribuciones no se solapan): se usa el veredicto binario.")

    # Umbral por defecto = 0.668 (tesis, Exp 8, punto EER de la validación cruzada de 5 folds).
    # Subir el slider hace al sistema más estricto (rechaza más firmas como falsas).
    # Bajar el slider hace al sistema más permisivo (acepta más firmas como genuinas).
    if zona is not None:
        st.caption("Con la zona de duda activa el umbral no se usa: la decisión depende de los bordes de la zona.")
        threshold = umbral_defecto
    else:
        threshold = st.slider(
            "Umbral de similitud",
            min_value=0.0,
            max_value=1.0,
            value=umbral_defecto,
            step=0.001,
            format="%.3f",
            help=(
                "Similitud entre las dos firmas (1 - distancia / 2, entre 0 y 1). Es el valor con "
                "el que se decide. Por defecto = 0,668, punto EER de la validación cruzada del "
                "Exp 8. Por encima → más estricto. Por debajo → más permisivo."
            ),
        )

    if file1 and file2 and st.button("Verificar firmas", type="primary"):
        result = verify(file1, file2, st.session_state.token, threshold, tolerancia)

        if "similitud" not in result:
            # Sin st.stop(): cortar el script dejaría vacía la pestaña del historial.
            st.session_state.last_result = None
            st.error(f"❌ Error en la verificación: {result.get('detail', result)}")
        else:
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

    last = st.session_state.last_result
    if last is not None:
        result = last["result"]
        similitud = result["similitud"]
        # El slider puede haber cambiado tras verificar: el veredicto se recalcula localmente
        # con la similitud ya obtenida, sin volver a llamar a la API.
        veredicto = three_way_verdict(similitud, zona, threshold)

        st.markdown(
            result_card_html(veredicto, similitud, result["distancia"], threshold, zona),
            unsafe_allow_html=True,
        )
        if zona is None and abs(threshold - result["threshold_aplicado"]) > 1e-9:
            st.info(
                f"El umbral cambió de {result['threshold_aplicado']:.3f} (al verificar) a "
                f"{threshold:.3f}: el veredicto se recalculó con la misma similitud."
            )

        st.subheader("Posición del resultado")
        if ref is not None:
            dominio = score_domain(ref["genuine"], ref["skilled_forgery"], extra=(similitud, threshold))
        else:
            dominio = None
        st.altair_chart(gauge_chart(similitud, threshold, domain=dominio, zone=zona), use_container_width=True)

        st.subheader("Comparación con la validación cruzada")
        if ref is None:
            st.caption("No se pudo cargar la referencia del Exp 8; se omite el gráfico de distribución.")
        else:
            genuine, skilled = ref["genuine"], ref["skilled_forgery"]
            st.altair_chart(
                distribution_chart(genuine, skilled, threshold, result=similitud, zone=zona),
                use_container_width=True,
            )
            if zona is not None:
                st.caption(zone_text(zona, tolerancia, *zone_share(genuine, skilled, zona)))
            else:
                far, frr = error_rates(genuine, skilled, threshold)
                st.caption(error_rates_text(far, frr, threshold))

        # Imagen original cargada vs. imagen normalizada que efectivamente recibe el modelo.
        st.subheader("Imágenes analizadas")
        st.caption(
            "El modelo compara las versiones normalizadas: escala de grises, fondo blanco, "
            "recorte al trazo y ajuste a 300×200, el mismo formato del dataset de entrenamiento."
        )
        for label, original, key in (
            ("Firma 1", last["bytes1"], "imagen_normalizada_1"),
            ("Firma 2", last["bytes2"], "imagen_normalizada_2"),
        ):
            col_orig, col_norm = st.columns(2)
            col_orig.image(original, caption=f"{label} — original")
            col_norm.image(base64.b64decode(result[key]), caption=f"{label} — normalizada")

        st.markdown("**Superposición de las dos firmas normalizadas**")
        norm1 = Image.open(io.BytesIO(base64.b64decode(result["imagen_normalizada_1"])))
        norm2 = Image.open(io.BytesIO(base64.b64decode(result["imagen_normalizada_2"])))
        st.image(build_overlay(norm1, norm2), caption=LEYENDA)

        with st.expander("Respuesta completa de la API"):
            st.json({k: v for k, v in result.items() if not k.startswith("imagen_normalizada")})

# Historial de la sesión (más reciente primero). Se pierde al cerrar la sesión.
with tab_historial:
    if st.session_state.history:
        st.dataframe(
            pd.DataFrame(list(reversed(st.session_state.history))),
            width="stretch",
            hide_index=True,
        )
        st.button("Borrar historial", on_click=st.session_state.history.clear)
    else:
        st.info("Todavía no hay verificaciones en esta sesión.")

render_footer()
