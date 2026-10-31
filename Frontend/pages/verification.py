import base64
import io
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from components.api_client import get_reference_scores, verify
from components.charts import distribution_chart, error_rates, error_rates_text, gauge_chart, is_genuine
from components.history import history_entry
from components.overlay import LEYENDA, build_overlay

st.title("Verificación de Firmas")


@st.cache_data(show_spinner=False)
def _referencia(token):
    # Si falla lanza excepción (así no se cachea el error); se captura al usarla.
    return get_reference_scores(token)


if "token" not in st.session_state or st.session_state.token is None:
    st.error("⚠️ Debes iniciar sesión primero.")
    st.stop()

# Último resultado y historial viven en session_state: el slider relanza el script y sin
# esto el resultado desaparecería. El historial no guarda imágenes, solo métricas.
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("history", [])

tab_verificacion, tab_historial = st.tabs(["Verificación", "Historial"])

with tab_verificacion:
    file1 = st.file_uploader("Subir firma 1", type=["jpg", "jpeg", "png"])
    file2 = st.file_uploader("Subir firma 2", type=["jpg", "jpeg", "png"])

    # Threshold default 0.710 = punto óptimo del EER calibrado en 5-fold CV (Exp 9a).
    # Subir el slider hace al sistema más estricto (rechaza más firmas como falsas).
    # Bajar el slider hace al sistema más permisivo (acepta más firmas como genuinas).
    threshold = st.slider(
        "Umbral de similitud (default = punto EER óptimo)",
        min_value=0.0,
        max_value=1.0,
        value=0.710,
        step=0.001,
        format="%.3f",
        help="Threshold calibrado experimentalmente. Por encima → más estricto. Por debajo → más permisivo.",
    )

    if file1 and file2 and st.button("Verificar"):
        result = verify(file1, file2, st.session_state.token, threshold)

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
            st.session_state.history.append(history_entry(result, file1.name, file2.name, datetime.now()))

    last = st.session_state.last_result
    if last is not None:
        result = last["result"]
        similitud = result["similitud"]
        # El slider puede haber cambiado tras verificar: el veredicto se recalcula localmente
        # con la similitud ya obtenida, sin volver a llamar a la API.
        genuina = is_genuine(similitud, threshold)

        if genuina:
            st.success("✅ Las firmas son compatibles (clasificada como genuina).")
        else:
            st.error("❌ Las firmas no son compatibles (clasificada como falsificada).")
        if abs(threshold - result["threshold_aplicado"]) > 1e-9:
            st.info(
                f"El umbral cambió de {result['threshold_aplicado']:.3f} (al verificar) a "
                f"{threshold:.3f}: el veredicto se recalculó con la misma similitud."
            )

        col_sim, col_dist, col_thr = st.columns(3)
        col_sim.metric("Similitud", f"{similitud:.4f}")
        col_dist.metric("Distancia", f"{result['distancia']:.4f}")
        col_thr.metric("Umbral aplicado", f"{threshold:.3f}")

        st.subheader("Posición del resultado")
        st.altair_chart(gauge_chart(similitud, threshold), use_container_width=True)

        st.subheader("Comparación con la validación cruzada")
        try:
            ref = _referencia(st.session_state.token)
        except Exception:
            ref = None
            st.caption("No se pudo cargar la referencia del Exp 9a; se omite el gráfico de distribución.")
        if ref is not None:
            genuine, skilled = ref["genuine"], ref["skilled_forgery"]
            far, frr = error_rates(genuine, skilled, threshold)
            st.altair_chart(
                distribution_chart(genuine, skilled, threshold, result=similitud),
                use_container_width=True,
            )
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
