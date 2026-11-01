import base64
import io
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from components.api_client import FALLBACK_THRESHOLD, get_reference_scores, verify
from components.charts import (
    distribution_chart,
    error_rates,
    error_rates_text,
    format_es,
    gauge_chart,
    score_domain,
    slider_range,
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

# Referencia S-norm (CV Exp 9a): define el rango y el valor por defecto del slider.
try:
    ref = _referencia(st.session_state.token)
except Exception:
    ref = None
if ref is not None:
    umbral_defecto = float(ref["threshold_default"])
    rango_min, rango_max = slider_range(ref["genuine"], ref["skilled_forgery"], include=(umbral_defecto,))
else:
    umbral_defecto = FALLBACK_THRESHOLD
    rango_min, rango_max = -1.0, 6.0

with tab_verificacion:
    file1 = st.file_uploader("Subir firma 1", type=["jpg", "jpeg", "png"])
    file2 = st.file_uploader("Subir firma 2", type=["jpg", "jpeg", "png"])

    # Zona de duda: veredicto de tres vías (genuina / dudosa / falsificada). Se recalcula
    # localmente desde la referencia del Exp 9a; sin ella se vuelve al veredicto binario.
    col_zona, col_tol = st.columns(2)
    usar_zona = col_zona.toggle(
        "Zona de duda",
        value=True,
        key="zona_duda",
        help=(
            "Los puntajes intermedios, donde se solapan las firmas genuinas y las "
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

    # Umbral por defecto = media de los umbrales EER de S-norm en 5-fold CV (Exp 9a).
    # Subir el slider hace al sistema más estricto (rechaza más firmas como falsas).
    # Bajar el slider hace al sistema más permisivo (acepta más firmas como genuinas).
    if zona is not None:
        st.caption("Con la zona de duda activa el umbral no se usa: la decisión depende de los bordes de la zona.")
        threshold = umbral_defecto
    else:
        threshold = st.slider(
            "Umbral del puntaje normalizado (S-norm)",
            min_value=rango_min,
            max_value=rango_max,
            value=umbral_defecto,
            step=0.01,
            format="%.2f",
            help=(
                "S-norm expresa cuánto se parecen las dos firmas respecto de cómo se parece cada "
                "una a una cohorte de firmas genuinas (en desvíos estándar). Es el puntaje con el "
                "que se decide. Por defecto = punto EER de la validación cruzada. "
                "Por encima → más estricto. Por debajo → más permisivo."
            ),
        )

    if file1 and file2 and st.button("Verificar"):
        result = verify(file1, file2, st.session_state.token, threshold, tolerancia)

        if "puntaje" not in result:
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
            veredicto_hist = three_way_verdict(result["puntaje"], zona, threshold)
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
        puntaje = result["puntaje"]
        # El slider puede haber cambiado tras verificar: el veredicto se recalcula localmente
        # con el puntaje ya obtenido, sin volver a llamar a la API.
        veredicto = three_way_verdict(puntaje, zona, threshold)

        if veredicto == "genuina":
            st.success("✅ Las firmas son compatibles (clasificada como genuina).")
        elif veredicto == "dudosa":
            st.warning(
                "⚠️ Dudosa: requiere revisión pericial. El puntaje cae en la zona donde se "
                "solapan las firmas genuinas y las falsificaciones hábiles, por lo que el "
                "sistema no puede decidir con la tolerancia elegida."
            )
        else:
            st.error("❌ Las firmas no son compatibles (clasificada como falsificada).")
        if zona is None and abs(threshold - result["threshold_aplicado"]) > 1e-9:
            st.info(
                f"El umbral cambió de {result['threshold_aplicado']:.2f} (al verificar) a "
                f"{threshold:.2f}: el veredicto se recalculó con el mismo puntaje."
            )

        col_pun, col_sim, col_dist, col_thr = st.columns(4)
        col_pun.metric("Puntaje normalizado", f"{puntaje:.2f}")
        col_sim.metric("Similitud", f"{result['similitud']:.4f}")
        col_dist.metric("Distancia", f"{result['distancia']:.4f}")
        if zona is not None:
            col_thr.metric("Zona de duda", f"[{format_es(zona[0], 2)}; {format_es(zona[1], 2)})")
        else:
            col_thr.metric("Umbral", f"{threshold:.2f}")

        st.subheader("Posición del resultado")
        if ref is not None:
            dominio = score_domain(ref["genuine"], ref["skilled_forgery"], extra=(puntaje, threshold))
        else:
            dominio = None
        st.altair_chart(gauge_chart(puntaje, threshold, domain=dominio, zone=zona), use_container_width=True)

        st.subheader("Comparación con la validación cruzada")
        if ref is None:
            st.caption("No se pudo cargar la referencia del Exp 9a; se omite el gráfico de distribución.")
        else:
            genuine, skilled = ref["genuine"], ref["skilled_forgery"]
            st.altair_chart(
                distribution_chart(genuine, skilled, threshold, result=puntaje, zone=zona),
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
