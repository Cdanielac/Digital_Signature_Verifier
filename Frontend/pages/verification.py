import base64

import streamlit as st
from components.api_client import verify

st.title("Verificación de Firmas")

if "token" not in st.session_state or st.session_state.token is None:
    st.error("⚠️ Debes iniciar sesión primero.")
    st.stop()

file1 = st.file_uploader("Subir firma 1", type=["jpg", "jpeg", "png"])
file2 = st.file_uploader("Subir firma 2", type=["jpg", "jpeg", "png"])

# Threshold default 0.668 = punto óptimo del EER calibrado en 5-fold CV (Exp6).
# Subir el slider hace al sistema más estricto (rechaza más firmas como falsas).
# Bajar el slider hace al sistema más permisivo (acepta más firmas como genuinas).
threshold = st.slider(
    "Umbral de similitud (default = punto EER óptimo)",
    min_value=0.0,
    max_value=1.0,
    value=0.668,
    step=0.001,
    format="%.3f",
    help="Threshold calibrado experimentalmente. Por encima → más estricto. Por debajo → más permisivo.",
)

if file1 and file2 and st.button("Verificar"):
    result = verify(file1, file2, st.session_state.token, threshold)

    if "similitud" not in result:
        st.error(f"❌ Error en la verificación: {result.get('detail', result)}")
        st.stop()

    if result["es_genuina"]:
        st.success("✅ Las firmas son compatibles (clasificada como genuina).")
    else:
        st.error("❌ Las firmas no son compatibles (clasificada como falsificada).")

    col_sim, col_dist, col_thr = st.columns(3)
    col_sim.metric("Similitud", f"{result['similitud']:.4f}")
    col_dist.metric("Distancia", f"{result['distancia']:.4f}")
    col_thr.metric("Umbral aplicado", f"{result['threshold_aplicado']:.3f}")

    # Imagen original cargada vs. imagen normalizada que efectivamente recibe el modelo.
    st.subheader("Imágenes analizadas")
    st.caption(
        "El modelo compara las versiones normalizadas: escala de grises, fondo blanco, "
        "recorte al trazo y ajuste a 300×200, el mismo formato del dataset de entrenamiento."
    )
    for label, upload, key in (
        ("Firma 1", file1, "imagen_normalizada_1"),
        ("Firma 2", file2, "imagen_normalizada_2"),
    ):
        col_orig, col_norm = st.columns(2)
        col_orig.image(upload.getvalue(), caption=f"{label} — original")
        col_norm.image(base64.b64decode(result[key]), caption=f"{label} — normalizada")

    with st.expander("Respuesta completa de la API"):
        st.json({k: v for k, v in result.items() if not k.startswith("imagen_normalizada")})
