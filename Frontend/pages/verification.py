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
    step=0.01,
    help="Threshold calibrado experimentalmente. Por encima → más estricto. Por debajo → más permisivo.",
)

if file1 and file2 and st.button("Verificar"):
    result = verify(file1, file2, st.session_state.token, threshold)
    st.json(result)
