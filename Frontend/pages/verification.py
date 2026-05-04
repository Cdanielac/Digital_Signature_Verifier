import streamlit as st
from components.api_client import verify

st.title("Verificación de Firmas")

if "token" not in st.session_state or st.session_state.token is None:
    st.error("⚠️ Debes iniciar sesión primero.")
    st.stop()

file1 = st.file_uploader("Subir firma 1", type=["jpg", "jpeg", "png"])
file2 = st.file_uploader("Subir firma 2", type=["jpg", "jpeg", "png"])
threshold = st.slider("Umbral de similitud", 0.0, 1.0, 0.8)

if file1 and file2 and st.button("Verificar"):
    result = verify(file1, file2, st.session_state.token)
    st.json(result)
