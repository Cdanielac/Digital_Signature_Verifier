import streamlit as st
import requests

st.title("Verificación de Firmas - Prototipo")

file1 = st.file_uploader("Sube la primera firma", type=["png","jpg","jpeg"])
file2 = st.file_uploader("Sube la segunda firma", type=["png","jpg","jpeg"])
threshold = st.slider("Umbral de similitud", 0.0, 1.0, 0.8, 0.01)

if file1 and file2:
    files = {"file1": file1.getvalue(), "file2": file2.getvalue()}
    response = requests.post(
        "http://localhost:8000/verify/",
        files={"file1": (file1.name, file1, "image/png"),
               "file2": (file2.name, file2, "image/png")},
        params={"threshold": threshold}
    )
    result = response.json()
    st.write("**Resultado:**", result["resultado"])
    st.json(result)
