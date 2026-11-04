import streamlit as st
from components.api_client import login, register
from components.branding import render_footer, render_header, render_hero, setup_page

setup_page()
render_header()
render_hero(
    "PROTOTIPO · RED NEURONAL SIAMESA",
    "¡Bienvenido!",
    "Ingresá o registrate para verificar si dos firmas pertenecen a la misma persona.",
)

if "token" not in st.session_state:
    st.session_state.token = None

tab1, tab2 = st.tabs(["Login", "Registro"])

with tab1:
    email = st.text_input("Email")
    password = st.text_input("Contraseña", type="password")
    if st.button("Ingresar", type="primary"):
        token = login(email, password)
        if token:
            st.session_state.token = token
            st.success("Login exitoso.")
            st.switch_page("pages/verification.py")
        else:
            st.error("Credenciales inválidas.")

with tab2:
    new_email = st.text_input("Nuevo Email")
    new_pass = st.text_input("Nueva Contraseña", type="password")
    if st.button("Registrar"):
        res = register(new_email, new_pass)
        st.success(f"Usuario {res['email']} registrado")

render_footer()
