import requests
import streamlit as st
from components.api_client import login, register
from components.branding import render_footer, render_header, render_hero, setup_page
from components.ui import banner_html, steps_html

setup_page()
render_header()

if "token" not in st.session_state:
    st.session_state.token = None

col_info, col_auth = st.columns([1.1, 1], gap="large")

with col_info:
    render_hero(
        "PROTOTIPO · RED NEURONAL SIAMESA",
        "¡Bienvenido!",
        "Ingresá o registrate para verificar si dos firmas pertenecen a la misma persona.",
    )
    st.markdown(steps_html(), unsafe_allow_html=True)

with col_auth.container(border=True, key="auth_card"):
    # Selector segmentado Ingresar / Registrarse; si se deselecciona se vuelve a "Ingresar".
    modo = st.segmented_control(
        "Acceso", ["Ingresar", "Registrarse"], default="Ingresar", key="auth_mode",
        label_visibility="collapsed",
    ) or "Ingresar"

    if modo == "Ingresar":
        email = st.text_input("Email", placeholder="nombre@ejemplo.com", key="login_email")
        password = st.text_input("Contraseña", type="password", key="login_pass")
        with st.container(key="auth_primary"):
            ingresar = st.button("Ingresar", type="primary", use_container_width=True)
        if ingresar:
            token = login(email, password)
            if token:
                st.session_state.token = token
                st.session_state.email = email
                st.switch_page("pages/verification.py")
            else:
                st.markdown(
                    banner_html("error", "Credenciales inválidas. Revisá el email y la contraseña."),
                    unsafe_allow_html=True,
                )
    else:
        new_email = st.text_input("Email", placeholder="nombre@ejemplo.com", key="reg_email")
        new_pass = st.text_input("Contraseña", type="password", key="reg_pass")
        with st.container(key="auth_secondary"):
            crear = st.button("Crear cuenta", use_container_width=True)
        if crear:
            # El backend devuelve el usuario creado ({"email": ...}) o un error ({"detail": ...}).
            try:
                res = register(new_email, new_pass)
                creado = isinstance(res, dict) and "email" in res
            except (requests.RequestException, ValueError):
                creado = False
            if creado:
                st.markdown(banner_html("success", "Usuario registrado. Ya podés ingresar."), unsafe_allow_html=True)
            else:
                st.markdown(
                    banner_html("error", "No se pudo crear la cuenta. Revisá los datos e intentá de nuevo."),
                    unsafe_allow_html=True,
                )

render_footer()
