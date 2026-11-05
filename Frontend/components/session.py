"""Sesión de la interfaz: cabecera con email y "Cerrar sesión", cierre de sesión y tarjeta de login requerido."""

import html

import streamlit as st

from components.branding import brand_html
from components.ui import message_card_html


def is_authenticated() -> bool:
    return st.session_state.get("token") is not None


def clear_session(state) -> None:
    """Borra todo el estado de la sesión: token, email, resultado, historial, cargas y controles."""
    for key in list(state.keys()):
        del state[key]


def render_session_header() -> None:
    """Cabecera azul marino con el email (mono, escapado) y el botón "Cerrar sesión"."""
    email = html.escape(str(st.session_state.get("email") or ""))
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                      key="session_header"):
        st.markdown(brand_html(), unsafe_allow_html=True)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f'<span class="siamesa-user">{email}</span>', unsafe_allow_html=True)
            if st.button("Cerrar sesión", key="logout_btn"):
                clear_session(st.session_state)
                st.switch_page("home.py")


def render_login_required() -> None:
    """Tarjeta "Necesitás iniciar sesión" con la acción para volver al ingreso."""
    with st.container(key="login_required"):
        st.markdown(
            message_card_html(
                "login", "Necesitás iniciar sesión",
                "Para verificar firmas primero tenés que ingresar con tu cuenta.",
            ),
            unsafe_allow_html=True,
        )
        if st.button("Ir a ingresar", type="primary"):
            st.switch_page("home.py")
