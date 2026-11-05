"""Identidad visual "Siamesa": paleta, logo, cabecera y pie compartidos por las páginas.

El tema base (colores, tipografía, radios) vive en `.streamlit/config.toml`; acá solo va lo
que el tema no puede expresar. Todo el HTML es estático: nunca se interpola texto del usuario.
"""

import base64
from pathlib import Path

import streamlit as st

NAVY = "#12233F"
ACCENT = "#0E8C7F"
ACCENT_TEXT = "#0B7468"  # acento sobre fondo claro (contraste AA)
ACCENT_ON_NAVY = "#3FD1BE"
INK_SECONDARY = "#4A5568"
BORDER = "#DDE1E7"
SURFACE_MUTED = "#F5F6F8"
INK_ON_NAVY = "#C9D2DE"  # texto secundario sobre la cabecera azul marino
ERROR_TEXT = "#B3261E"
ERROR_TINT = "#FDECEA"
SUCCESS_TINT = "#E3F5F2"
WARN_TEXT = "#8A5300"
WARN_TINT = "#FFF4DB"
WARN_BORDER = "#F3D9A4"
INFO_TEXT = "#1E4E9C"
INFO_TINT = "#EEF3FB"
INFO_BORDER = "#C9D7EE"
MONO = "font-family:'IBM Plex Mono', monospace;"

ASSETS = Path(__file__).resolve().parent.parent / "assets"
LOGO = ASSETS / "siamesa_logo.svg"
LOGO_NAVY = ASSETS / "siamesa_logo_navy.svg"
ICON = ASSETS / "siamesa_icon.svg"

PAGE_TITLE = "Siamesa – Verificación de firmas"
DISCLAIMER = (
    "Este prototipo es una herramienta de apoyo para el análisis pericial. "
    "Su resultado no reemplaza el dictamen de un perito calígrafo."
)

# CSS mínimo: solo lo que el tema no cubre (eyebrow, título numerado de tarjeta, pie).
# Se usan clases propias y el contenedor con borde (`st.container(border=True)`), no
# selectores de clases internas de Streamlit.
_CSS = f"""
<style>
[data-testid="stHeader"] {{ display:none; }}
[data-testid="stAppViewContainer"] {{ overflow-x:clip; }}
[data-testid="stMainBlockContainer"] {{ max-width:1120px; padding:0 32px 64px; }}
.siamesa-header, .st-key-session_header {{ box-sizing:border-box; width:100vw !important; max-width:100vw !important; min-height:76px;
  position:relative; left:50%; margin:-1rem 0 8px -50vw; background:{NAVY}; border-radius:0;
  padding:18px max(32px, calc(50vw - 528px)); align-items:center; }}
.siamesa-header {{ display:flex; gap:12px; }}
.siamesa-header img {{ height:40px; width:auto; }}
.siamesa-header span {{ color:#FFFFFF; font-size:24px; font-weight:800; letter-spacing:-0.5px; }}
.siamesa-eyebrow {{ font-family:'IBM Plex Mono', monospace; font-size:13px; letter-spacing:1px;
  color:{ACCENT_TEXT}; margin:24px 0 4px; }}
.siamesa-lead {{ font-size:18px; line-height:1.55; color:{INK_SECONDARY}; max-width:760px; }}
.siamesa-step {{ display:flex; align-items:center; gap:10px; font-size:19px; font-weight:700;
  color:{NAVY}; margin-bottom:8px; }}
.siamesa-step b {{ width:28px; height:28px; border-radius:14px; background:{NAVY}; color:#FFFFFF;
  font-size:14px; display:inline-flex; align-items:center; justify-content:center; }}
.siamesa-footer {{ border-top:1px solid {BORDER}; margin-top:32px; padding-top:16px;
  font-size:14px; color:{INK_SECONDARY}; }}
.siamesa-footer p {{ margin:0 0 6px; }}
.st-key-auth_card {{ background:#FFFFFF; border-radius:16px; padding:16px; }}
.st-key-auth_card {{ margin-top:24px; }}
.st-key-auth_card [data-testid="stElementContainer"]:has([data-testid="stButtonGroup"]),
.st-key-auth_card [data-testid="stButtonGroup"] {{ width:100%; }}
.st-key-auth_card [data-baseweb="input"] {{ background:#FFFFFF; border:1px solid #B8C0CC;
  border-radius:10px; min-height:46px; }}
.st-key-auth_card [data-baseweb="base-input"] {{ background:transparent; border-radius:10px; }}
.st-key-auth_card [data-testid="stButtonGroup"] [role="radiogroup"] {{ display:grid; grid-template-columns:1fr 1fr; width:100%;
  background:{SURFACE_MUTED}; border-radius:12px; padding:4px; gap:4px; }}
.st-key-auth_card [data-testid="stButtonGroup"] button {{ width:auto; min-width:0; min-height:44px; border:none;
  border-radius:9px; background:transparent; }}
.st-key-auth_card [data-testid="stButtonGroup"] button p {{ font-weight:600; color:{INK_SECONDARY}; }}
.st-key-auth_card [data-testid="stBaseButton-segmented_controlActive"] {{ background:#FFFFFF;
  box-shadow:0 1px 2px rgba(18,35,63,0.12); }}
.st-key-auth_card [data-testid="stBaseButton-segmented_controlActive"] p {{ font-weight:700; color:{NAVY}; }}
.st-key-auth_primary button {{ min-height:50px; font-weight:700; }}
.st-key-auth_secondary button {{ min-height:50px; font-weight:700; background:#FFFFFF;
  border:1px solid {NAVY}; color:{NAVY}; }}
.st-key-session_header > :nth-child(2) {{ margin-left:auto; flex:0 0 auto !important; width:auto !important; }}
.st-key-session_header [data-testid="stMarkdownContainer"], .st-key-session_header p {{ margin:0; }}
.st-key-session_header .siamesa-brand {{ display:flex; align-items:center; gap:12px; }}
.st-key-session_header .siamesa-brand img {{ height:40px; width:auto; }}
.st-key-session_header .siamesa-brand span {{ color:#FFFFFF; font-size:24px; font-weight:800;
  letter-spacing:-0.5px; }}
.st-key-session_header .siamesa-user {{ {MONO} font-size:14px; color:{INK_ON_NAVY}; }}
.st-key-logout_btn button {{ background:transparent; border:1px solid {ACCENT_ON_NAVY}; min-height:40px; }}
.st-key-logout_btn button p {{ color:#FFFFFF; font-weight:600; }}
.st-key-login_required button {{ min-height:44px; font-weight:700; }}
[data-testid="stTabs"] button[role="tab"] {{ min-height:44px; padding:0 18px; }}
[data-testid="stTabs"] button[role="tab"] p {{ font-size:16px; font-weight:600; }}
.st-key-decision_card, [class*="st-key-card_"] {{ background:#FFFFFF; border-radius:16px; padding:16px 20px; }}
[data-testid="stMainBlockContainer"] .st-key-upload_card_1,
[data-testid="stMainBlockContainer"] .st-key-upload_card_2 {{ padding-bottom:28px; }}
[data-testid="stMainBlockContainer"] .st-key-decision_card,
[data-testid="stMainBlockContainer"] [class*="st-key-card_"] {{ padding:20px 24px 28px; }}
.st-key-tolerancia_zona [role="radiogroup"] {{ gap:8px; flex-wrap:nowrap; }}
.st-key-tolerancia_zona label[data-baseweb="radio"] {{ margin:0; min-width:56px; min-height:44px; padding:0 12px; justify-content:center;
  border:1px solid #B8C0CC; border-radius:10px; background:#FFFFFF; }}
.st-key-tolerancia_zona label[data-baseweb="radio"] > div:first-child {{ display:none; }}
.st-key-tolerancia_zona label[data-baseweb="radio"] p {{ font-weight:700; }}
.st-key-tolerancia_zona label[data-baseweb="radio"]:has(input:checked) {{ border:2px solid {ACCENT}; background:{SUCCESS_TINT}; }}
.st-key-tolerancia_zona label[data-baseweb="radio"]:has(input:checked) p {{ color:{ACCENT_TEXT}; }}
.st-key-api_card [data-testid="stExpander"] {{ background:#FFFFFF; border-radius:16px; }}
.st-key-verify_btn button {{ min-height:52px; padding:0 32px; border-radius:12px; }}
.st-key-verify_btn button p {{ font-size:17px; font-weight:700; }}
.st-key-history_clear button {{ background:#FFFFFF; border:1px solid {ERROR_TEXT}; min-height:44px; }}
.st-key-history_clear button p {{ color:{ERROR_TEXT}; font-weight:700; }}
.st-key-history_go button {{ min-height:48px; padding:0 24px; font-weight:700; }}
.st-key-api_card summary {{ font-weight:700; min-height:28px; }}
</style>
"""


def _data_uri(path: Path) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def header_html() -> str:
    return (
        '<div class="siamesa-header">'
        f'<img src="{_data_uri(LOGO_NAVY)}" alt="Logo Siamesa">'
        "<span>Siamesa</span></div>"
    )


def footer_html() -> str:
    return (
        '<div class="siamesa-footer">'
        f"<p>{DISCLAIMER}</p>"
        "<p>Proyecto Final de Carrera · FaCENA – UNNE</p>"
        "<p>Carmen Daniela Correa · Orientador: Lic. Ariel Esteban Romero Garcia</p>"
        "</div>"
    )


def setup_page():
    """Configuración común de cada página: título, ícono, logo y CSS."""
    st.set_page_config(
        page_title=PAGE_TITLE, page_icon=str(ICON), layout="wide", initial_sidebar_state="collapsed"
    )
    st.markdown(_CSS, unsafe_allow_html=True)


def render_header():
    st.markdown(header_html(), unsafe_allow_html=True)


def brand_html() -> str:
    """Logo + nombre sin fondo propio, para la cabecera con sesión (que pone el fondo con CSS)."""
    return (
        '<div class="siamesa-brand">'
        f'<img src="{_data_uri(LOGO_NAVY)}" alt="Logo Siamesa"><span>Siamesa</span></div>'
    )


def render_hero(eyebrow: str, title: str, lead: str):
    st.markdown(f'<div class="siamesa-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="siamesa-lead">{lead}</p>', unsafe_allow_html=True)


def step_title(number: int, text: str):
    st.markdown(f'<div class="siamesa-step"><b>{int(number)}</b>{text}</div>', unsafe_allow_html=True)


def render_footer():
    st.markdown(footer_html(), unsafe_allow_html=True)
