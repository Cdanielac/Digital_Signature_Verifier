"""Home (ingreso/registro), cabecera de sesión, cierre de sesión y tarjeta de login requerido."""

import os
import unittest
from unittest import mock

from streamlit.testing.v1 import AppTest

ROOT = os.path.join(os.path.dirname(__file__), "..")
HOME = os.path.join(ROOT, "home.py")
VERIFICATION = os.path.join(ROOT, "pages", "verification.py")


def _home():
    return AppTest.from_file(HOME, default_timeout=30).run()


def _html(at):
    # Markdown y elementos st.html (la cabecera de sesión usa st.html para que el email no se autoenlace).
    return " ".join([m.value for m in at.markdown] + [h.proto.body for h in at.get("html")])


def _registro(at):
    _modo_registro(at)
    return at.run()


def _modo(at, modo):
    # AppTest espera una lista aun en modo simple y devuelve el valor como str: hay que
    # fijarlo antes de cada interacción posterior para que serialice bien el estado.
    at.button_group(key="auth_mode").set_value([modo])


def _modo_registro(at):
    _modo(at, "Registrarse")


class HomeLayoutTest(unittest.TestCase):
    def test_welcome_copy_and_steps(self):
        at = _home()
        self.assertFalse(at.exception)
        html = _html(at)
        self.assertIn("¡Bienvenido!", " ".join(t.value for t in at.title) + html)
        self.assertIn("Cargá dos firmas", html)
        self.assertIn("Recibís un veredicto", html)

    def test_login_fields_and_button(self):
        at = _home()
        self.assertEqual([t.label for t in at.text_input], ["Email", "Contraseña"])
        self.assertEqual([b.label for b in at.button], ["Ingresar"])
        self.assertEqual(at.button[0].proto.type, "primary")

    def test_register_mode_shows_create_account(self):
        at = _registro(_home())
        self.assertEqual([t.label for t in at.text_input], ["Email", "Contraseña"])
        self.assertEqual([b.label for b in at.button], ["Crear cuenta"])


class LoginTest(unittest.TestCase):
    def test_failed_login_shows_banner(self):
        at = _home()
        at.text_input(key="login_email").set_value("a@b.com")
        at.text_input(key="login_pass").set_value("mala")
        _modo(at, "Ingresar")
        with mock.patch("components.api_client.login", return_value=None), \
                mock.patch("streamlit.switch_page") as switch:
            at.button[0].click().run()
        self.assertIn("Credenciales inválidas. Revisá el email y la contraseña.", _html(at))
        switch.assert_not_called()
        self.assertIsNone(at.session_state["token"])

    def test_successful_login_stores_token_and_email_and_navigates(self):
        at = _home()
        at.text_input(key="login_email").set_value("daniela@unne.edu.ar")
        at.text_input(key="login_pass").set_value("clave")
        _modo(at, "Ingresar")
        with mock.patch("components.api_client.login", return_value="tok"), \
                mock.patch("streamlit.switch_page") as switch:
            at.button[0].click().run()
        self.assertEqual(at.session_state["token"], "tok")
        self.assertEqual(at.session_state["email"], "daniela@unne.edu.ar")
        switch.assert_called_once_with("pages/verification.py")


class RegisterTest(unittest.TestCase):
    def _crear(self, respuesta=None, error=None):
        at = _registro(_home())
        at.text_input(key="reg_email").set_value("nuevo@x.com")
        at.text_input(key="reg_pass").set_value("clave")
        target = mock.Mock(return_value=respuesta, side_effect=error)
        _modo_registro(at)
        with mock.patch("components.api_client.register", target):
            at.button[0].click().run()
        return at

    def test_successful_register(self):
        at = self._crear({"id": "1", "email": "nuevo@x.com", "role": "user"})
        self.assertIn("Usuario registrado. Ya podés ingresar.", _html(at))

    def test_failed_register_does_not_claim_success(self):
        at = self._crear({"detail": "Email ya registrado"})
        html = _html(at)
        self.assertNotIn("Usuario registrado", html)
        self.assertIn("No se pudo crear la cuenta", html)
        self.assertEqual(len(at.exception), 0)

    def test_register_network_error_is_handled(self):
        import requests

        at = self._crear(error=requests.ConnectionError("sin red"))
        self.assertNotIn("Usuario registrado", _html(at))
        self.assertIn("No se pudo crear la cuenta", _html(at))
        self.assertEqual(len(at.exception), 0)


class SessionHeaderTest(unittest.TestCase):
    def _page(self, email="daniela@unne.edu.ar"):
        at = AppTest.from_file(VERIFICATION, default_timeout=30)
        at.session_state["token"] = "t"
        at.session_state["email"] = email
        return at

    def _run(self, at):
        import streamlit as st

        st.cache_data.clear()
        with mock.patch("components.api_client.get_reference_scores", side_effect=RuntimeError("x")):
            return at.run()

    def test_header_shows_email_and_logout(self):
        at = self._run(self._page())
        self.assertFalse(at.exception)
        self.assertIn("daniela@unne.edu.ar", _html(at))
        self.assertIn("Cerrar sesión", [b.label for b in at.button])

    def test_email_is_plain_text_not_a_link(self):
        html = _html(self._run(self._page()))
        self.assertIn("daniela@unne.edu.ar", html)
        self.assertNotIn("mailto:", html)
        self.assertNotRegex(html, r"<a[ >]")
        # st.html no pasa por el Markdown de Streamlit, que autoenlaza los emails.
        self.assertTrue(any("daniela@unne.edu.ar" in h.proto.body for h in self._run(self._page()).get("html")))

    def test_email_is_escaped(self):
        at = self._run(self._page('<img src=x onerror="a()">@x.com'))
        html = _html(at)
        self.assertNotIn("<img src=x", html)
        self.assertIn("&lt;img src=x", html)

    def test_logout_clears_session_and_returns_home(self):
        at = self._page()
        at.session_state["last_result"] = {"x": 1}
        at.session_state["history"] = [{"a": 1}]
        at = self._run(at)
        with mock.patch("streamlit.switch_page") as switch, \
                mock.patch("components.api_client.get_reference_scores", side_effect=RuntimeError("x")):
            at.button(key="logout_btn").click().run()
        switch.assert_called_once_with("home.py")
        for key in ("token", "email", "last_result", "history"):
            self.assertNotIn(key, at.session_state)

    def test_clear_session_removes_uploader_and_widget_state(self):
        from components import session

        state = {"token": "t", "email": "e", "uploader_1": object(), "uploader_2": object(),
                 "zona_duda": True, "history": [1]}
        session.clear_session(state)
        self.assertEqual(state, {})


class LoginRequiredTest(unittest.TestCase):
    def test_card_replaces_error(self):
        at = AppTest.from_file(VERIFICATION, default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        html = _html(at)
        self.assertIn("Necesitás iniciar sesión", html)
        self.assertIn("Para verificar firmas primero tenés que ingresar con tu cuenta.", html)
        self.assertEqual([b.label for b in at.button], ["Ir a ingresar"])

    def test_action_goes_to_home(self):
        at = AppTest.from_file(VERIFICATION, default_timeout=30).run()
        with mock.patch("streamlit.switch_page") as switch:
            at.button[0].click().run()
        switch.assert_called_once_with("home.py")


if __name__ == "__main__":
    unittest.main()
