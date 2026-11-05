"""Identidad visual Siamesa: assets, tema de Streamlit y módulo de marca."""

import os
import re
import tomllib
import unittest
import xml.etree.ElementTree as ET

ROOT = os.path.join(os.path.dirname(__file__), "..")
ASSETS = os.path.join(ROOT, "assets")
SVGS = ("siamesa_logo.svg", "siamesa_logo_navy.svg", "siamesa_icon.svg")


def _read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


class LogoAssetsTest(unittest.TestCase):
    def test_svgs_are_valid_xml_with_explicit_colors(self):
        for name in SVGS:
            with self.subTest(svg=name):
                text = _read("assets", name)
                root = ET.fromstring(text)
                self.assertTrue(root.tag.endswith("svg"))
                self.assertEqual(root.get("viewBox"), "10 30 180 140")
                self.assertNotIn("currentColor", text)
                self.assertNotIn("{{", text)
                self.assertTrue(root.get("aria-label") or root.find("{*}title") is not None)

    def test_logo_uses_brand_colors(self):
        light = _read("assets", "siamesa_logo.svg")
        self.assertIn("#0E8C7F", light)
        self.assertIn("#12233F", light)
        navy = _read("assets", "siamesa_logo_navy.svg")
        self.assertIn("#3FD1BE", navy)


class ThemeConfigTest(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, ".streamlit", "config.toml"), "rb") as f:
            self.config = tomllib.load(f)

    def test_theme_colors(self):
        theme = self.config["theme"]
        self.assertEqual(theme["primaryColor"], "#0E8C7F")
        self.assertEqual(theme["backgroundColor"], "#F5F6F8")
        self.assertEqual(theme["textColor"], "#12233F")

    def test_page_shell_hides_sidebar_nav_and_deploy_toolbar(self):
        self.assertIs(self.config["client"]["showSidebarNavigation"], False)
        self.assertEqual(self.config["client"]["toolbarMode"], "minimal")

    def test_font_files_exist_and_are_served(self):
        self.assertTrue(self.config["server"]["enableStaticServing"])
        faces = self.config["theme"]["fontFaces"]
        self.assertTrue(faces)
        for face in faces:
            url = face["url"]
            self.assertTrue(url.startswith("app/static/"), url)
            self.assertTrue(os.path.isfile(os.path.join(ROOT, "static", url[len("app/static/"):])), url)


class BrandingModuleTest(unittest.TestCase):
    def test_palette_matches_charts(self):
        from components import branding, charts

        self.assertEqual(branding.ACCENT, "#0E8C7F")
        self.assertEqual(charts.COLOR_GENUINA, branding.ACCENT)

    def test_header_embeds_logo_without_user_input(self):
        from components import branding

        html = branding.header_html()
        self.assertIn("Siamesa", html)
        self.assertIn("data:image/svg+xml;base64,", html)
        self.assertIsNone(re.search(r"<script", html, re.I))

    def test_footer_text(self):
        from components import branding

        html = branding.footer_html()
        self.assertIn("no reemplaza el dictamen de un perito calígrafo", html)
        self.assertIn("Carmen Daniela Correa", html)
        self.assertIn("FaCENA – UNNE", html)

    def test_render_functions_exist(self):
        from components import branding

        self.assertTrue(callable(branding.render_header))
        self.assertTrue(callable(branding.render_footer))
        self.assertTrue(callable(branding.setup_page))


class PagesSmokeTest(unittest.TestCase):
    def test_home_renders_with_brand_header_and_footer(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(ROOT, "home.py"), default_timeout=30).run()
        self.assertFalse(at.exception)
        html = " ".join(m.value for m in at.markdown)
        self.assertIn("siamesa-header", html)
        self.assertIn("perito calígrafo", html)

    def test_verification_without_login_keeps_branding(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(ROOT, "pages", "verification.py"), default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertIn("siamesa-header", " ".join(m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main()
