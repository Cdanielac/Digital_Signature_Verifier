# Visual identity "Siamesa" (colors, typography, logo)

## Objective
Apply the chosen design (option 4 "Siamesa" + web mockup "Inicio / Verificar") to the
Streamlit frontend: palette, typography and the Siamesa logo. Behavior stays unchanged.

## Source
`PFC/Experimentos/Propuestas de logo – Verificación de firmas con IA.html` (bundled page,
unpacked in the session scratchpad). Chosen: "Opción 4 · Similitud (Siamesa)".

## Design tokens
- Navy (header, headings, text): `#12233F`; hover `#0B1629`.
- Page background `#F5F6F8`; cards `#FFFFFF`, border `#DDE1E7`, dropzone border `#B8C0CC`, subtle bg `#FAFBFC`.
- Secondary text `#4A5568`.
- Accent (primary buttons, similarity bar): `#0E8C7F`; accent text on light `#0B7468`;
  accent on navy `#3FD1BE`; success tint background `#E3F5F2`.
- Fonts: Manrope 500-800 (body/headings), IBM Plex Mono 400/500 (eyebrow labels, metadata).
- Radius: cards 16px, controls 10-12px.
- Logo: two overlapping circles (stroke = currentColor) with the lens-shaped intersection
  filled with the accent and a check mark inside. viewBox "10 30 180 140".
  Lens path `M100 55.1 A50 50 0 0 1 100 144.9 A50 50 0 0 1 100 55.1 Z`, circles at
  (78,100) and (122,100) r=50, check `M88 101 L97 111 L113 89`.

## Scope
- In: Streamlit theme, logo asset and placement, page header/hero texts, footer with
  disclaimer and authorship, chart palette harmonized with the identity.
- Out: new pages (the mockup nav "Métricas" / "Acerca del proyecto" is not implemented),
  backend changes, verdict logic.

## TDD
Mode: on (session/project configuration, Strict TDD). Runner: stdlib `unittest`
from `Frontend/` (`python -m unittest discover -s tests`). Baseline: 51 tests OK.

## Tasks
- [x] V1 Theme + logo + typography + header/footer + chart palette. Route: delegated writer
      (writer trigger: config, assets, home, verification, charts, tests = 2+ non-trivial files).
- [x] V2 Compact upload cards with preview + result card matching the mockup. Route: delegated writer
      (writer trigger: verification page + branding/result module + tests).

- [x] V7 Browser review fixes (shell, header, login inputs, decision card, pluralized pills, verify button).
      Route: delegated writer (writer trigger: branding, config, tests).

## Delivery
Strategy: ask-on-risk. Forecast under 400 authored lines (fonts/svg are assets).

## Evidence V1
- RED: `python -m unittest discover -s tests` (Frontend) -> Ran 59, FAILED (errors=10): missing
  assets/SVGs, `.streamlit/config.toml` and `components.branding`.
- GREEN: same command -> Ran 61 tests, OK (51 baseline + 10 new in `tests/test_branding.py`).
- Theme options verified (context7 + installed Streamlit 1.49 config template): primaryColor,
  backgroundColor, secondaryBackgroundColor, textColor, linkColor, borderColor, baseRadius, font,
  headingFont, codeFont, `[theme.sidebar]`, `[[theme.fontFaces]]`, `server.enableStaticServing`.
- Manrope served locally (`static/fonts/`); IBM Plex Mono via Google Fonts URL with monospace fallback.
- Commit: `feat(frontend): identidad visual Siamesa (paleta, tipografía y logo)` (see `git log`).

## Evidence V2
- RED: `python -m unittest discover -s tests` (Frontend) -> Ran 62, FAILED (failures=6, errors=1):
  missing `components.result_card`/`upload_preview`, AppTests still on st.success/warning/error.
- GREEN: same command -> Ran 71 tests, OK (61 + 10 new; 6 AppTests rewritten to assert card content).
- Cards: `st.container(border=True, key="upload_card_N")`, collapsed uploader label, PIL-decoded PNG
  preview (200px box, object-fit contain) as data URI; file name escaped with `html.escape`.

## V3 Distribution chart fixes (user report: "el espacio del gráfico queda en blanco, carga la regla pero no la imagen")
- [x] V3 Precompute KDE in Python (`density_curves`, Scott/Silverman bandwidth as in Vega) instead of
      Vega `transform_density`; areas with `stack=None` (they were stacked: the genuine area showed
      genuine + skilled). Route: inline (one module + its tests).
      RED: `python -m unittest tests.test_charts` -> ImportError density_curves. GREEN: Frontend 77 tests OK.
      Offline render (vl-convert) confirms areas now match their lines. Blank-in-browser cause not
      reproduced locally; the client-side density transform was the only part not drawn.

## Web views (Claude Design canvas "Siamesa – Logo y vistas de la web")
Source: artifact `fe792281-94ac-4714-a6e4-b91b05960df0`, boards Web-Ingreso, Web-Verificacion,
Web-Historial and Web-Estados. Web-Inicio predates them and is superseded by Web-Verificacion.
The verdict logic and the API contract stay unchanged; real data replaces every mock value.

Out of scope: "Métricas" and "Acerca del proyecto" nav; the demo-only "Ver ejemplo con datos"
button (would show fabricated verifications); hardcoded FAR/FRR tables and CV counts of the
mockup (real reference data is used); the slider stays at 0-1 and the gauge keeps `score_domain`
instead of the fixed 0,45-0,90 of the mockup.

Delivery: running forecast ~700 authored lines, above the budget. Strategy ask-on-risk, chain
strategy `feature-branch-chain` (user, 2026-11-05): `feature/visual-identity` is the feature
branch and each task below is one slice. Push and PR remain user decisions.

- [x] V4 Shared UI primitives, login/register view, session header with "Cerrar sesión", login-required card.
      Route: delegated writer (writer trigger: branding, home, verification, tests).
- [x] V5 Verification view: decision card, section cards, images grid, overlay card, API details, system messages.
      Route: delegated writer (writer trigger: verification page, charts/branding, tests).
- [x] V6 History view: count pills, HTML table with verdict badges, empty state, danger button.
      Route: delegated writer (writer trigger: history, verification page, tests).

## Evidence V4
- Route: delegated writer (writer trigger: branding, home, session/ui modules, verification page, tests).
- RED: `python -m unittest discover -s tests` (Frontend) -> Ran 92, FAILED (failures=5, errors=10):
  missing `components.ui`/`components.session`, home still on `st.tabs`, no session header.
- GREEN: same command -> Ran 100 tests, OK (77 baseline + 23 new in `tests/test_ui.py` and `tests/test_session.py`).
- Home: two columns, `st.segmented_control` (key `auth_mode`) as the Ingresar/Registrarse selector, tinted
  banners. Register succeeds only when the API answers a dict with `email`; error dicts and
  `requests.RequestException`/`ValueError` show "No se pudo crear la cuenta..." (copy not in the design).
- Session header: `st.container(horizontal=True, key="session_header")` with the email escaped via
  `html.escape` and `logout_btn`; logout clears the whole `st.session_state` and switches to `home.py`.
- AppTest quirk: `ButtonGroup` single mode needs `set_value([x])` before every interaction.

## Evidence V5
- Route: delegated writer (writer trigger: verification page, charts/branding/ui, tests).
- RED: `python -m unittest discover -s tests` (Frontend) -> Ran 117, FAILED (failures=11, errors=6):
  missing `ui.section_title_html`/`distribution_header_html`/`overlay_text_html`, `overlay.hex_color`,
  `distribution_chart(legend=)`, and the new page behavior.
- GREEN: same command -> Ran 118 tests, OK (100 + 18 new; 1 test rewritten: zone-unavailable caption -> amber note).
- Decision card with visible helper copy (no `help` tooltips), keys kept (`zona_duda`, `tolerancia_zona`);
  tolerance radio restyled as pills via CSS scoped to `.st-key-tolerancia_zona`; "Verificar firmas" always
  shown and disabled until both files load; API errors persist as `last_error` and render an escaped card.
- Distribution legend uses `len(genuine)`/`len(skilled)` from the reference; overlay legend colors come from
  `components/overlay.py` (the "coinciden" color is the multiply of both strokes, not the mock's #1F2937).
- Not verified visually (no browser available): the CSS-only pill and card styling.

## Evidence V6
- Route: delegated writer (writer trigger: history module, verification page, branding, tests).
- RED: `python -m unittest discover -s tests` (Frontend) -> Ran 117, FAILED (failures=2, errors=4):
  missing `history_counts`/`history_header_html`/`history_table_html`/`history_empty_html` and the page still on `st.dataframe`.
- GREEN: same command -> Ran 129 tests, OK (118 + 11 new).
- History: pills, escaped HTML table with verdict badges (Coinciden / Dudosa / No coinciden), decimal comma via
  `format_es`, red outlined `history_clear` button, empty state with muted logo and "Ir a verificar"
  (`st.switch_page("pages/verification.py")`; tabs cannot be switched programmatically, so the page reloads on the
  first tab). "Ver ejemplo con datos" omitted.
- Smoke: `streamlit run home.py --server.headless true --server.port 8765` -> HTTP 200, `/_stcore/health` ok; process stopped.

## Evidence V7
- RED: `python -m unittest discover -s tests` (Frontend) -> Ran 132, FAILED (failures=4, errors=1): `[client]` config keys,
  pill pluralization, email rendered as markdown (autolinked).
- GREEN: same command -> Ran 132 tests, OK.
- Fixes: `[client] showSidebarNavigation=false`, `toolbarMode="minimal"`; `layout="wide"` + 1120px content column; `st.logo`
  removed (the header carries the logo); full-bleed navy band for both headers; email via `st.html` (no autolink);
  login inputs 1px #B8C0CC / 46px / radius 10; segmented control as a 2-column grid; tolerance pill CSS no longer matches
  the group label; verify button 52px/17px; cards with more bottom padding; singular/plural pills.
- Browser (Edge via Playwright, fake API on 8799, app on 8771): history table shows "Veredicto" at 1280px without scroll;
  login -> `/verification` -> "Cerrar sesión" -> `/` works with the sidebar hidden (0 sidebar nodes).
- Not fixed: uploader still says "Drag and drop file here" / "Browse files" (no locale option in Streamlit 1.49).


## V8 Overlay alignment (user request 2026-11-06: photos taken at different angles do not overlap)
- [x] V8 Align signature 2 to signature 1 (rotation, scale, translation) before the overlay. Route: inline
      (one module, its tests, a one-line page wiring and the card text; no writer trigger).
      Root cause: the backend normalizer already centers each signature on its bounding box, so centering
      alone does not help; a rotated signature also gets a larger bounding box and is scaled down.
      Approach: `components/overlay.py::align_signature` with numpy + PIL only (no OpenCV in the frontend).
      Centroid and scale from ink moments; angle by maximizing the overlap of blurred strokes over
      -45..45° (3° steps, plus the principal-axis estimate) refined to 0.5°, at half resolution.
      Display only: the model still compares the unaligned images (changing the normalizer would
      invalidate the Exp 8 metrics). The card states the applied angle and scale and says so.
      RED: `python -m unittest tests.test_overlay_alignment` -> ImportError align_signature; overlay text
      and page tests failed (failures=1, errors=3). GREEN: Frontend `python -m unittest discover -s tests`
      -> Ran 143 tests, OK. One test premise was wrong (a wide synthetic signature rotated 20° stays
      width-bound, scale ~0.98) and was replaced by a direct 70 % scale test; the code was unchanged.
      Browser (Edge, fake API returning signature 2 rotated 15°): card reports "se giró 15,0° en sentido
      horario y se escaló ×0,98", strokes overlap. Not yet checked with real photos.
- [x] V8.1 Overlay no longer cuts strokes (user report 2026-11-06: "está recortando demás", persona26
      genuina_02 vs genuina_03 / falsa_03). Route: inline (same module and tests).
      Root cause: V8 warped signature 2 into the fixed 300x200 canvas of signature 1, so strokes that
      ended outside it after rotation/scale were lost (genuina_03 is scaled x1.32 and rotated 11.5°).
      Fix: `aligned_pair` draws both on a common canvas grown to contain the transformed ink bounding
      box of signature 2 (8 px margin only on overflowing sides); the page uses it.
      RED: new `AlignedPairTest` -> ImportError aligned_pair. The first ink test had a 10 % tolerance that
      would not catch the real 6 % loss; tightened to 3 % with a premise check that the fixed canvas
      loses ink in that case. GREEN: Frontend `python -m unittest discover -s tests` OK.
      Persona26 (local photos, not committed): canvas 345x210 (falsa_03) and 413x346 (genuina_03), no
      strokes cut. Observed, not changed: the backend normalizer keeps two isolated noise specks in
      genuina_03 (contours > MIN_CONTOUR_AREA=10), which enlarge its bounding box, leave wide white
      margins in the normalized image fed to the model, and grow the overlay canvas.
