# Doubt zone (three-way verdict)

## Objective
Replace the forced genuine/forged answer for ambiguous scores with a third verdict,
"dudosa: requiere revisión pericial", consistent with the prototype's decision-support role.

## Definition (user decision 2026-11-01: default tolerance 10 %)
From the out-of-fold S-norm reference scores (`Backend/app/reference/reference_scores.json`):
- upper edge `hi` = quantile(skilled_forgery, 1 - tol)  -> at most tol of skilled forgeries above it
- lower edge `lo` = quantile(genuine, tol)              -> at most tol of genuine below it
- verdict: puntaje >= hi -> genuina; puntaje < lo -> falsificada; otherwise dudosa.
- if lo >= hi (no overlap) there is no zone: binary verdict at the threshold.
numpy default (linear) quantiles. Tolerances offered in the UI: 5, 10, 15, 20 %.

Measured on CV reference (1125 genuine, 875 skilled):
| tol | zone | doubtful genuine / skilled |
|---|---|---|
| 5 % | [1.17, 3.30) | 62 % / 59 % |
| 10 % | [1.53, 2.85) | 45 % / 41 % |
| 15 % | [1.76, 2.63) | 31 % / 29 % |
| 20 % | [1.91, 2.44) | 18 % / 18 % |

## Tasks
- [x] D1 (349931b) Backend: pure doubt-zone + three-way verdict functions; API returns `veredicto`,
      `zona_duda` [lo, hi] and `tolerancia` (default 0.10, optional query param); keeps
      `es_genuina` (binary at threshold) for compatibility. Tests.
- [x] D2 (5d4da20) Frontend: "Zona de duda" toggle (default on) + tolerance selector; when on, the
      verdict is three-way (amber banner for dudosa) and the threshold slider is not used;
      when off, current binary behavior with the slider. Gauge and distribution chart shade
      the zone. History "Veredicto" shows three values. Tests.
Route: one delegated writer (writer trigger: backend + frontend, 6+ files).

## Evidence
- D1 (349931b): RED observed (missing app.services.decision, route accepted tolerancia=0); GREEN
  Backend 40 tests OK. Oracle edges for 5/10/15/20 % match the real JSON. Direct call
  persona26 genuina_01 vs falsa_03: puntaje 2.2005, veredicto dudosa, zona_duda [1.5314, 2.849].
- D2 (5d4da20): RED observed (components.decision missing); GREEN Frontend 50 tests OK (incl. AppTest
  smoke: 2.2005 -> Dudosa zone on / genuina zone off; 3.5 genuina; 1.0 falsificada; reference
  failure -> binary fallback). Model tests 16 OK.
