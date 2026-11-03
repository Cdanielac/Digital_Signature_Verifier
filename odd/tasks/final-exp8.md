# Final prototype on Exp 8 with doubt zone

## Decision (user, 2026-11-03)
- The thesis closes with Exp 8 (raw similarity, threshold 0.668).
- Exp 9a + S-norm is reported as a preliminary result / future work: it was calibrated and
  evaluated on the same 5 folds, without an independent held-out set, and its final model
  was trained without a recorded log.
- The doubt zone stays in the app, calibrated on Exp 8 out-of-fold raw similarities.
- Exp 9 / S-norm work is preserved: branch `feature/exp9-snorm`, tag `exp9-snorm-preliminar`,
  models in `Model/models/exp9/` (gitignored, also on Drive).

## Keep (corrections, not Exp 9)
Fold-order fix (`Model/src/folds.py`), app normalizer (notebook cell 4 + lighting
correction), charts, history tab, doubt zone logic, Exp 9 training flags and
`compare_experiments.py` as tooling.

## Change
- Backend serves `weights/siamese_resnet_final.pth` (Exp 8), decides on raw similarity,
  threshold 0.668; no cohort / S-norm in the decision path.
- Reference scores regenerated from Exp 8 fold models (correct folds), raw similarity.
- Doubt zone from raw similarity distributions (expected at 10 %: about [0.63, 0.71)).
- Frontend back to similarity units (slider 0-1, default 0.668); texts refer to Exp 8.
- EXPERIMENTS.md: Exp 9 results and S-norm documented as preliminary, with pointers.

## Tasks
- [x] F0 Preserve Exp 9 work: rename branch to `feature/exp9-snorm`, tag
      `exp9-snorm-preliminar`, create `feature/final-exp8`. Route: inline.
- [x] F1 Reference script (raw similarity, Exp 8 fold models) + JSON. Route: delegated writer.
      Commit a0cb7e6. RED: ModuleNotFoundError build_reference_scores; GREEN 18 Model tests. Oracles: per-fold skilled AUC mean 0.7994, overall 0.8471; pooled skilled AUC 0.7748 / EER 0.2956; FAR 0.3257 / FRR 0.2729 at 0.668; zone 10 % [0.628, 0.713).
- [x] F2 Backend on Exp 8 raw similarity + doubt zone. Route: delegated writer.
      Commit 52e23e5. RED: 1 failure + 5 errors in Backend tests; GREEN 34 tests. persona26 check: genuina_01 vs falsa_03 sim 0.6867 dudosa; genuina_02 vs genuina_05 sim 0.7073 dudosa (zone [0.6282, 0.7126]).
- [x] F3 Frontend in similarity units. Route: delegated writer.
      Commit 763a5d7. RED: 20 failures + 7 errors; GREEN 51 tests incl. AppTest (0.70 zone on -> dudosa, 0.80 genuina, 0.55 falsificada, 0.67 zone off -> genuina).
- [x] F4 EXPERIMENTS.md Exp 9 preliminary section. Route: delegated writer.
      Commit 8348e5d.
