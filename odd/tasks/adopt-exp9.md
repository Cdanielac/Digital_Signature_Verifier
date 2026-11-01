# Adopt Exp 9a as the final thesis result

## Objective
Replace Exp 8 with Exp 9a (`--all-skilled`) as the final model of the prototype and the thesis.

## Why
Exp 9a vs Exp 8 on identical test pairs (RTX 4050 run, correct folds):
AUC 0.8470 -> 0.8608, EER 0.2282 -> 0.2087, skilled-only AUC 0.7994 -> 0.8163,
skilled-only EER 0.2676 -> 0.2525. Better in 4 of 5 folds (fold 5 slightly worse).
Paired test over 5 folds p ~ 0.08: "consistent improvement", not "significant".
Decision: user adopted Exp 9a on 2026-10-31.

## Constraints
- Branch `feature/adopt-exp9` = `feature/frontend-charts` + merge of `feature/exp9`.
- Exp 8 artifacts stay untouched (`Model/models/Models/`).
- Threshold: mean of the Exp 9a CV EER thresholds (training log: -0.5994, -0.5488,
  -0.5133, -0.7545, -0.4852) -> distance 0.5802 -> similarity 0.710 (same method as Exp 8).
- TDD enabled; runner stdlib unittest.

## Tasks
- [x] A0 Merge `feature/exp9` into `feature/adopt-exp9` (bd69c87). Route: inline.
- [x] A1 Fix fold assignment for zero-padded folders (cf8c7c5): `Model/src/folds.py`,
      used by main.py, compare_experiments.py, build_reference_scores.py, train_final.py.
      Evidence: local compare reproduces Exp 8 per-fold AUCs (mean 0.8471 vs 0.8470 remote).
      Route: inline (one helper + call-site swaps).
- [x] A2 Exp 9a fold models + final model in `Model/models/exp9/` (from Drive; final.pth hash differs from Exp 8; train_final log not provided).
- [x] A3 Exp 9a final model received (`siamese_resnet_final.pth`); training options unverified (no log).
- [x] A4 App serves Exp 9a final model, threshold 0.710 (a5bd543). Route: inline.
      Tests: Backend 16 OK (new test_threshold, RED->GREEN), Frontend 23 OK.
- [x] A5 reference_scores.json regenerated with Exp 9a fold models, correct folds (a89fb97).
- [x] A6 App normalizer re-validated on correct folds, Exp 9a fold models, identical pairs
      (cohort = dataset images). Skilled-only per-fold AUC / pooled AUC / pooled EER; all-neg AUC / EER:
      dataset+S-norm 0.8208 / 0.7948 / 0.2890; 0.8469 / 0.2383 (reference)
      app+S-norm     0.8156 / 0.7927 / 0.2800; 0.8445 / 0.2375
      celda4+S-norm  0.8159 / 0.7886 / 0.2925; 0.8419 / 0.2458 (no lighting correction)
      Script: session scratchpad validate_normalizer.py. Route: inline.
- [ ] A7 Thesis text: Exp 9 section, Table 10, Cap. 5, Resumen; fix leaky figures given
      earlier (skilled EER ~0.26 paragraph, FAR/FRR 36.5/21.2).

## Invalidated earlier evidence (fold leakage, padded folder names)
- Local Exp 8 AUC 0.871 / skilled 0.822; normalizer validation 0.869 vs 0.871 vs 0.846;
  reference_scores.json and FAR 36.5 % / FRR 21.2 %; "skilled EER ~0.26".

## Open finding (2026-10-31): calibration stability
Pooling the out-of-fold skilled-only scores of the 5 fold models (one global threshold):
- Exp 8: pooled AUC 0.776, pooled EER 0.295 at similarity 0.672; at 0.668 FAR 32.6 % / FRR 27.3 %.
- Exp 9a: pooled AUC 0.745, pooled EER 0.316 at similarity 0.724; at 0.710 FAR 40.9 % / FRR 25.6 %.
Per-fold discrimination favors Exp 9a, but its similarity scale varies more between models
(Sim@EER std 0.048 vs 0.025), so a single fixed threshold is less reliable.
persona26 (unseen): neither final model separates forgeries (GG 0.705 vs GF 0.711 for Exp 9a).
Decision pending with the user: keep Exp 9a or revert to Exp 8.
