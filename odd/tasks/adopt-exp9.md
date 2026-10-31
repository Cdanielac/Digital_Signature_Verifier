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
- [ ] A2 Get Exp 9a fold models into `Model/models/exp9/` (user download from Drive).
- [ ] A3 Train the Exp 9a final model (`train_final.py --all-skilled --epochs 7`), RTX 4050.
- [ ] A4 Backend: load Exp 9a final weights; default threshold 0.710 (backend, route,
      frontend slider, docs). Route: TBD.
- [ ] A5 Regenerate `reference_scores.json` with Exp 9a fold models and correct folds.
- [ ] A6 Re-validate the app normalizer on correct folds (previous numbers were leaky).
- [ ] A7 Thesis text: Exp 9 section, Table 10, Cap. 5, Resumen; fix leaky figures given
      earlier (skilled EER ~0.26 paragraph, FAR/FRR 36.5/21.2).

## Invalidated earlier evidence (fold leakage, padded folder names)
- Local Exp 8 AUC 0.871 / skilled 0.822; normalizer validation 0.869 vs 0.871 vs 0.846;
  reference_scores.json and FAR 36.5 % / FRR 21.2 %; "skilled EER ~0.26".
