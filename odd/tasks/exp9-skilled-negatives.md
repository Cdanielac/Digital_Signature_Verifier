# Exp 9 — More skilled-forgery negatives (and optional square padding)

## Objective
Prepare an Exp 9 training run, executed by the user on an RTX 4050 today, that tries to
improve discrimination of skilled forgeries over Exp 8 without touching Exp 8 artifacts.

## Problem / why
- Exp 8 skilled-only AUC ~0.82 (fold models, original images); unseen signer persona26
  shows genuine vs forgery similarities indistinguishable (0.704 vs 0.709).
- `generar_pares.py` keeps only 35 of the 50 genuine-forgery pairs per person and adds 30
  easy cross-person negatives, so the hardest case is under-weighted in training.
- Images (300x200) are stretched to 224x224, distorting stroke geometry.

## Scope
- Factor A (Exp 9 default): training pairs use ALL genuine-forgery combinations.
  Test-pair rules stay identical to Exp 8.
- Factor B (optional flag `--pad-square`, off by default): pad to square with white before
  `Resize(224)` in train and test transforms. If adopted, the backend must pad too.
- CLI flags on `main.py` / `train_final.py`; defaults reproduce Exp 8 behavior.
- Fold models saved to a per-experiment directory; never overwrite Exp 8 weights.
- `compare_experiments.py`: evaluates two sets of fold models on IDENTICAL test pairs
  (overall and skilled-only AUC/EER, EER threshold as similarity).
- `EXPERIMENTS.md`: Exp 9 section with run commands and adoption criterion.

## Constraints
- Delivery in ~3 days; Exp 8 stays the thesis result unless Exp 9 clearly wins.
- Adoption criterion: Exp 9 mean skilled-only AUC > Exp 8 on identical pairs, with no
  overall AUC regression beyond noise (fold std ~0.02).
- Early stopping still selects by test-fold AUC (same optimistic bias as Exp 8, declared).
- No new dependencies; tests with stdlib `unittest` (pytest not installed).

## TDD
- Mode: enabled (Strict TDD, session config). Runner: `python -m unittest` (stdlib).
- Backend tests: `cd Backend && python -m unittest tests.test_preprocessing`.

## Tasks
- [x] T0 Commit app fixes on `feature/model-improvement-and-production`
      (e63e8b8 fix loader, df20df0 normalization, bb9a95d frontend); branch `feature/exp9`.
      Route: inline (mechanical git).
- [x] T1 Pair generation: `all_skilled` option for train pairs; tests. Route: delegated writer. Done: 7069fcf.
- [x] T2 `--pad-square` transform for train/test; tests. Route: delegated writer. Done: 582c650.
- [x] T3 CLI flags + per-experiment model dir in `main.py`, `train.py`, `train_final.py`. Done: dd0cba2.
      Route: delegated writer.
- [x] T4 `compare_experiments.py` on identical test pairs. Route: delegated writer. Done: 9ca9607.
- [x] T5 `EXPERIMENTS.md` Exp 9 section + run commands. Route: delegated writer. Done: be697f5.
- [ ] T6 User runs Exp 9 CV on RTX 4050; compare against Exp 8; decide adoption.
- [ ] T7 If adopted: train final model, update backend threshold (and padding if B), thesis.

Delegation evidence: T1-T5 touch 5+ non-trivial files (writer trigger) -> one delegated writer.

## Progress / evidence
- Validation (2026-10-31): Exp 8 fold models on raw photos with the app normalizer
  (notebook cell 4 + lighting flattening): AUC 0.869 vs 0.871 original images (same pairs).

## Next step
T1-T5 via one delegated writer, then hand run commands to the user.
- Smoke test (2026-10-31, CPU, 5-person mini dataset, 1 epoch, `--all-skilled --pad-square`):
  main.py 5 folds, compare_experiments.py and train_final.py ran end to end (exit 0).
  Note: train_final.py still prints the Exp 8 threshold (0.668) and the old
  "copy to siamese_resnet.pth" hint; backend now loads siamese_resnet_final.pth.
