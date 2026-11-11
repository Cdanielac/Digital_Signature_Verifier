# Sensitivity check: early stopping on an inner validation split

## Objective
Measure how much the Exp 8 cross-validation metrics are inflated because `train_and_eval_resnet`
selects the best epoch (and early-stops) using the outer test fold.

## Problem
`Model/src/train.py::train_and_eval_resnet` evaluates `test_loader` every epoch and keeps the
best-AUC epoch. The reported CV AUC (0.847 ± 0.018) is therefore an optimistic estimate.
The thesis declares this limitation (option A); this feature quantifies it (option B).

## Design (decided)
- Exp 8 code path stays untouched and reproducible (`main.py` without flags = Exp 8).
- Per outer fold k: identical outer test pairs to Exp 8 (pairs are still generated through the
  global RNG exactly as `main.py` does; the 20-signer train pairs are generated and discarded so
  the RNG stream does not change).
- Inner split: 4 of the 20 train signers become validation (`random.Random(2000 + k)`),
  16 train. Inner pairs use local RNGs (`Random(3000 + k)` train, `Random(4000 + k)` val),
  never the global one.
- Train a fixed 15 epochs; log val and test metrics every epoch. The early-stopping rule
  (strict `>`, initial best 0.0, patience 4) is applied as a pure function to each curve:
  - val-selected epoch -> unbiased test AUC/EER (checkpoint saved for this epoch only)
  - test-selected epoch -> Exp 8-style optimistic test AUC (same run, same weights)
  - bias = optimistic - unbiased, paired per fold. This isolates selection bias from
    run-to-run noise and from the 16 vs 20 signer difference.
- Threshold chosen on validation (EER at val-selected epoch, converted to similarity
  1 - d/2) and applied to the test pairs: FRR, FAR (all negatives), FAR skilled.
- Pre-registered criterion: `Model/SENSITIVITY_PROTOCOL.md`.

## Scope
Authorized: new code + tests + protocol + runner under `Model/` and repo root, on branch
`feature/sensitivity-inner-val`. Training runs on another PC with a CUDA GPU; this machine has
no CUDA device. Push is a user decision.

## Constraints
- No database access. Do not stage `EXPERIMENTS.md`, `.codegraph/`, `Model/models/`.
- Conventional commits, no AI attribution.
- Strict TDD: on. Source: user CLAUDE.md / session config. Runner:
  `python -m unittest discover -s Model/tests -t .` (from repo root).

## Tasks
- [x] S1 Pure helpers + tests: `select_epoch`, `inner_split`, threshold/rates helpers (delegated writer)
- [x] S2 `train_with_inner_validation` (per-epoch history, val-selected checkpoint) reusing Exp 8
      transforms/optimizer without changing `train_and_eval_resnet` behavior (delegated writer)
- [x] S3 `sensitivity.py` runner (CLI, JSON + console summary) + `Model/SENSITIVITY_PROTOCOL.md` (delegated writer)
- [x] S4 Smoke run on CPU with a tiny synthetic dataset, 1 epoch (verifies wiring, not results)
- [x] S5 User runs on GPU PC; record results; draft thesis paragraph

## Acceptance criteria
- Full Model test suite green; Exp 8 path byte-identical in behavior.
- Runner produces per-fold and pooled table: val epoch, test epoch, AUC@val, AUC@test-sel, bias,
  EER, val threshold, FRR/FAR at val threshold.

## Delivery
Strategy: ask-on-risk. Forecast ~400-500 authored lines (single PR acceptable; ask if it grows).

## Progress / evidence
- Branch created from `feature/final-exp8` (cd17b58). Baseline: 18 Model tests OK.
- S1 25483a6, S2 b5e3143, S3 a3f8ac9 (route: delegated writer; writer trigger, 2+ non-trivial files).
  RED observed per test file (missing modules), GREEN: 57 tests OK (re-run by parent).
  `git diff feature/final-exp8 -- main.py Model/src/train.py` empty: Exp 8 untouched (training code duplicated in `train_inner.py`).
- S4 CPU smoke run, 25 synthetic signers, 2 epochs, fold 1: JSON with config/folds/pooled; ~4 min.
- Note: `.gitignore` already ignores `*.json`, so results JSON is not committed; user sends it.
- S5 run by user on GPU PC (cuda, torch 2.11.0+cu126, commit 2da2ac8, 25 signers, test folds match Exp 8).
  Results file kept outside the repo: `PFC/Experimentos/8/sensitivity_exp8.json`.
  - AUC val-selected 0.846 +/- 0.010; test-selected (same run) 0.856 +/- 0.014.
  - Bias AUC 0.010 +/- 0.011 per fold [0.002, 0.008, 0.030, 0.000, 0.012] -> verdict negligible (<= 0.02).
    Fold 3 alone exceeds 0.02 (val picked epoch 2).
  - EER val-selected 0.235 vs 0.232: bias 0.003.
  - Val epochs 8,7,2,5,7 (median 7, matches train_final's 7 epochs).
  - Val threshold (similarity) 0.674 +/- 0.049 (range 0.586-0.725) vs production 0.668;
    on test at that threshold: FRR 0.31 +/- 0.07, FAR all 0.20 +/- 0.07, FAR skilled 0.28 +/- 0.11.
  - Caveat: val curves (4 signers) are noisy and lower than test (0.75-0.83), so selection is near arbitrary.
- Thesis paragraph and table drafted in conversation (user pastes into Word).
