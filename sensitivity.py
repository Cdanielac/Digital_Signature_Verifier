"""Sensitivity check of the Exp 8 cross-validation: early stopping on an inner validation split.

Compares, within the same run, the test AUC at the epoch picked on 4 held-out train signers
(unbiased) with the test AUC at the epoch picked on the test fold itself (Exp 8 rule).
Protocol: Model/SENSITIVITY_PROTOCOL.md. Does not modify Exp 8 (main.py, train.py, Model/models).

Usage (from the repo root):
    python sensitivity.py --firmas-base <folder with personaXX/>
"""

import argparse
import json
import math
import os
import random
import subprocess

import numpy as np
import pandas as pd
import torch

from Model.src.folds import fold_splits
from Model.src.generar_pares import generar_pares, generar_pares_para_fold
from Model.src.inner_validation import inner_split, rates_at_threshold, threshold_to_similarity
from Model.src.train_inner import check_models_dir, train_with_inner_validation

FIRMAS_BASE_DEFAULT = r"C:\Tesis_Correa\firmas_normalizadas\firmas_normalizadas"
MODELS_DIR_DEFAULT = "Model/models/sensitivity"
OUT_DEFAULT = "Model/results/sensitivity_exp8.json"
N_FOLDS = 5
N_VAL_SIGNERS = 4
EPOCHS = 15
PATIENCE = 4
BATCH_SIZE = 16
BASE_SEED = 42
BIAS_AUC_THRESHOLD = 0.02  # pre-registered in Model/SENSITIVITY_PROTOCOL.md
PAIR_COLUMNS = ["img1", "img2", "label"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def verdict(mean_bias_auc):
    """Pre-registered rule: negligible when the mean AUC bias is <= 0.02."""
    return "negligible" if round(mean_bias_auc, 10) <= BIAS_AUC_THRESHOLD else "optimism_reported"


def summarize_fold(result):
    """Per-fold summary from the output of `train_with_inner_validation`."""
    history = result["history"]
    at_val = history[result["val_best_idx"]]
    at_test = history[result["test_best_idx"]]
    selected = result["val_selected"]
    similarities = 1.0 - np.asarray(selected["dists"]) / 2.0
    threshold_similarity = threshold_to_similarity(selected["val_thr"])
    rates = rates_at_threshold(similarities, selected["labels"], selected["skilled"], threshold_similarity)
    return {
        "val_epoch": result["val_best_idx"] + 1,
        "val_stop": result["val_stop_idx"] + 1,
        "test_epoch": result["test_best_idx"] + 1,
        "test_stop": result["test_stop_idx"] + 1,
        "auc_val_selected": at_val["test_auc"],
        "eer_val_selected": at_val["test_eer"],
        "auc_test_selected": at_test["test_auc"],
        "eer_test_selected": at_test["test_eer"],
        "bias_auc": at_test["test_auc"] - at_val["test_auc"],
        # positive = optimistic, same sign convention as bias_auc (a lower EER is the optimistic one)
        "bias_eer": at_val["test_eer"] - at_test["test_eer"],
        "val_auc_at_val_epoch": at_val["val_auc"],
        "val_threshold_similarity": threshold_similarity,
        **rates,
    }


def _mean_std(values):
    clean = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    if not clean:
        return {"mean": math.nan, "std": math.nan}
    return {"mean": float(np.mean(clean)), "std": float(np.std(clean))}


def pooled_summary(fold_summaries):
    """Mean +- std of every metric across folds (NaN folds ignored), mean bias and the verdict."""
    metrics = ["auc_val_selected", "eer_val_selected", "auc_test_selected", "eer_test_selected",
               "bias_auc", "bias_eer", "val_threshold_similarity", "frr", "far_all", "far_skilled"]
    pooled = {m: _mean_std([f[m] for f in fold_summaries if m in f]) for m in metrics
              if any(m in f for f in fold_summaries)}
    bias_list = [f["bias_auc"] for f in fold_summaries]
    mean_bias = float(np.mean(bias_list))
    pooled["mean_bias_auc"] = mean_bias
    pooled["bias_auc_per_fold"] = bias_list
    pooled["verdict"] = verdict(mean_bias)
    return pooled


def _json_safe(obj):
    """NaN is not valid JSON: serialize it as null."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    return obj


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, ensure_ascii=False)


def print_table(fold_summaries, pooled):
    print("\n" + "=" * 100)
    print("SENSIBILIDAD: época elegida en validación interna vs en test (Exp 8)")
    print("=" * 100)
    print(f"{'Fold':>4} {'ep_val':>6} {'ep_test':>7} {'AUC@val':>8} {'AUC@test':>9} {'sesgo':>7} "
          f"{'EER@val':>8} {'umbral':>7} {'FRR':>6} {'FAR':>6} {'FAR_hab':>8}")
    for fold, s in fold_summaries:
        print(f"{fold:>4} {s['val_epoch']:>6} {s['test_epoch']:>7} {s['auc_val_selected']:>8.4f} "
              f"{s['auc_test_selected']:>9.4f} {s['bias_auc']:>7.4f} {s['eer_val_selected']:>8.4f} "
              f"{s['val_threshold_similarity']:>7.3f} {s['frr']:>6.3f} {s['far_all']:>6.3f} {s['far_skilled']:>8.3f}")
    for key, label in [("auc_val_selected", "AUC (época por val)"), ("auc_test_selected", "AUC (época por test)")]:
        print(f"  {label}: {pooled[key]['mean']:.4f} ± {pooled[key]['std']:.4f}")
    print(f"  Sesgo medio en AUC: {pooled['mean_bias_auc']:.4f} (umbral {BIAS_AUC_THRESHOLD}) -> {pooled['verdict']}")


def parse_args():
    ap = argparse.ArgumentParser(description="Chequeo de sensibilidad del Exp 8 con validación interna.")
    ap.add_argument("--firmas-base", default=FIRMAS_BASE_DEFAULT, help="carpeta con personaXX/")
    ap.add_argument("--models-dir", default=MODELS_DIR_DEFAULT, help="carpeta de checkpoints (nunca Model/models)")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="epochs fijos por fold")
    ap.add_argument("--patience", type=int, default=PATIENCE, help="paciencia de la regla de early stopping")
    ap.add_argument("--out", default=OUT_DEFAULT, help="JSON de salida")
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="subconjunto de folds (1-5), p. ej. para humo")
    return ap.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.firmas_base):
        raise SystemExit(f"No existe la carpeta de firmas: {args.firmas_base}")
    try:
        check_models_dir(args.models_dir)
    except ValueError as e:
        raise SystemExit(str(e))
    selected_folds = set(args.folds) if args.folds else set(range(1, N_FOLDS + 1))
    if not selected_folds <= set(range(1, N_FOLDS + 1)):
        raise SystemExit(f"--folds debe estar entre 1 y {N_FOLDS}")

    set_seed(BASE_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = fold_splits(args.firmas_base, n_splits=N_FOLDS)
    print(f"Personas encontradas: {sum(len(t) for _, t in splits)} | dispositivo: {device}")

    config = {
        "base_seed": BASE_SEED, "inner_seeds": {"val_split": 2000, "train_pairs": 3000, "val_pairs": 4000},
        "n_val_signers": N_VAL_SIGNERS, "epochs": args.epochs, "patience": args.patience,
        "batch_size": BATCH_SIZE, "device": device, "torch_version": torch.__version__,
        "git_commit": _git_commit(), "folds_run": sorted(selected_folds), "signers": {},
    }
    fold_results, fold_summaries = {}, []

    for fold_idx, (personas_train, personas_test) in enumerate(splits):
        k = fold_idx + 1
        # Same global-RNG call as main.py, also for skipped folds, so the outer test pairs match Exp 8.
        _, df_test = generar_pares_para_fold(personas_train, personas_test, args.firmas_base, all_skilled=False)
        if k not in selected_folds:
            continue

        val_signers = inner_split(personas_train, N_VAL_SIGNERS, 2000 + k)
        train_signers = [p for p in personas_train if p not in val_signers]
        config["signers"][str(k)] = {"train": train_signers, "val": val_signers, "test": personas_test}
        print(f"\nFold {k}/{N_FOLDS} | Val: {val_signers} | Test: {personas_test}")

        inner_train = pd.DataFrame(
            generar_pares(train_signers, args.firmas_base, modo="train", rng=random.Random(3000 + k)),
            columns=PAIR_COLUMNS)
        inner_val = pd.DataFrame(
            generar_pares(val_signers, args.firmas_base, modo="test", rng=random.Random(4000 + k)),
            columns=PAIR_COLUMNS)

        result = train_with_inner_validation(
            inner_train, inner_val, df_test, device=device, epochs=args.epochs, patience=args.patience,
            batch_size=BATCH_SIZE, fold=k, models_dir=args.models_dir)
        summary = summarize_fold(result)
        fold_summaries.append((k, summary))
        fold_results[str(k)] = {"history": result["history"], "summary": summary}

        write_json(args.out, {  # partial results survive an interrupted run
            "config": config, "folds": fold_results,
            "pooled": pooled_summary([s for _, s in fold_summaries]),
        })

    if not fold_summaries:
        raise SystemExit("No se ejecutó ningún fold")
    pooled = pooled_summary([s for _, s in fold_summaries])
    print_table(fold_summaries, pooled)
    print(f"\nResultados guardados en {args.out}")


if __name__ == "__main__":
    main()
