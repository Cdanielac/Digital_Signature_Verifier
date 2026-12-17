import argparse
import os
import random
import numpy as np
import torch

from Model.src.train import train_and_eval_resnet
from Model.src.generar_pares import generar_pares_para_fold
from Model.src.folds import fold_splits

# Override with the FIRMAS_BASE env var or --firmas-base.
FIRMAS_BASE_DEFAULT = os.environ.get(
    "FIRMAS_BASE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model", "firmas_normalizadas"),
)
N_FOLDS = 5
MODELS_DIR_DEFAULT = "Model/models"  # ubicación de Exp 8; Exp 9 usa Model/models/exp9
EPOCHS = 15  # max — early stopping (paciencia=4) corta antes si no hay mejora
BATCH_SIZE = 16

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def parse_args():
    ap = argparse.ArgumentParser(description="5-fold CV del verificador de firmas. Sin flags = Exp 8.")
    ap.add_argument("--firmas-base", default=FIRMAS_BASE_DEFAULT, help="carpeta con personaXX/")
    ap.add_argument("--all-skilled", action="store_true",
                    help="Exp 9a: train usa TODOS los pares genuina-falsa (sin tope de 35)")
    ap.add_argument("--pad-square", action="store_true",
                    help="Exp 9b: rellena a cuadrado con blanco antes del Resize (train y test)")
    ap.add_argument("--models-dir", default=MODELS_DIR_DEFAULT,
                    help="carpeta de salida de los modelos por fold (recomendado Model/models/exp9)")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="máximo de epochs (hay early stopping)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    FIRMAS_BASE = args.firmas_base
    if (args.all_skilled or args.pad_square) and args.models_dir == MODELS_DIR_DEFAULT:
        raise SystemExit("Con --all-skilled/--pad-square indicá --models-dir (p. ej. Model/models/exp9) "
                         "para no sobrescribir los modelos de Exp 8.")
    os.makedirs(args.models_dir, exist_ok=True)
    print(f"Configuración: firmas_base={FIRMAS_BASE} | all_skilled={args.all_skilled} | "
          f"pad_square={args.pad_square} | models_dir={args.models_dir} | epochs={args.epochs}")
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Orden de personas y folds idénticos al Exp 8, aunque las carpetas tengan ceros.
    splits = fold_splits(FIRMAS_BASE, n_splits=N_FOLDS)
    print(f"Personas encontradas: {sum(len(t) for _, t in splits)}")

    fold_aucs, fold_eers = [], []

    for fold_idx, (personas_train, personas_test) in enumerate(splits):

        print(f"\nFold {fold_idx+1}/{N_FOLDS} | Test: {personas_test}")

        df_train, df_test = generar_pares_para_fold(
            personas_train, personas_test, FIRMAS_BASE, all_skilled=args.all_skilled)

        auc, eer, thr = train_and_eval_resnet(
            train_csv=df_train,
            test_csv=df_test,
            device=device,
            epochs=args.epochs,
            batch_size=BATCH_SIZE,
            fold=fold_idx + 1,
            pad_square=args.pad_square,
            models_dir=args.models_dir,
        )
        fold_aucs.append(auc)
        fold_eers.append(eer)

    print("\n" + "="*50)
    print("RESULTADOS CROSS-VALIDATION 5-FOLD")
    print("="*50)
    for i, (a, e) in enumerate(zip(fold_aucs, fold_eers)):
        print(f"  Fold {i+1}: AUC={a:.4f}  EER={e:.4f}")
    print(f"\n  AUC media : {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
    print(f"  EER media : {np.mean(fold_eers):.4f} ± {np.std(fold_eers):.4f}")
