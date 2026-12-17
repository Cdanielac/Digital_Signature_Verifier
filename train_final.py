"""Entrena el modelo FINAL de producción con TODAS las 25 personas.

Diferencia respecto a main.py (5-fold CV):
- main.py corre 5-fold CV → produce métricas validables (AUC 0.847 ± 0.018, Exp6).
- train_final.py entrena UN solo modelo con el dataset completo → produce el .pth de producción.

Práctica estándar post-CV: el CV valida la metodología, el modelo final se entrena con
el 100% de los datos para máxima capacidad de generalización en producción.

Hiperparámetros: idénticos a Exp6 (Tier 1 anti-overfit).
Epochs fijos: 7. No es la mediana de los picos de Exp6 (los folds picaron en 6, 5, 4, 3 y 3;
mediana 4): coincide con el corte más temprano del early stopping (epoch 7, folds 4 y 5).
El chequeo de sensibilidad posterior (rama feature/sensitivity-inner-val), que elige la época con
validación interna, obtuvo 8, 7, 2, 5 y 7 (mediana 7), lo que respalda el valor a posteriori.
Threshold de producción: media de los EER thresholds del CV de Exp6 = -0.6640
  → en distancia: 0.6640
  → en similitud (1 - dist/2): 0.668
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader

from Model.src.dataset import SiameseDataset
from Model.src.generar_pares import generar_pares
from Model.src.loss import ContrastiveLoss
from Model.src.model import SiameseResNet
from Model.src.transforms import PadToSquare
from Model.src.folds import listar_personas


# Override with the FIRMAS_BASE env var or --firmas-base.
FIRMAS_BASE_DEFAULT = os.environ.get(
    "FIRMAS_BASE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model", "firmas_normalizadas"),
)
EPOCHS = 7
BATCH_SIZE = 16
OUTPUT_PATH_DEFAULT = "Model/models/siamese_resnet_final.pth"

# Threshold de producción derivado del 5-fold CV (Exp6, ver EXPERIMENTS.md):
EER_THRESHOLDS_CV = [-0.6390, -0.5890, -0.6781, -0.6761, -0.7376]
THRESHOLD_DIST = -float(np.mean(EER_THRESHOLDS_CV))  # = 0.6640
THRESHOLD_SIMILITUD = 1.0 - THRESHOLD_DIST / 2.0      # = 0.668


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    ap = argparse.ArgumentParser(description="Entrena el modelo final con las 25 personas. Sin flags = Exp 8.")
    ap.add_argument("--firmas-base", default=FIRMAS_BASE_DEFAULT, help="carpeta con personaXX/")
    ap.add_argument("--all-skilled", action="store_true",
                    help="Exp 9a: usa TODOS los pares genuina-falsa (sin tope de 35)")
    ap.add_argument("--pad-square", action="store_true",
                    help="Exp 9b: rellena a cuadrado con blanco antes del Resize")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="epochs fijos (sin early stopping)")
    ap.add_argument("--output", default=OUTPUT_PATH_DEFAULT, help="ruta del .pth de salida")
    return ap.parse_args()


def main():
    args = parse_args()
    FIRMAS_BASE, EPOCHS_RUN, OUTPUT_PATH = args.firmas_base, args.epochs, args.output
    if (args.all_skilled or args.pad_square) and OUTPUT_PATH == OUTPUT_PATH_DEFAULT:
        raise SystemExit("Con --all-skilled/--pad-square indicá --output distinto "
                         "(p. ej. Model/models/exp9/siamese_resnet_final.pth) para no pisar Exp 8.")
    print(f"Configuración: firmas_base={FIRMAS_BASE} | all_skilled={args.all_skilled} | "
          f"pad_square={args.pad_square} | epochs={EPOCHS_RUN} | output={OUTPUT_PATH}")
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Mismo orden que el entrenamiento original (afecta el muestreo de pares).
    personas = listar_personas(FIRMAS_BASE)
    print(f"Entrenando modelo FINAL con {len(personas)} personas (TODO el dataset)")

    import pandas as pd
    pares = generar_pares(personas, FIRMAS_BASE, modo="train", all_skilled=args.all_skilled)
    df_train = pd.DataFrame(pares, columns=["img1", "img2", "label"])
    print(f"Pares de entrenamiento: {len(df_train)}")

    pad = [PadToSquare()] if args.pad_square else []
    train_transform = T.Compose(pad + [
        T.Resize((224, 224)),
        T.RandomApply([T.RandomRotation(12)], p=0.7),
        T.RandomApply([T.RandomAffine(0, translate=(0.15, 0.15))], p=0.5),
        T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.4),
        T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.2),
    ])

    train_dataset = SiameseDataset(df_train, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = SiameseResNet(pretrained=True, freeze_layers=True).to(device)
    criterion = ContrastiveLoss(margin=1.0)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    fc_params = [p for n, p in model.named_parameters() if p.requires_grad and "fc" in n]
    optimizer = torch.optim.Adam(
        [
            {"params": backbone_params, "lr": 5e-6},
            {"params": fc_params, "lr": 1e-5},
        ],
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_RUN, eta_min=1e-7)

    print(f"\n{'='*60}")
    print(f"ENTRENAMIENTO FINAL | Dispositivo: {device}")
    print(f"Epochs: {EPOCHS_RUN} | Batch size: {BATCH_SIZE}")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"{'='*60}\n")

    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)

    for epoch in range(EPOCHS_RUN):
        start_time = time.time()
        model.train()
        total_loss = 0.0

        for x1, x2, label in train_loader:
            x1, x2, label = x1.to(device), x2.to(device), label.to(device)
            e1, e2 = model(x1, x2)
            loss = criterion(e1, e2, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        scheduler.step()
        lr_bb = optimizer.param_groups[0]["lr"]
        lr_fc = optimizer.param_groups[1]["lr"]
        print(f"Epoch [{epoch+1}/{EPOCHS_RUN}] - Loss: {avg_loss:.4f} - LR(bb/fc): {lr_bb:.2e}/{lr_fc:.2e} - Tiempo: {time.time()-start_time:.2f}s")

    torch.save(model.state_dict(), OUTPUT_PATH)
    print(f"\nModelo guardado en: {OUTPUT_PATH}")
    print(f"\nThreshold de producción (calibrado vía 5-fold CV de Exp6):")
    print(f"  - distancia (corte): {THRESHOLD_DIST:.4f}")
    print(f"  - similitud (1 - dist/2): {THRESHOLD_SIMILITUD:.4f}")
    print(f"\nProxima paso: copiar a Backend/app/weights/siamese_resnet.pth")


if __name__ == "__main__":
    main()
