"""Compara dos conjuntos de modelos por fold (p. ej. Exp 8 vs Exp 9) sobre pares de test IDÉNTICOS.

Reconstruye los mismos 5 folds que main.py (KFold shuffle, random_state=42) y, para cada fold,
genera los pares de test con un `random.Random(1000 + fold)` independiente del RNG de
entrenamiento. Así ambos conjuntos de modelos se evalúan exactamente sobre los mismos pares.

Métricas: AUC y EER globales, y "skilled-only" (positivos + genuina-vs-falsa de la misma
persona, sin negativos externos). El umbral EER se reporta como similitud (1 - dist/2).
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import auc as sk_auc, roc_curve
from sklearn.model_selection import KFold

from Model.src.generar_pares import generar_pares
from Model.src.model import SiameseResNet
from Model.src.transforms import PadToSquare

FIRMAS_BASE_DEFAULT = r"C:\Tesis_Correa\firmas_normalizadas\firmas_normalizadas"
N_FOLDS = 5


def es_habil(img1, img2, label):
    """Par genuina-falsa (negativo hábil); los positivos se incluyen aparte."""
    return label == 0 and ("falsa" in os.path.basename(img1).lower() or "falsa" in os.path.basename(img2).lower())


def metricas(dists, labels):
    """AUC, EER y umbral EER (como similitud 1 - dist/2). Mismo criterio que train.py."""
    fpr, tpr, thr = roc_curve(labels, -np.array(dists))
    roc_auc = sk_auc(fpr, tpr)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2
    umbral_dist = -thr[idx]
    return roc_auc, eer, 1.0 - umbral_dist / 2.0


def construir_transform(pad_square):
    pad = [PadToSquare()] if pad_square else []
    return T.Compose(pad + [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def embeddings_de(model, rutas, transform, device):
    """Calcula un embedding por imagen única (cache)."""
    cache = {}
    with torch.no_grad():
        for ruta in sorted(set(rutas)):
            x = transform(Image.open(ruta).convert("RGB")).unsqueeze(0).to(device)
            cache[ruta] = model.forward_once(x).cpu()
    return cache


def evaluar_fold(model_path, pares, pad_square, device):
    model = SiameseResNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    rutas = [p[0] for p in pares] + [p[1] for p in pares]
    emb = embeddings_de(model, rutas, construir_transform(pad_square), device)
    dists = [F.pairwise_distance(emb[a], emb[b]).item() for a, b, _ in pares]
    labels = [p[2] for p in pares]
    global_m = metricas(dists, labels)
    idx = [i for i, (a, b, l) in enumerate(pares) if l == 1 or es_habil(a, b, l)]
    skilled_m = metricas([dists[i] for i in idx], [labels[i] for i in idx])
    return global_m, skilled_m


def resumen(nombre, filas):
    """filas: lista por fold de (global(auc,eer,sim), skilled(auc,eer,sim))."""
    print(f"\n=== {nombre} ===")
    print(f"{'Fold':>4} | {'AUC':>6} {'EER':>6} {'Sim@EER':>8} | {'AUC-sk':>6} {'EER-sk':>6} {'Sim@EER-sk':>10}")
    for i, (g, s) in enumerate(filas, 1):
        print(f"{i:>4} | {g[0]:.4f} {g[1]:.4f} {g[2]:8.4f} | {s[0]:.4f} {s[1]:.4f} {s[2]:10.4f}")
    g = np.array([f[0] for f in filas])
    s = np.array([f[1] for f in filas])
    print(f"{'Media':>4} | {g[:,0].mean():.4f} {g[:,1].mean():.4f} {g[:,2].mean():8.4f} | "
          f"{s[:,0].mean():.4f} {s[:,1].mean():.4f} {s[:,2].mean():10.4f}")
    print(f"{'Std':>4} | {g[:,0].std():.4f} {g[:,1].std():.4f} {g[:,2].std():8.4f} | "
          f"{s[:,0].std():.4f} {s[:,1].std():.4f} {s[:,2].std():10.4f}")


def main():
    ap = argparse.ArgumentParser(description="Compara dos sets de modelos por fold sobre pares de test idénticos.")
    ap.add_argument("--firmas-base", default=FIRMAS_BASE_DEFAULT)
    ap.add_argument("--models-a", required=True, help="carpeta con siamese_resnet_fold{k}.pth (p. ej. Exp 8)")
    ap.add_argument("--models-b", required=True, help="carpeta con siamese_resnet_fold{k}.pth (p. ej. Exp 9)")
    ap.add_argument("--pad-square-a", action="store_true", help="el set A se entrenó con --pad-square")
    ap.add_argument("--pad-square-b", action="store_true", help="el set B se entrenó con --pad-square")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device} | firmas_base={args.firmas_base}")
    print(f"A: {args.models_a} (pad_square={args.pad_square_a}) | B: {args.models_b} (pad_square={args.pad_square_b})")

    personas = sorted(
        p for p in os.listdir(args.firmas_base)
        if os.path.isdir(os.path.join(args.firmas_base, p)) and p.startswith("persona")
    )
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    filas_a, filas_b = [], []
    for fold, (_, test_idx) in enumerate(kf.split(personas), 1):
        personas_test = [personas[i] for i in test_idx]
        pares = generar_pares(personas_test, args.firmas_base, modo="test", rng=random.Random(1000 + fold))
        print(f"Fold {fold}: {len(pares)} pares de test")
        for dir_, pad, filas in ((args.models_a, args.pad_square_a, filas_a), (args.models_b, args.pad_square_b, filas_b)):
            filas.append(evaluar_fold(os.path.join(dir_, f"siamese_resnet_fold{fold}.pth"), pares, pad, device))

    resumen("A", filas_a)
    resumen("B", filas_b)
    da = np.mean([f[1][0] for f in filas_b]) - np.mean([f[1][0] for f in filas_a])
    dg = np.mean([f[0][0] for f in filas_b]) - np.mean([f[0][0] for f in filas_a])
    print(f"\nDelta B-A: AUC global {dg:+.4f} | AUC skilled-only {da:+.4f}")


if __name__ == "__main__":
    main()
