"""Genera los puntajes de referencia out-of-fold del Exp 8 para el backend/frontend.

Reproduce los folds de `main.py` (semilla 42, KFold 5 por persona, mismos pares) y puntúa
cada par de test con el modelo del fold que NO vio a esas personas. Conserva solo pares
genuina-genuina y genuina-vs-falsa de la misma persona (falsificaciones hábiles).

Uso (desde la raíz del repo):
    python -m Model.build_reference_scores
    python Model/build_reference_scores.py
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import KFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Model.src.generar_pares import generar_pares_para_fold  # noqa: E402
from Model.src.model import SiameseResNet  # noqa: E402

N_FOLDS = 5
THRESHOLD_DEFAULT = 0.668

TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def embed(model, path, cache):
    """Embedding L2-normalizado de una imagen (con caché por ruta)."""
    if path not in cache:
        img = Image.open(path).convert("RGB")
        with torch.no_grad():
            cache[path] = model.forward_once(TRANSFORM(img).unsqueeze(0))
    return cache[path]


def es_mismo_firmante(img1, img2):
    return os.path.dirname(img1) == os.path.dirname(img2)


def main():
    default_base = os.path.join(ROOT, "Model", "firmas_normalizadas")
    default_models = os.path.join(ROOT, "Model", "models", "Models")
    default_out = os.path.join(ROOT, "Backend", "app", "reference", "reference_scores.json")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--firmas-base", default=default_base)
    ap.add_argument("--models-dir", default=default_models)
    ap.add_argument("--output", default=default_out)
    args = ap.parse_args()

    set_seed(42)
    personas = sorted([
        p for p in os.listdir(args.firmas_base)
        if os.path.isdir(os.path.join(args.firmas_base, p)) and p.startswith("persona")
    ])
    print(f"Personas encontradas: {len(personas)}")

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    genuine, skilled = [], []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(personas)):
        personas_train = [personas[i] for i in train_idx]
        personas_test = [personas[i] for i in test_idx]
        # Mismo orden de llamadas que main.py para que el RNG de `random` coincida.
        _, df_test = generar_pares_para_fold(personas_train, personas_test, args.firmas_base)

        model = SiameseResNet(pretrained=False)
        weights = os.path.join(args.models_dir, f"siamese_resnet_fold{fold_idx + 1}.pth")
        model.load_state_dict(torch.load(weights, map_location="cpu"))
        model.eval()

        cache, n_g, n_s = {}, 0, 0
        for img1, img2, label in df_test.itertuples(index=False):
            if label == 0 and not es_mismo_firmante(img1, img2):
                continue  # descartamos negativos externos (otra persona)
            dist = F.pairwise_distance(embed(model, img1, cache), embed(model, img2, cache)).item()
            sim = round(max(0.0, min(1.0, 1.0 - dist / 2.0)), 4)
            if label == 1:
                genuine.append(sim)
                n_g += 1
            else:
                skilled.append(sim)
                n_s += 1
        print(f"Fold {fold_idx + 1}: test={personas_test} genuinas={n_g} hábiles={n_s}")

    out = {
        "source": "Model/build_reference_scores.py (KFold 5, seed 42, pares de generar_pares)",
        "model": "Exp 8 fold models (out-of-fold)",
        "threshold_default": THRESHOLD_DEFAULT,
        "genuine": genuine,
        "skilled_forgery": skilled,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f)

    print(f"\nGenuinas: n={len(genuine)} media={np.mean(genuine):.4f}")
    print(f"Falsificaciones hábiles: n={len(skilled)} media={np.mean(skilled):.4f}")
    far = np.mean(np.array(skilled) >= THRESHOLD_DEFAULT)
    frr = np.mean(np.array(genuine) < THRESHOLD_DEFAULT)
    print(f"Con umbral {THRESHOLD_DEFAULT}: FAR={far:.4f} FRR={frr:.4f}")
    print(f"Escrito: {args.output}")


if __name__ == "__main__":
    main()
