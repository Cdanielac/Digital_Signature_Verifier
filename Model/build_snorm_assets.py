"""Genera los recursos de S-norm del Exp 9a para el backend y el frontend.

1. Out-of-fold: cada par de test se puntúa con el modelo del fold que NO vio a esas
   personas; la cohorte son las firmas genuinas de las 20 personas de entrenamiento de
   ese fold. Se calcula el umbral EER de S-norm por fold (todos los pares) y el umbral
   por defecto es la media de esos 5 umbrales.
2. Producción: embeddings de las 250 firmas genuinas de las 25 personas con el modelo
   final -> `Backend/app/reference/cohort_embeddings.npy` (plantillas biométricas:
   ignorado por git, no se versiona jamás).

Escribe `Backend/app/reference/reference_scores.json` con los puntajes S-norm out-of-fold
de pares genuinos y de falsificaciones hábiles.

Uso (desde la raíz del repo):
    python Model/build_snorm_assets.py [--final-model RUTA]
"""

import argparse
import importlib.util
import json
import os
import random
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from Model.src.folds import fold_splits  # noqa: E402
from Model.src.generar_pares import generar_pares  # noqa: E402
from Model.src.model import SiameseResNet  # noqa: E402


def _cargar_score_normalization():
    """Importa por ruta la implementación del backend (evita choques con otro paquete `app`)."""
    path = os.path.join(ROOT, "Backend", "app", "services", "score_normalization.py")
    spec = importlib.util.spec_from_file_location("score_normalization", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Misma implementación que usa el backend en producción.
_sn = _cargar_score_normalization()
cohort_stats, similarity, snorm = _sn.cohort_stats, _sn.similarity, _sn.snorm

TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def eer_point(labels, scores):
    """(EER, umbral) donde FPR y FNR se igualan; etiqueta 1 = genuina."""
    fpr, tpr, thr = roc_curve(labels, scores)
    i = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2), float(thr[i])


def es_habil(img1, img2, label):
    """Falsificación hábil: par negativo de la misma persona (genuina vs falsa propia)."""
    return label == 0 and os.path.dirname(img1) == os.path.dirname(img2)


def genuinas(base, persona):
    d = os.path.join(base, persona)
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().startswith("genuina"))


def embed_all(model, paths, batch=32):
    """Embeddings L2-normalizados (numpy float32) por ruta."""
    out = {}
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            x = torch.stack([TRANSFORM(Image.open(p).convert("RGB")) for p in chunk])
            for p, e in zip(chunk, model.forward_once(x).numpy()):
                out[p] = e
    return out


def load_model(path):
    model = SiameseResNet(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def main():
    torch.set_num_threads(4)
    default_base = os.path.join(ROOT, "Model", "firmas_normalizadas")
    ref_dir = os.path.join(ROOT, "Backend", "app", "reference")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--firmas-base", default=default_base)
    ap.add_argument("--models-dir", default=os.path.join(ROOT, "Model", "models", "exp9"))
    ap.add_argument("--final-model", default=os.path.join(ROOT, "Model", "models", "exp9", "siamese_resnet_final.pth"))
    ap.add_argument("--output", default=os.path.join(ref_dir, "reference_scores.json"))
    ap.add_argument("--cohort-output", default=os.path.join(ref_dir, "cohort_embeddings.npy"))
    args = ap.parse_args()
    base = args.firmas_base

    splits = fold_splits(base)
    gen_s, skl_s, gen_r, skl_r = [], [], [], []  # S-norm y similitud cruda
    all_y, all_s = [], []
    sk_y, sk_s = [], []
    thr_all, thr_skilled = [], []

    for k, (train, test) in enumerate(splits, 1):
        model = load_model(os.path.join(args.models_dir, f"siamese_resnet_fold{k}.pth"))
        pares = generar_pares(test, base, modo="test", rng=random.Random(1000 + k))
        cohort_paths = [g for p in train for g in genuinas(base, p)]
        pair_paths = {a for a, _, _ in pares} | {b for _, b, _ in pares}
        emb = embed_all(model, sorted(pair_paths | set(cohort_paths)))
        cohort = np.stack([emb[c] for c in cohort_paths])
        stats = {p: cohort_stats(emb[p], cohort) for p in pair_paths}

        rows = []
        for a, b, y in pares:
            sim = similarity(emb[a], emb[b])
            rows.append((y, es_habil(a, b, y), sim, snorm(sim, stats[a], stats[b])))

        ys = [y for y, _, _, _ in rows]
        ss = [s for _, _, _, s in rows]
        e_all, t_all = eer_point(ys, ss)
        sk = [(y, s) for y, h, _, s in rows if y == 1 or h]
        sk_ys, sk_ss = zip(*sk)
        e_sk, t_sk = eer_point(sk_ys, sk_ss)
        auc_sk = roc_auc_score(sk_ys, sk_ss)
        thr_all.append(t_all)
        thr_skilled.append(t_sk)
        all_y += ys
        all_s += ss
        sk_y += sk_ys
        sk_s += sk_ss
        for y, h, sim, s in rows:
            if y == 1:
                gen_s.append(s)
                gen_r.append(sim)
            elif h:
                skl_s.append(s)
                skl_r.append(sim)
        print(f"Fold {k}: pares={len(rows)} cohorte={len(cohort_paths)} | hábiles AUC={auc_sk:.4f} "
              f"EER={e_sk:.4f} umbral={t_sk:.4f} | todos EER={e_all:.4f} umbral={t_all:.4f}", flush=True)

    threshold = round(float(np.mean(thr_all)), 2)
    print("\nPooled (solo hábiles): AUC=%.4f EER=%.4f" % (roc_auc_score(sk_y, sk_s), eer_point(sk_y, sk_s)[0]))
    print("Pooled (todos los negativos): AUC=%.4f EER=%.4f" % (roc_auc_score(all_y, all_s), eer_point(all_y, all_s)[0]))
    print("Umbrales por fold (todos): " + ", ".join(f"{t:.4f}" for t in thr_all))
    print("Umbrales por fold (hábiles): " + ", ".join(f"{t:.4f}" for t in thr_skilled))
    far = float(np.mean(np.array(skl_s) >= threshold))
    frr = float(np.mean(np.array(gen_s) < threshold))
    print(f"Umbral por defecto S-norm = {threshold} (media de umbrales EER, todos los pares)")
    print(f"Con ese umbral (hábiles): FAR={far:.4f} FRR={frr:.4f} | genuinas n={len(gen_s)} hábiles n={len(skl_s)}")

    out = {
        "source": "Model/build_snorm_assets.py (KFold 5, seed 42, generar_pares Random(1000+fold))",
        "model": "Exp 9a fold models (out-of-fold), S-norm",
        "score": "snorm",
        "threshold_default": threshold,
        "thresholds_per_fold": [round(t, 4) for t in thr_all],
        "thresholds_per_fold_skilled": [round(t, 4) for t in thr_skilled],
        "genuine": [round(s, 4) for s in gen_s],
        "skilled_forgery": [round(s, 4) for s in skl_s],
        "genuine_similarity": [round(s, 4) for s in gen_r],
        "skilled_forgery_similarity": [round(s, 4) for s in skl_r],
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Escrito: {args.output}")

    # Cohorte de producción: genuinas de las 25 personas con el modelo final.
    personas = sorted(p for p in os.listdir(base) if p.startswith("persona") and os.path.isdir(os.path.join(base, p)))
    paths = [g for p in personas for g in genuinas(base, p)]
    emb = embed_all(load_model(args.final_model), paths)
    cohort = np.stack([emb[p] for p in paths]).astype(np.float32)
    os.makedirs(os.path.dirname(args.cohort_output), exist_ok=True)
    np.save(args.cohort_output, cohort)
    print(f"Cohorte de producción: {cohort.shape} -> {args.cohort_output} (no versionar)")


if __name__ == "__main__":
    main()
