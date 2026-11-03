"""Genera los puntajes de referencia out-of-fold del Exp 8 (similitud cruda) para el backend y el frontend.

Cada par de test se puntúa con el modelo del fold que NO vio a esas personas. Los folds
salen de `Model.src.folds.fold_splits` (corrige el orden de carpetas persona01..persona25)
y los pares de test, de `generar_pares(..., modo="test", rng=random.Random(1000 + fold))`,
exactamente igual que `compare_experiments.py`. Se conservan los pares genuina-genuina y las
falsificaciones hábiles (genuina vs falsa de la misma persona).

Escribe `Backend/app/reference/reference_scores.json`. El umbral por defecto (0.668) es el
valor de la tesis (Exp 8): no se recalcula. Los umbrales EER por fold son solo informativos.

Uso (desde la raíz del repo):
    python Model/build_reference_scores.py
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

THRESHOLD_DEFAULT = 0.668
TOLERANCIAS = (0.05, 0.10, 0.15, 0.20)

TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _cargar_doubt_zone():
    """Importa por ruta la regla de zona de duda del backend (evita choques con otro paquete `app`)."""
    path = os.path.join(ROOT, "Backend", "app", "services", "decision.py")
    spec = importlib.util.spec_from_file_location("decision", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.doubt_zone


def similitud(e1, e2):
    """Similitud 1 - dist/2 entre dos embeddings L2-normalizados."""
    return float(1.0 - np.linalg.norm(np.asarray(e1, float) - np.asarray(e2, float)) / 2.0)


def eer_point(labels, scores):
    """(EER, umbral) donde FPR y FNR se igualan; etiqueta 1 = genuina."""
    fpr, tpr, thr = roc_curve(labels, scores)
    i = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2), float(thr[i])


def es_habil(img1, img2, label):
    """Falsificación hábil: par negativo de la misma persona (genuina vs falsa propia)."""
    return label == 0 and os.path.dirname(img1) == os.path.dirname(img2)


def embed_all(model, paths, batch=32):
    """Embeddings L2-normalizados (numpy) por ruta."""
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--firmas-base", default=os.path.join(ROOT, "Model", "firmas_normalizadas"))
    ap.add_argument("--models-dir", default=os.path.join(ROOT, "Model", "models", "Models"))
    ap.add_argument("--output", default=os.path.join(ROOT, "Backend", "app", "reference", "reference_scores.json"))
    args = ap.parse_args()
    base = args.firmas_base

    gen, skl = [], []
    all_y, all_s, sk_y, sk_s = [], [], [], []
    thr_all = []
    auc_sk_f, auc_all_f = [], []

    for k, (_, test) in enumerate(fold_splits(base), 1):
        model = load_model(os.path.join(args.models_dir, f"siamese_resnet_fold{k}.pth"))
        pares = generar_pares(test, base, modo="test", rng=random.Random(1000 + k))
        emb = embed_all(model, sorted({a for a, _, _ in pares} | {b for _, b, _ in pares}))
        rows = [(y, es_habil(a, b, y), similitud(emb[a], emb[b])) for a, b, y in pares]

        ys = [y for y, _, _ in rows]
        ss = [s for _, _, s in rows]
        sk = [(y, s) for y, h, s in rows if y == 1 or h]
        sk_ys, sk_ss = zip(*sk)
        e_all, t_all = eer_point(ys, ss)
        e_sk, _ = eer_point(sk_ys, sk_ss)
        auc_all, auc_sk = roc_auc_score(ys, ss), roc_auc_score(sk_ys, sk_ss)
        auc_all_f.append(auc_all)
        auc_sk_f.append(auc_sk)
        thr_all.append(t_all)
        all_y += ys
        all_s += ss
        sk_y += sk_ys
        sk_s += sk_ss
        for y, h, s in rows:
            if y == 1:
                gen.append(s)
            elif h:
                skl.append(s)
        print(f"Fold {k}: pares={len(rows)} | hábiles AUC={auc_sk:.4f} EER={e_sk:.4f} "
              f"| todos AUC={auc_all:.4f} EER={e_all:.4f} umbral EER={t_all:.4f}", flush=True)

    print(f"\nMedia por fold: hábiles AUC={np.mean(auc_sk_f):.4f} (esperado ~0.7994) | "
          f"todos AUC={np.mean(auc_all_f):.4f} (esperado ~0.8471)")
    print("Pooled (solo hábiles): AUC=%.4f EER=%.4f" % (roc_auc_score(sk_y, sk_s), eer_point(sk_y, sk_s)[0]))
    print("Pooled (todos los negativos): AUC=%.4f EER=%.4f" % (roc_auc_score(all_y, all_s), eer_point(all_y, all_s)[0]))
    print("Umbrales EER por fold (similitud): " + ", ".join(f"{t:.4f}" for t in thr_all))

    far = float(np.mean(np.array(skl) >= THRESHOLD_DEFAULT))
    frr = float(np.mean(np.array(gen) < THRESHOLD_DEFAULT))
    print(f"Con umbral {THRESHOLD_DEFAULT} (hábiles): FAR={far:.4f} FRR={frr:.4f} | "
          f"genuinas n={len(gen)} hábiles n={len(skl)}")
    doubt_zone = _cargar_doubt_zone()
    for tol in TOLERANCIAS:
        z = doubt_zone(gen, skl, tol)
        txt = "sin zona" if z is None else f"[{z[0]:.3f}, {z[1]:.3f})"
        print(f"Zona de duda {tol:.0%}: {txt}")

    out = {
        "source": "Model/build_reference_scores.py (KFold 5, seed 42, generar_pares Random(1000+fold))",
        "model": "Exp 8 fold models (out-of-fold)",
        "score": "similitud",
        "threshold_default": THRESHOLD_DEFAULT,
        "thresholds_per_fold": [round(t, 4) for t in thr_all],
        "genuine": [round(s, 4) for s in gen],
        "skilled_forgery": [round(s, 4) for s in skl],
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"Escrito: {args.output}")


if __name__ == "__main__":
    main()
