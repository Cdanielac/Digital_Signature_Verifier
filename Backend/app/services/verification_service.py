"""Servicio de verificación de firmas — decisión por puntaje S-norm.

El modelo de producción (Exp 9a, entrenado por `train_final.py`) genera embeddings
L2-normalizados, por lo que la distancia euclídea está acotada en [0, 2] y la similitud
cruda 1 - dist/2 ∈ [0, 1]. Esa similitud depende de la escala de cada modelo entrenado
(su umbral EER cambia entre folds), así que la DECISIÓN se toma sobre el puntaje S-norm:
la similitud se normaliza respecto de la distribución de similitudes de cada firma contra
una cohorte de firmas genuinas conocidas (ver app/services/score_normalization.py).

  S-norm(a, b) = 0.5 * [ (sim - mu_b) / sd_b + (sim - mu_a) / sd_a ]

El umbral por defecto es la media de los umbrales EER de S-norm de la validación cruzada
de 5 folds del Exp 9a, y se lee de `reference/reference_scores.json` (generado por
`Model/build_snorm_assets.py`). La cohorte de producción (`cohort_embeddings.npy`) son los
embeddings de las 250 firmas genuinas del dataset con el modelo final. El usuario puede
subir el umbral en el frontend para ser más estricto o bajarlo para ser más permisivo.

La similitud y la distancia crudas se devuelven solo como información.

Antes de la inferencia, cada imagen pasa por `normalize_signature` para llevarla al mismo
formato que el dataset de entrenamiento (ver app/services/preprocessing.py). La respuesta
incluye ambas imágenes normalizadas en PNG base64 para mostrarlas en el frontend.
"""

import base64
from io import BytesIO
from typing import cast

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from app.model_loader import cohort, device, model
from app.services.preprocessing import normalize_signature
from app.services.decision import three_way_verdict
from app.services.reference_service import get_doubt_zone, load_reference_scores
from app.services.score_normalization import cohort_stats, similarity, snorm

# Mismo preprocesamiento que el set de TEST en entrenamiento (sin augmentation).
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Umbral de producción en unidades de S-norm (CV Exp 9a). Única fuente de verdad: el JSON
# de referencia, para que backend y gráficos del frontend nunca diverjan.
DEFAULT_THRESHOLD = float(load_reference_scores()["threshold_default"])
# Tolerancia por defecto de la zona de duda (10 %): ver app/services/decision.py.
DEFAULT_TOLERANCE = 0.10


def score_pair(e1, e2, cohort_matrix) -> tuple:
    """(distancia, similitud cruda, puntaje S-norm) de dos embeddings L2-normalizados."""
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    dist = float(np.linalg.norm(e1 - e2))
    sim = similarity(e1, e2)
    puntaje = snorm(sim, cohort_stats(e1, cohort_matrix), cohort_stats(e2, cohort_matrix))
    return dist, sim, puntaje


def verify_signatures(
    bytes1: bytes,
    bytes2: bytes,
    threshold: float = DEFAULT_THRESHOLD,
    tolerancia: float = DEFAULT_TOLERANCE,
) -> dict:
    if model is None:
        raise RuntimeError(
            "Modelo no cargado. Verifica que Backend/app/weights/siamese_resnet_exp9_final.pth exista."
        )
    if cohort is None:
        raise RuntimeError(
            "Cohorte de normalización no encontrada: ejecutar python Model/build_snorm_assets.py"
        )

    norm1 = normalize_signature(Image.open(BytesIO(bytes1)))
    norm2 = normalize_signature(Image.open(BytesIO(bytes2)))
    img1 = norm1.convert("RGB")
    img2 = norm2.convert("RGB")

    t1 = cast(torch.Tensor, transform(img1))
    t2 = cast(torch.Tensor, transform(img2))

    x1 = t1.unsqueeze(0).to(device)
    x2 = t2.unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        e1, e2 = model(x1, x2)

    dist, sim, puntaje = score_pair(e1[0].cpu().numpy(), e2[0].cpu().numpy(), cohort)
    similitud = max(0.0, min(1.0, sim))  # solo informativa; la decisión usa el puntaje
    es_genuina = bool(puntaje >= threshold)  # binario en el umbral (compatibilidad)
    zona = get_doubt_zone(tolerancia)
    veredicto = three_way_verdict(puntaje, zona, threshold)

    return {
        "distancia": round(dist, 4),
        "similitud": round(similitud, 4),
        "puntaje": round(puntaje, 4),
        "threshold_aplicado": round(threshold, 4),
        "es_genuina": es_genuina,
        "veredicto": veredicto,
        "zona_duda": [round(zona[0], 4), round(zona[1], 4)] if zona else None,
        "tolerancia": tolerancia,
        "imagen_normalizada_1": _to_png_base64(norm1),
        "imagen_normalizada_2": _to_png_base64(norm2),
    }


def _to_png_base64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
