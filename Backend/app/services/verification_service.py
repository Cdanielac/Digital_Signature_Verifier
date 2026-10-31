"""Servicio de verificación de firmas — geometría calibrada con el modelo de producción.

El modelo de producción (entrenado por `train_final.py`) usa embeddings L2-normalizados,
por lo que la distancia euclídea está acotada en [0, 2]. Esto permite definir una
similitud geométricamente significativa: similitud = 1 - dist/2 ∈ [0, 1].

Threshold por defecto (0.710) calibrado a partir del 5-fold CV del Exp 9a:
  - distancia de corte: 0.5802 (media de los umbrales EER de los 5 folds)
  - similitud equivalente: 1 - 0.5802/2 = 0.710

El usuario puede ajustar el threshold en el frontend para hacer el sistema más estricto
(threshold > 0.710) o más permisivo (threshold < 0.710).

Antes de la inferencia, cada imagen pasa por `normalize_signature` para llevarla al mismo
formato que el dataset de entrenamiento (ver app/services/preprocessing.py). La respuesta
incluye ambas imágenes normalizadas en PNG base64 para mostrarlas en el frontend.
"""

import base64
from io import BytesIO
from typing import cast

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from app.model_loader import device, model
from app.services.preprocessing import normalize_signature

# Mismo preprocesamiento que el set de TEST en entrenamiento (sin augmentation).
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Threshold de producción calibrado vía 5-fold CV (Exp 9a).
# Ver EXPERIMENTS.md y train_final.py para la derivación.
DEFAULT_THRESHOLD = 0.710


def verify_signatures(bytes1: bytes, bytes2: bytes, threshold: float = DEFAULT_THRESHOLD) -> dict:
    if model is None:
        raise RuntimeError(
            "Modelo no cargado. Verifica que Backend/app/weights/siamese_resnet.pth exista."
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
        dist = F.pairwise_distance(e1, e2).item()

    # Embeddings L2-normalizados → distancia ∈ [0, 2] → similitud ∈ [0, 1]
    similitud = max(0.0, min(1.0, 1.0 - dist / 2.0))
    es_genuina = bool(similitud >= threshold)

    return {
        "distancia": round(dist, 4),
        "similitud": round(similitud, 4),
        "threshold_aplicado": round(threshold, 4),
        "es_genuina": es_genuina,
        "imagen_normalizada_1": _to_png_base64(norm1),
        "imagen_normalizada_2": _to_png_base64(norm2),
    }


def _to_png_base64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
