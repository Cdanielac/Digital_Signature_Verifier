"""Servicio de verificación de firmas — Exp 8, decisión por similitud cruda con zona de duda.

El modelo de producción (Exp 8, `weights/siamese_resnet_final.pth`) genera embeddings
L2-normalizados, por lo que la distancia euclídea está acotada en [0, 2] y la similitud
1 - dist/2 ∈ [0, 1]. La DECISIÓN se toma directamente sobre esa similitud:

  es_genuina = similitud >= umbral

El umbral por defecto (0.668) es el de la tesis y se lee de `reference/reference_scores.json`
(generado por `Model/build_reference_scores.py` con los modelos por fold del Exp 8). El
usuario puede subirlo en el frontend para ser más estricto o bajarlo para ser más permisivo.

Además se devuelve un veredicto de tres vías (genuina / dudosa / falsificada): la zona de
duda se calcula con las distribuciones out-of-fold del mismo JSON y la tolerancia elegida
(ver app/services/decision.py).

Antes de la inferencia, cada imagen pasa por `normalize_signature` para llevarla al mismo
formato que el dataset de entrenamiento (ver app/services/preprocessing.py). La respuesta
incluye ambas imágenes normalizadas en PNG base64 para mostrarlas en el frontend.
"""

import base64
from io import BytesIO
from typing import cast

import torch
import torchvision.transforms as T
from PIL import Image

from app.model_loader import device, model
from app.services.preprocessing import normalize_signature
from app.services.decision import three_way_verdict
from app.services.reference_service import get_doubt_zone, load_reference_scores

# Mismo preprocesamiento que el set de TEST en entrenamiento (sin augmentation).
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Umbral de producción en unidades de similitud (Exp 8: 0.668). Única fuente de verdad: el JSON
# de referencia, para que backend y gráficos del frontend nunca diverjan.
DEFAULT_THRESHOLD = float(load_reference_scores()["threshold_default"])
# Tolerancia por defecto de la zona de duda (10 %): ver app/services/decision.py.
DEFAULT_TOLERANCE = 0.10


def verify_signatures(
    bytes1: bytes,
    bytes2: bytes,
    threshold: float = DEFAULT_THRESHOLD,
    tolerancia: float = DEFAULT_TOLERANCE,
) -> dict:
    if model is None:
        raise RuntimeError(
            "Modelo no cargado. Verifica que Backend/app/weights/siamese_resnet_final.pth exista."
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

    # Embeddings L2-normalizados: distancia en [0, 2], similitud 1 - dist/2 en [0, 1].
    dist = torch.nn.functional.pairwise_distance(e1, e2).item()
    similitud = max(0.0, min(1.0, 1.0 - dist / 2.0))
    es_genuina = bool(similitud >= threshold)  # binario en el umbral (compatibilidad)
    zona = get_doubt_zone(tolerancia)
    veredicto = three_way_verdict(similitud, zona, threshold)

    return {
        "distancia": round(dist, 4),
        "similitud": round(similitud, 4),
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
