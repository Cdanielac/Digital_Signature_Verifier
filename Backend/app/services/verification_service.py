import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from io import BytesIO
from typing import cast # Importamos cast para calmar a Pylance

from app.model_loader import model, device

# Transformaciones estándar de PyTorch
# Transformaciones estándar de PyTorch para modelos preentrenados (ResNet)
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    # Normalización estándar para imágenes RGB en ImageNet
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def verify_signatures(bytes1: bytes, bytes2: bytes, threshold: float = 0.8) -> dict:
    
    # Abrir imágenes desde los bytes y convertir a escala de grises
    img1 = Image.open(BytesIO(bytes1)).convert("RGB")
    img2 = Image.open(BytesIO(bytes2)).convert("RGB")

    # 1. Aplicamos las transformaciones
    t1 = transform(img1)
    t2 = transform(img2)

    # 2. Le aseguramos al editor (Pylance) que ahora son tensores
    t1 = cast(torch.Tensor, t1)
    t2 = cast(torch.Tensor, t2)

    # 3. Hacemos el unsqueeze y enviamos a la CPU/GPU (¡Ya no habrá error!)
    x1 = t1.unsqueeze(0).to(device)
    x2 = t2.unsqueeze(0).to(device)

    # Pasar por el modelo en modo evaluación
    model.eval()
    with torch.no_grad():
        e1, e2 = model(x1, x2)
        dist = F.pairwise_distance(e1, e2).item()

    # Calcular similitud y decisión
    similitud = 1.0 / (1.0 + dist)
    es_genuina = bool(similitud >= threshold)

    return {
        "distancia": round(dist, 4),
        "similitud": round(similitud, 4),
        "es_genuina": es_genuina
    }