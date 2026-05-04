from fastapi import FastAPI, UploadFile, File
from Model.src.model import SiameseResNet
import torch
import torchvision.transforms as T
from PIL import Image
import io

app = FastAPI()

# Cargar modelo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SiameseResNet(pretrained=False, freeze_layers=False).to(device)
model.load_state_dict(torch.load("data/siamese_resnet.pth", map_location=device))
model.eval()

# Transformaciones
transform = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.post("/verify/")
async def verify(file1: UploadFile = File(...), file2: UploadFile = File(...), threshold: float = 0.8):
    img1 = Image.open(io.BytesIO(await file1.read())).convert("RGB")
    img2 = Image.open(io.BytesIO(await file2.read())).convert("RGB")

    t1 = transform(img1)
    t2 = transform(img2)

    if not isinstance(t1, torch.Tensor) or not isinstance(t2, torch.Tensor):
        raise ValueError("La transformación no devolvió un Tensor.")

    x1 = t1.unsqueeze(0).to(device)
    x2 = t2.unsqueeze(0).to(device)

    with torch.no_grad():
        e1, e2 = model(x1, x2)
        dist = torch.nn.functional.pairwise_distance(e1, e2).item()

    # Similitud = 1 - distancia normalizada (ejemplo simple)
    similitud = 1 / (1 + dist)

    return {
        "distancia": dist,
        "similitud": similitud,
        "umbral": threshold,
        "resultado": "genuina" if similitud >= threshold else "falsa"
    }
