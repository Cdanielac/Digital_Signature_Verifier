import os
import torch

# Importación local, nativa y sin trucos. ¡Python lo encontrará siempre!
from app.model import SiameseResNet 

# Calcular la ruta absoluta a la carpeta 'weights' dentro de 'app'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Modelo final del Exp 9a (todos los pares genuina-falsa en entrenamiento).
# El del Exp 8 queda en weights/siamese_resnet_final.pth por si hay que volver atrás.
MODEL_PATH = os.path.join(BASE_DIR, "weights", "siamese_resnet_exp9_final.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(MODEL_PATH):
    print(f"[WARN] Modelo no encontrado. Ruta esperada: {MODEL_PATH}")
    model = None
else:
    model = SiameseResNet(pretrained=False, freeze_layers=True).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("[OK] Modelo cargado exitosamente")