import os

import torch

# Importación local, nativa y sin trucos. ¡Python lo encontrará siempre!
from app.model import SiameseResNet 

# Calcular la ruta absoluta a la carpeta 'weights' dentro de 'app'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Modelo final del Exp 8 (decisión por similitud cruda, umbral 0.668).
# Los pesos y la cohorte del Exp 9a (S-norm, resultado preliminar) viven en la rama
# `feature/exp9-snorm` (tag `exp9-snorm-preliminar`); no se usan en este prototipo.
MODEL_PATH = os.path.join(BASE_DIR, "weights", "siamese_resnet_final.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not os.path.exists(MODEL_PATH):
    print(f"[WARN] Modelo no encontrado. Ruta esperada: {MODEL_PATH}")
    model = None
else:
    model = SiameseResNet(pretrained=False, freeze_layers=True).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("[OK] Modelo cargado exitosamente")
