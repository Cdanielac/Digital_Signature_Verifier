import os

import numpy as np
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

# Cohorte de normalización S-norm: embeddings de las 250 firmas genuinas de las 25 personas
# del dataset, calculados con el modelo final (Model/build_snorm_assets.py). Son plantillas
# biométricas: el archivo está en .gitignore y se genera localmente.
COHORT_PATH = os.path.join(BASE_DIR, "reference", "cohort_embeddings.npy")

if not os.path.exists(COHORT_PATH):
    print(f"[WARN] Cohorte de normalización no encontrada. Ruta esperada: {COHORT_PATH}")
    cohort = None
else:
    cohort = np.load(COHORT_PATH).astype(np.float32)
    print(f"[OK] Cohorte de normalización cargada: {cohort.shape}")
