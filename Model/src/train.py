from xml.parsers.expat import model

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader
import numpy as np
import time
import os

# Importaciones de tus otros módulos
from .dataset import SiameseDataset
from .loss import ContrastiveLoss, OHEMContrastiveLoss
from .model import SiameseResNet
from .visualization import plot_roc_eer

def train_and_eval_resnet(train_csv, test_csv, device="cpu", epochs=20, batch_size=16):
    """
    Función principal de entrenamiento y evaluación.
    Las transformaciones se definen internamente para asegurar que el set de test 
    no sufra distorsiones.
    """
    
    # 1. Definición de Transformaciones
    # ENTRENAMIENTO: Aplicamos Data Augmentation para que el modelo aprenda trazos, no posiciones.
    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomApply([T.RandomRotation(12)], p=0.7),
        T.RandomApply([T.RandomAffine(0, translate=(0.15, 0.15))], p=0.5),
        T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.4),
        T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.2) 
    ])

    # TEST: Sin distorsiones, solo el preprocesamiento básico para la ResNet.
    test_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. Carga de Datasets
    train_dataset = SiameseDataset(train_csv, transform=train_transform)
    test_dataset = SiameseDataset(test_csv, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 3. Inicialización de Modelo, Pérdida y Optimizado
    
    # 1. Instanciamos el modelo con freeze_layers=True. 
    # Tu clase SiameseResNet ya se encarga de congelar el backbone internamente.
    model = SiameseResNet(pretrained=True, freeze_layers=True).to(device)
    
    # ELIMINAMOS TODOS LOS BUCLES FOR QUE DESCONGELABAN EL BACKBONE.6 Y .7

    # 2. Pérdida con Hard Negative Mining (OHEM)
    criterion = OHEMContrastiveLoss(margin=0.5, ohem_ratio=0.5)    

    # 3. Optimizador (Solo le pasamos los parámetros que requieren gradiente, es decir, tu capa fc)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5, weight_decay=1e-4)
    
    # 4. Define el scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    print(f"Entrenando en: {device}")
    print(f"Pares de entrenamiento: {len(train_dataset)}")
    print(f"Pares de test: {len(test_dataset)}")

    # 4. Bucle de Entrenamiento
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        total_loss = 0
        
        for x1, x2, label in train_loader:
            x1, x2, label = x1.to(device), x2.to(device), label.to(device)
            
            # Forward
            e1, e2 = model(x1, x2)
            loss = criterion(e1, e2, label)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        # ... (tu código de entrenamiento de la época) ...
        end_time = time.time()
        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} - LR: {current_lr} - Tiempo: {end_time-start_time:.2f}s")

    # 5. Evaluación Final
    print("\nEvaluando modelo final...")
    model.eval()
    all_dists = []
    all_labels = []
    
    with torch.no_grad():
        for x1, x2, label in test_loader:
            x1, x2, label = x1.to(device), x2.to(device), label.to(device)
            e1, e2 = model(x1, x2)
            
            # Calculamos la distancia euclídea entre los embeddings
            dist = F.pairwise_distance(e1, e2)
            
            all_dists.extend(dist.cpu().numpy())
            all_labels.extend(label.cpu().numpy())

    # 6. Visualización de Resultados
    # Llamamos a tu función de visualization.py
    roc_auc, eer, eer_threshold = plot_roc_eer(all_dists, all_labels)
    
    # 7. Guardar el modelo entrenado
    # Creamos la carpeta si no existe
    os.makedirs("Model/models", exist_ok=True)
    torch.save(model.state_dict(), "Model/models/siamese_resnet_3.pth")
    print(f"Modelo guardado en Model/models/siamese_resnet_3.pth")

    return roc_auc, eer, eer_threshold