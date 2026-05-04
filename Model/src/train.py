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
from .loss import ContrastiveLoss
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
    model = SiameseResNet(pretrained=True, freeze_layers=False).to(device)
    model = SiameseResNet(pretrained=True, freeze_layers=False).to(device)
    for param in model.parameters():
        param.requires_grad = False

    # 3. Descongelamos SOLO los bloques finales (layer3 y layer4) y la capa final de clasificación
    # Nota: Asumo que dentro de tu SiameseResNet, el modelo base de PyTorch se llama algo como 'resnet' o 'backbone'.
    # Si al imprimir tu modelo los nombres cambian, adaptaremos esta parte.
    """for name, param in model.named_parameters():
        if "layer3" in name or "layer4" in name or "fc" in name:
            param.requires_grad = True
            print(f"Descongelando capa para aprendizaje: {name}") """

    # 3. Descongelamos los bloques convolucionales profundos y la capa final
    for name, param in model.named_parameters():
        # Ahora sí apuntamos a los nombres internos correctos
        if "backbone.6" in name or "backbone.7" in name or "fc" in name:
            param.requires_grad = True
            print(f"Descongelando capa: {name}")  
        
    criterion = ContrastiveLoss(margin=0.5)
    # criterion = ContrastiveLoss(margin=1.0) 
    # Reduce el lr a 1e-5. 
    # El weight_decay (regularización L2) ayuda a evitar que el modelo memorice
    #optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
    # optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    # Mantenemos el learning rate bajo (1e-5) porque estamos afinando pesos ya aprendidos.
    # El comando filter() se asegura de pasar solo las capas descongeladas.
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5, weight_decay=1e-4)
    # Define el scheduler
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