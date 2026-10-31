import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .dataset import SiameseDataset
from .loss import ContrastiveLoss
from .model import SiameseResNet
from .transforms import PadToSquare
from .visualization import plot_roc_eer


def train_and_eval_resnet(train_csv, test_csv, device="cpu", epochs=15, batch_size=16, fold=None, patience=4,
                          pad_square=False, models_dir="Model/models"):
    """
    Función principal de entrenamiento y evaluación.
    Las transformaciones se definen internamente para asegurar que el set de test
    no sufra distorsiones.

    pad_square: rellena a cuadrado (blanco) antes del Resize, en train y test (Exp 9b).
    models_dir: carpeta donde se guardan los modelos (por defecto la de Exp 8).
    """
    pad = [PadToSquare()] if pad_square else []

    # 1. Definición de Transformaciones
    # ENTRENAMIENTO: Aplicamos Data Augmentation para que el modelo aprenda trazos, no posiciones.
    train_transform = T.Compose(pad + [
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
    test_transform = T.Compose(pad + [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. Carga de Datasets
    train_dataset = SiameseDataset(train_csv, transform=train_transform)
    test_dataset = SiameseDataset(test_csv, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 3. Inicialización de Modelo, Pérdida y Optimizador
    model = SiameseResNet(pretrained=True, freeze_layers=True).to(device)

    # margin=1.0 calibrado para embeddings L2-normalizados (distancia acotada en [0, 2]).
    criterion = ContrastiveLoss(margin=1.0)

    # Discriminative learning rates (técnica fast.ai/ULMFiT): el backbone ya tiene
    # representaciones útiles de ImageNet — necesita menor LR. El FC head se entrena
    # desde cero — tolera LR mayor. Esto reduce overfit del backbone.
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    fc_params = [p for n, p in model.named_parameters() if p.requires_grad and "fc" in n]

    # weight_decay 5e-4 (5x más fuerte que Exp5) para combatir overfitting observado.
    optimizer = torch.optim.Adam(
        [
            {"params": backbone_params, "lr": 5e-6},
            {"params": fc_params, "lr": 1e-5},
        ],
        weight_decay=5e-4,
    )

    # CosineAnnealingLR: decay determinístico — más estable que ReduceLROnPlateau
    # frente al ruido de la loss en datasets chicos.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    fold_label = f"Fold {fold}" if fold is not None else "Entrenamiento"
    print(f"\n{'='*50}")
    print(f"{fold_label} | Dispositivo: {device}")
    print(f"Pares de entrenamiento: {len(train_dataset)} | Pares de test: {len(test_dataset)}")

    model_path = os.path.join(models_dir, f"siamese_resnet_fold{fold}.pth" if fold is not None else "siamese_resnet_3.pth")
    os.makedirs(models_dir, exist_ok=True)
    best_auc = 0.0
    best_eer = 1.0
    best_eer_threshold = 0.0
    best_epoch = 0
    epochs_sin_mejora = 0  # contador para early stopping

    def evaluate():
        model.eval()
        all_dists, all_labels = [], []
        with torch.no_grad():
            for x1, x2, label in test_loader:
                x1, x2, label = x1.to(device), x2.to(device), label.to(device)
                e1, e2 = model(x1, x2)
                dist = F.pairwise_distance(e1, e2)
                all_dists.extend(dist.cpu().numpy())
                all_labels.extend(label.cpu().numpy())
        from sklearn.metrics import roc_curve, auc as sk_auc
        fpr, tpr, thresholds = roc_curve(all_labels, -np.array(all_dists))
        roc_auc = sk_auc(fpr, tpr)
        fnr = 1 - tpr
        idx = np.argmin(np.abs(fpr - fnr))
        eer = (fpr[idx] + fnr[idx]) / 2
        return roc_auc, eer, thresholds[idx]

    # 4. Bucle de Entrenamiento con evaluación por época
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        total_loss = 0

        for x1, x2, label in train_loader:
            x1, x2, label = x1.to(device), x2.to(device), label.to(device)
            e1, e2 = model(x1, x2)
            loss = criterion(e1, e2, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        end_time = time.time()
        avg_loss = total_loss / len(train_loader)
        scheduler.step()
        # Mostramos los dos LRs (backbone y fc) por estar usando discriminative LR.
        lr_backbone = optimizer.param_groups[0]['lr']
        lr_fc = optimizer.param_groups[1]['lr']

        epoch_auc, epoch_eer, epoch_thr = evaluate()
        marker = " <-- MEJOR" if epoch_auc > best_auc else ""
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} - AUC: {epoch_auc:.4f} - EER: {epoch_eer:.4f} - LR(bb/fc): {lr_backbone:.2e}/{lr_fc:.2e} - Tiempo: {end_time-start_time:.2f}s{marker}")

        if epoch_auc > best_auc:
            best_auc = epoch_auc
            best_eer = epoch_eer
            best_eer_threshold = epoch_thr
            best_epoch = epoch + 1
            torch.save(model.state_dict(), model_path)
            epochs_sin_mejora = 0
        else:
            epochs_sin_mejora += 1
            if epochs_sin_mejora >= patience:
                print(f"Early stopping en epoch {epoch+1} - {patience} epochs sin mejora de AUC")
                break

    print(f"Mejor {fold_label}: AUC={best_auc:.4f}, EER={best_eer:.4f}, Umbral={best_eer_threshold:.4f} (epoch {best_epoch})")
    return best_auc, best_eer, best_eer_threshold
