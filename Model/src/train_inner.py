"""Training with an inner validation split, used by the sensitivity check of Exp 8.

`train.py::train_and_eval_resnet` is left untouched so Exp 8 stays reproducible; the
transforms and hyperparameters below are deliberate copies of that function.
"""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .dataset import SiameseDataset
from .inner_validation import compute_metrics, is_skilled_pair, select_epoch
from .loss import ContrastiveLoss
from .model import SiameseResNet

EXP8_MODELS_DIR = os.path.join("Model", "models")
_NORMALIZE = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def check_models_dir(models_dir):
    """Refuses the Exp 8 checkpoint folder so its models are never overwritten."""
    if os.path.abspath(models_dir) == os.path.abspath(EXP8_MODELS_DIR):
        raise ValueError(f"models_dir no puede ser la carpeta de Exp 8 ({EXP8_MODELS_DIR})")


def _default_model_factory():
    return SiameseResNet(pretrained=True, freeze_layers=True)


def score_loader(model, loader, device):
    """Pairwise distances and labels for every pair in `loader` (eval mode, no grad)."""
    model.eval()
    dists, labels = [], []
    with torch.no_grad():
        for x1, x2, label in loader:
            e1, e2 = model(x1.to(device), x2.to(device))
            dists.extend(F.pairwise_distance(e1, e2).cpu().numpy())
            labels.extend(label.numpy())
    return np.array(dists), np.array(labels)


def train_with_inner_validation(train_pairs, val_pairs, test_pairs, device="cpu", epochs=15, patience=4,
                                batch_size=16, fold=None, models_dir="Model/models/sensitivity",
                                model_factory=None):
    """Trains a fixed number of epochs, logging val and test metrics at every epoch.

    The val curve and the test curve are each passed through `select_epoch`, so the caller can
    compare the test AUC at the val-selected epoch (unbiased) with the one at the test-selected
    epoch (Exp 8 rule). The checkpoint is saved only on the val rule: on strict val-AUC
    improvement, until the val patience is exhausted. Training itself never stops early.

    model_factory: callable returning the siamese model; only tests override the default.
    """
    check_models_dir(models_dir)
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, f"siamese_resnet_fold{fold}.pth")

    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomApply([T.RandomRotation(12)], p=0.7),
        T.RandomApply([T.RandomAffine(0, translate=(0.15, 0.15))], p=0.5),
        T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.4),
        T.RandomApply([T.GaussianBlur(kernel_size=3)], p=0.3),
        T.ToTensor(),
        _NORMALIZE,
        T.RandomErasing(p=0.2),
    ])
    eval_transform = T.Compose([T.Resize((224, 224)), T.ToTensor(), _NORMALIZE])

    train_dataset = SiameseDataset(train_pairs, transform=train_transform)
    val_dataset = SiameseDataset(val_pairs, transform=eval_transform)
    test_dataset = SiameseDataset(test_pairs, transform=eval_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = (model_factory or _default_model_factory)().to(device)
    criterion = ContrastiveLoss(margin=1.0)
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    fc_params = [p for n, p in model.named_parameters() if p.requires_grad and "fc" in n]
    optimizer = torch.optim.Adam(
        [{"params": backbone_params, "lr": 5e-6}, {"params": fc_params, "lr": 1e-5}],
        weight_decay=5e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    test_skilled = [bool(is_skilled_pair(r.img1, r.img2, r.label)) for r in test_dataset.pairs.itertuples()]
    fold_label = f"Fold {fold}" if fold is not None else "Entrenamiento"
    print(f"\n{'='*50}")
    print(f"{fold_label} | Dispositivo: {device}")
    print(f"Pares train: {len(train_dataset)} | val: {len(val_dataset)} | test: {len(test_dataset)}")

    history = []
    best_val_auc, val_without_improvement, val_frozen = 0.0, 0, False
    val_selected = None

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        total_loss = 0.0
        for x1, x2, label in train_loader:
            x1, x2, label = x1.to(device), x2.to(device), label.to(device)
            e1, e2 = model(x1, x2)
            loss = criterion(e1, e2, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        val_dists, val_labels = score_loader(model, val_loader, device)
        test_dists, test_labels = score_loader(model, test_loader, device)
        val_auc, val_eer, val_thr = compute_metrics(val_dists, val_labels)
        test_auc, test_eer, test_thr = compute_metrics(test_dists, test_labels)
        history.append({
            "epoch": epoch + 1,
            "loss": total_loss / len(train_loader),
            "val_auc": float(val_auc), "val_eer": float(val_eer), "val_thr": float(val_thr),
            "test_auc": float(test_auc), "test_eer": float(test_eer), "test_thr": float(test_thr),
        })

        # Online version of select_epoch on the val curve: keep state only until val patience runs out.
        if not val_frozen:
            if val_auc > best_val_auc:
                best_val_auc, val_without_improvement = val_auc, 0
                torch.save(model.state_dict(), model_path)
                val_selected = {
                    "dists": [float(d) for d in test_dists],
                    "labels": [int(l) for l in test_labels],
                    "skilled": list(test_skilled),
                    "val_thr": float(val_thr),
                }
            else:
                val_without_improvement += 1
                val_frozen = val_without_improvement >= patience
        print(f"Epoch [{epoch+1}/{epochs}] loss={history[-1]['loss']:.4f} | "
              f"val AUC={val_auc:.4f} EER={val_eer:.4f} | test AUC={test_auc:.4f} EER={test_eer:.4f} | "
              f"{time.time()-start_time:.1f}s")

    val_best_idx, val_stop_idx = select_epoch([r["val_auc"] for r in history], patience)
    test_best_idx, test_stop_idx = select_epoch([r["test_auc"] for r in history], patience)
    if val_selected is None:
        # Val AUC never exceeded 0.0, so nothing was saved: select_epoch picks index 0 in that case.
        raise RuntimeError("La AUC de validación nunca superó 0.0; no hay época seleccionada")
    return {
        "history": history,
        "val_best_idx": val_best_idx, "val_stop_idx": val_stop_idx,
        "test_best_idx": test_best_idx, "test_stop_idx": test_stop_idx,
        "val_selected": val_selected,
    }
