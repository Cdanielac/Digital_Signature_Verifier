""" import torch
import torch.nn as nn
import torch.nn.functional as F

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, e1, e2, label):
        dist = F.pairwise_distance(e1, e2, p=2)
        loss_pos = label * torch.pow(dist, 2)
        loss_neg = (1 - label) * torch.pow(torch.clamp(self.margin - dist, min=0.0), 2)
        return torch.mean(loss_pos + loss_neg)
 """
 
import torch
import torch.nn as nn
import torch.nn.functional as F

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, e1, e2, label):
        dist = F.pairwise_distance(e1, e2, p=2)
        loss_pos = label * torch.pow(dist, 2)
        loss_neg = (1 - label) * torch.pow(torch.clamp(self.margin - dist, min=0.0), 2)
        return torch.mean(loss_pos + loss_neg)

class OHEMContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0, ohem_ratio=0.5):
        """
        ohem_ratio: Fracción de los peores ejemplos que se usarán para aprender.
        0.5 significa que en un batch de 16, solo aprenderá de los 8 peores.
        """
        super(OHEMContrastiveLoss, self).__init__()
        self.margin = margin
        self.ohem_ratio = ohem_ratio 

    def forward(self, e1, e2, label):
        dist = F.pairwise_distance(e1, e2, p=2)
        
        # 1. Calculamos la pérdida individual para CADA par en el batch
        loss_pos = label * torch.pow(dist, 2)
        loss_neg = (1 - label) * torch.pow(torch.clamp(self.margin - dist, min=0.0), 2)
        
        # Este array tiene 16 valores (las 16 pérdidas del batch)
        batch_losses = loss_pos + loss_neg 
        
        # 2. Determinamos cuántos "Hard Examples" vamos a usar
        batch_size = batch_losses.size(0)
        num_hard_examples = int(batch_size * self.ohem_ratio)
        
        # Protección por si el batch es muy chico
        if num_hard_examples == 0:
            num_hard_examples = 1
            
        # 3. Ordenamos las pérdidas de MAYOR a MENOR (descendente). 
        # Los números más altos son los pares donde la red se equivocó más.
        sorted_losses, _ = torch.sort(batch_losses, descending=True)
        
        # 4. Nos quedamos SOLO con los peores casos
        hard_losses = sorted_losses[:num_hard_examples]
        
        # 5. Promediamos y devolvemos solo la pérdida de los peores casos
        return torch.mean(hard_losses)