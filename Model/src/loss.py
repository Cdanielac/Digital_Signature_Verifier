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
