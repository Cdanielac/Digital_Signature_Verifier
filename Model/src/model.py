import torch.nn as nn
import torchvision.models as models

import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class SiameseResNet(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=True, freeze_layers=False):
        super(SiameseResNet, self).__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = resnet18(weights=weights)

       # Congelar capas iniciales
        """if freeze_layers:
            for param in resnet.layer1.parameters():
                param.requires_grad = False
            for param in resnet.layer2.parameters():
                param.requires_grad = False """
        # Congelar TODO el backbone de la ResNet
        if freeze_layers:
            for param in resnet.parameters():
                param.requires_grad = False

        # Quitar la última FC
        modules = list(resnet.children())[:-1]
        self.backbone = nn.Sequential(*modules)

        # Nueva proyección con Dropout
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, embedding_dim)
        )

    def forward_once(self, x):
        f = self.backbone(x)
        return self.fc(f)

    def forward(self, x1, x2):
        e1 = self.forward_once(x1)
        e2 = self.forward_once(x2)
        return e1, e2
