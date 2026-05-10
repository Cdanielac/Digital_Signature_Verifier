import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class SiameseResNet(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=True, freeze_layers=True):
        super(SiameseResNet, self).__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = resnet18(weights=weights)

        # Congelamos solo capas tempranas (features genéricos de ImageNet).
        # layer3, layer4 y fc quedan entrenables para adaptar features de alto nivel
        # a los patrones de trazo/textura propios de las firmas.
        if freeze_layers:
            for name in ["conv1", "bn1", "layer1", "layer2"]:
                for param in getattr(resnet, name).parameters():
                    param.requires_grad = False

        # Quitamos la última FC original de la ResNet
        modules = list(resnet.children())[:-1]
        self.backbone = nn.Sequential(*modules)

        # FC head con BatchNorm: estabiliza la distribución antes de ReLU
        # cuando layer3/layer4 están entrenables y desplazan su output cada epoch.
        # Dropout 0.6: regularización agresiva — Exp5 mostró overfitting temprano (epoch 1-6).
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(256, embedding_dim),
        )

    def forward_once(self, x):
        f = self.backbone(x)
        e = self.fc(f)
        # L2-norm: embeddings sobre la hiper-esfera unitaria. Esto vuelve geométricamente
        # significativo el margin de ContrastiveLoss (distancia acotada en [0, 2]).
        return F.normalize(e, p=2, dim=1)

    def forward(self, x1, x2):
        e1 = self.forward_once(x1)
        e2 = self.forward_once(x2)
        return e1, e2
