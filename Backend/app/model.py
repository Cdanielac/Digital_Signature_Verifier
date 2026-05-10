import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class SiameseResNet(nn.Module):
    """Arquitectura del modelo siamés de verificación de firmas.

    DEBE coincidir EXACTAMENTE con `Model/src/model.py` para poder cargar
    correctamente los pesos entrenados (`state_dict` keys deben matchear).
    """

    def __init__(self, embedding_dim=128, pretrained=True, freeze_layers=True):
        super(SiameseResNet, self).__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = resnet18(weights=weights)

        if freeze_layers:
            for name in ["conv1", "bn1", "layer1", "layer2"]:
                for param in getattr(resnet, name).parameters():
                    param.requires_grad = False

        modules = list(resnet.children())[:-1]
        self.backbone = nn.Sequential(*modules)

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
        return F.normalize(e, p=2, dim=1)

    def forward(self, x1, x2):
        e1 = self.forward_once(x1)
        e2 = self.forward_once(x2)
        return e1, e2
