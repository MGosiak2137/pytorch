import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights


class SimpleCNN(nn.Module):
    """
    Prosty ręczny model CNN z mniejszą liczbą warstw.
    Spełnia wymaganie: mniej warstw w PyTorchu, napisane ręcznie.
    """
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_densenet(num_classes):
    """DenseNet121 trenowany od zera, bez pretrainingu."""
    model = densenet121(weights=None)
    model.classifier = nn.Linear(1024, num_classes)
    return model


def get_densenet_pretrained(num_classes, freeze_features=False):
    """
    DenseNet121 z pretrainingiem na ImageNet.
    freeze_features=True trenuje głównie klasyfikator.
    freeze_features=False wykonuje fine-tuning całego modelu.
    """
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)

    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False

    model.classifier = nn.Linear(1024, num_classes)
    return model


def get_simple_cnn(num_classes):
    return SimpleCNN(num_classes)


def get_vit_small(num_classes):
    """
    Mały Vision Transformer.
    Wymaga biblioteki timm: pip install timm
    Model: vit_tiny_patch16_224, pretrained=True.
    """
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "Brakuje biblioteki timm. Zainstaluj ją poleceniem: pip install timm"
        ) from exc

    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=True,
        num_classes=num_classes,
    )
    return model


def get_model(model_name, num_classes):
    model_name = model_name.lower()

    if model_name == "densenet":
        return get_densenet(num_classes)

    if model_name == "densenet_pretrained":
        return get_densenet_pretrained(num_classes)

    if model_name == "simple_cnn":
        return get_simple_cnn(num_classes)

    if model_name == "vit_small":
        return get_vit_small(num_classes)

    raise ValueError(
        "Nieznany model. Użyj: densenet, densenet_pretrained, simple_cnn, vit_small."
    )
