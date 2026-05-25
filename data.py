import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset


def get_dataloaders(
    dataset_name,
    batch_size=16,
    augment=False,
    image_size=32,
    train_subset=1000,
    test_subset=500,
):
    """
    Zwraca trainloader, testloader oraz liczbę klas.

    dataset_name: CIFAR10, CIFAR100 albo SVHN
    augment: True -> augmentacja tylko na zbiorze treningowym
    image_size: 32 dla własnego CNN/DenseNet od zera, 224 dla modeli pretrained/ViT
    train_subset/test_subset: można ograniczyć dane, żeby trening trwał krócej
    """

    # Normalizacja dobrana uniwersalnie do obrazów RGB.
    # Dla modeli pretrained można też użyć ImageNet mean/std, ale ta wersja jest prostsza
    # i działa dla wszystkich eksperymentów w projekcie.
    normalize = transforms.Normalize((0.5, 0.5, 0.5),
                                     (0.5, 0.5, 0.5))

    if augment:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])

    dataset_name = dataset_name.upper()

    if dataset_name == "CIFAR10":
        trainset = torchvision.datasets.CIFAR10(
            root="./data", train=True, download=True, transform=train_transform
        )
        testset = torchvision.datasets.CIFAR10(
            root="./data", train=False, download=True, transform=test_transform
        )
        num_classes = 10

    elif dataset_name == "CIFAR100":
        trainset = torchvision.datasets.CIFAR100(
            root="./data", train=True, download=True, transform=train_transform
        )
        testset = torchvision.datasets.CIFAR100(
            root="./data", train=False, download=True, transform=test_transform
        )
        num_classes = 100

    elif dataset_name == "SVHN":
        trainset = torchvision.datasets.SVHN(
            root="./data", split="train", download=True, transform=train_transform
        )
        testset = torchvision.datasets.SVHN(
            root="./data", split="test", download=True, transform=test_transform
        )
        num_classes = 10

    else:
        raise ValueError("Nieznany dataset. Użyj: CIFAR10, CIFAR100 albo SVHN.")

    if train_subset is not None:
        trainset = Subset(trainset, range(min(train_subset, len(trainset))))

    if test_subset is not None:
        testset = Subset(testset, range(min(test_subset, len(testset))))

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    return trainloader, testloader, num_classes
