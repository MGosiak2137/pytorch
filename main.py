import csv
import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders
from model import get_model


def train_model(model, trainloader, criterion, optimizer, epochs=2, device="cpu"):
    model.to(device)
    losses = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(trainloader)
        losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")

    return losses


def test_model(model, testloader, device="cpu"):
    model.to(device)
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Accuracy: {accuracy:.2f}%")
    return accuracy


def get_image_size(model_name):
    """Modele pretrained i ViT oczekują większego obrazu 224x224."""
    if model_name in ["densenet_pretrained", "vit_small"]:
        return 224
    return 32


def run_experiment(
    dataset_name,
    model_name,
    augment=False,
    epochs=5,
    batch_size=64,
    train_subset=None,
    test_subset=5000,
    lr=0.0005,
    device=None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    image_size = get_image_size(model_name)

    print("\n" "_______")
    print(f"Dataset: {dataset_name}")
    print(f"Model: {model_name}")
    print(f"Augmentacja: {augment}")
    print(f"Image size: {image_size}x{image_size}")
    print(f"Device: {device}")
    print("_______")

    trainloader, testloader, num_classes = get_dataloaders(
        dataset_name=dataset_name,
        batch_size=batch_size,
        augment=augment,
        image_size=image_size,
        train_subset=train_subset,
        test_subset=test_subset,
    )

    model = get_model(model_name, num_classes)

    print(f"Liczba klas: {num_classes}")
    print(f"Klasyfikator/model końcowy: {model.__class__.__name__}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
    )

    losses = train_model(model, trainloader, criterion, optimizer, epochs, device)
    accuracy = test_model(model, testloader, device)

    return {
        "dataset": dataset_name,
        "model": model_name,
        "augment": augment,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_subset": train_subset if train_subset is not None else "full",
        "test_subset": test_subset if test_subset is not None else "full",
        "accuracy": round(accuracy, 2),
        "final_loss": round(losses[-1], 4),
    }


def save_results(results, filename="results.csv"):
    if not results:
        return

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nZapisano wyniki do pliku: {filename}")


if __name__ == "__main__":
    # Żeby projekt dało się uruchomić szybciej na zwykłym laptopie,
    # można zostawić train_subset=10000. Dla pełnego treningu ustaw None.
    TRAIN_SUBSET = 1000
    TEST_SUBSET = 500
    EPOCHS = 2

    experiments = [
        # 1. Bazowy DenseNet bez pretrainingu
        ("CIFAR10", "densenet", False),

        # 2. DenseNet z pretrainingiem - porównanie dokładności
        ("CIFAR10", "densenet_pretrained", False),

        # 3. Mniej warstw ręcznie w PyTorchu
        ("CIFAR10", "simple_cnn", False),

        # 4. Augmentacja danych - sprawdzenie poprawy wyniku
        ("CIFAR10", "simple_cnn", True),

        # 5. Small ViT z pretrainingiem
        ("CIFAR10", "vit_small", False),

        # 6. Test na zbiorze SVHN
        ("SVHN", "simple_cnn", True),

        # Opcjonalnie: CIFAR100, jeśli wystarczy czasu
        ("CIFAR100", "simple_cnn", True),
    ]

    all_results = []

    for dataset_name, model_name, augment in experiments:
        result = run_experiment(
            dataset_name=dataset_name,
            model_name=model_name,
            augment=augment,
            epochs=EPOCHS,
            batch_size=16,
            train_subset=TRAIN_SUBSET,
            test_subset=TEST_SUBSET,
            lr=0.0005,
        )
        all_results.append(result)

    print("\nPODSUMOWANIE WYNIKÓW")
    for row in all_results:
        print(row)

    save_results(all_results)
