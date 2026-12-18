import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset

from ex00.load_images import ROOT
from ex02.cnn import test_model


def load_cifar_subsets(
    transform: nn.Module, train_size: int, test_size: int
) -> tuple[DataLoader, DataLoader]:
    """Load random subsets of CIFAR-10 train and test, transformed for resnet.

    Returns:
        The train loader and the test loader.
    """
    train = torchvision.datasets.CIFAR10(
        root=ROOT, train=True, download=True, transform=transform
    )
    test = torchvision.datasets.CIFAR10(
        root=ROOT, train=False, download=True, transform=transform
    )
    train_idx = torch.randperm(len(train))[:train_size].tolist()
    test_idx = torch.randperm(len(test))[:test_size].tolist()
    train_loader = DataLoader(
        Subset(train, train_idx), batch_size=64, shuffle=True
    )
    test_loader = DataLoader(Subset(test, test_idx), batch_size=64)
    return train_loader, test_loader


def build_model(num_classes: int) -> nn.Module:
    """Load a pretrained resnet18, freeze it and give it a new head."""
    weights = torchvision.models.ResNet18_Weights.DEFAULT
    model = torchvision.models.resnet18(weights=weights)
    print("Loaded pretrained resnet18")
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    print(
        f"Frozen feature extractor, training new head ({num_classes} classes)"
    )
    return model


def train_head(
    model: nn.Module, train_loader: DataLoader, num_epochs: int
) -> None:
    """Train only the new head and print the mean train loss per epoch."""
    # eval() keeps the frozen BatchNorm statistics unchanged; the Linear
    # head behaves the same in train and eval mode.
    model.eval()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
    for epoch in range(num_epochs):
        total_loss = 0.0
        for images, labels in train_loader:
            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        mean_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1} | train loss: {mean_loss:.4f}")


def main() -> None:
    """Train a new head on a frozen pretrained resnet18."""
    torch.manual_seed(42)
    model = build_model(num_classes=10)
    transform = torchvision.models.ResNet18_Weights.DEFAULT.transforms()
    train_loader, test_loader = load_cifar_subsets(transform, 2000, 1000)
    train_head(model, train_loader, num_epochs=2)
    accuracy = test_model(model, test_loader, torch.device("cpu"))
    print(f"Validation accuracy: {accuracy:.2f}")


if __name__ == "__main__":
    main()
