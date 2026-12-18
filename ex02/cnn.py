import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import FashionMNIST

from ex00.load_images import load_datasets


class ConvNet(nn.Module):
    """Two Conv2d -> ReLU -> MaxPool2d blocks and a linear head."""

    def __init__(self) -> None:
        """Build the layers."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(400, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one score per class for each image in the batch."""
        return self.net(x)


def get_dataloader(
    train_dataset: FashionMNIST, test_dataset: FashionMNIST, batch_size: int
) -> tuple[DataLoader, DataLoader]:
    """Wrap the datasets in loaders; only the training set is shuffled."""
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )
    return train_loader, test_loader


def train_model(
    train_loader: DataLoader,
    learning_rate: float,
    device: torch.device,
) -> ConvNet:
    """Train a new ConvNet and print the mean train loss of each epoch.

    Returns:
        The trained model.
    """
    num_epochs = 10
    model = ConvNet().to(device)
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        mean_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1} | train loss: {mean_loss:.4f}")

    return model


def test_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> float:
    """Return the accuracy of the model on the test set."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return correct / total


def main() -> None:
    """Train a CNN on FashionMNIST and print its test accuracy."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    learning_rate = 0.1
    batch_size = 16
    train_dataset, test_dataset = load_datasets()
    train_loader, test_loader = get_dataloader(
        train_dataset, test_dataset, batch_size
    )
    model = train_model(train_loader, learning_rate, device)
    accuracy = test_model(model, test_loader, device)
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
