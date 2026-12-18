from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ex00.load_images import load_datasets
from ex02.cnn import ConvNet, get_dataloader, train_model

MODEL_PATH = Path(__file__).resolve().parents[0] / "model"


def load_model() -> ConvNet:
    """Load the ex02 model from MODEL_PATH, or train and save it if absent."""
    if MODEL_PATH.exists():
        model = ConvNet()
        model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
        model.eval()
        return model

    learning_rate = 0.1
    batch_size = 16
    train_dataset, test_dataset = load_datasets()
    train_loader, _ = get_dataloader(train_dataset, test_dataset, batch_size)

    model = train_model(train_loader, learning_rate, torch.device("cpu"))
    torch.save(model.state_dict(), MODEL_PATH)
    model.eval()

    return model


def confusion_matrix(
    model: ConvNet, test_loader: DataLoader, num_classes: int
) -> torch.Tensor:
    """Count (true label, predicted label) pairs; rows are the true labels."""
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    with torch.no_grad():
        for images, labels in test_loader:
            predicted = model(images).argmax(dim=1)
            for true, pred in zip(labels, predicted, strict=True):
                matrix[true, pred] += 1
    return matrix


def main() -> None:
    """Print the confusion matrix shape and the per-class accuracy."""
    torch.manual_seed(42)
    model = load_model()
    _, test_dataset = load_datasets()
    test_loader = DataLoader(test_dataset, batch_size=256)
    matrix = confusion_matrix(model, test_loader, len(test_dataset.classes))

    print(f"Confusion matrix shape: {matrix.shape}")
    print("Per-class accuracy:")
    per_class = matrix.diag() / matrix.sum(dim=1)
    for i, accuracy in enumerate(per_class):
        print(f"  class {i}: {accuracy:.2f}")
    overall = matrix.diag().sum() / matrix.sum()
    print(f"Overall accuracy: {overall:.2f}")


if __name__ == "__main__":
    main()
