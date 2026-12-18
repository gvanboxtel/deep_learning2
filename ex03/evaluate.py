from pathlib import Path

import torch

from ex00.load_images import load_datasets
from ex02.cnn import ConvNet, get_dataloader, train_model

MODEL_PATH = Path(__file__).resolve().parents[0] / "model"


def load_model():
    if MODEL_PATH.exists():
        model = ConvNet()
        model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
        model.eval()
        return model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    learning_rate = 0.1
    batch_size = 16
    train_dataset, test_dataset = load_datasets()
    train_loader, test_loader = get_dataloader(
        train_dataset, test_dataset, batch_size
    )

    model = train_model(train_loader, test_loader, learning_rate, device)
    torch.save(model.state_dict(), MODEL_PATH)
    model.eval()

    return model


def main() -> None:
    """Print the confusion matrix shape and the per-class accuracy."""
    torch.manual_seed(42)
    model = load_model()
    print("load succesful!")


if __name__ == "__main__":
    main()
