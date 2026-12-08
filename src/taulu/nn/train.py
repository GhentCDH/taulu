import logging
from collections.abc import Sequence
from os import PathLike
from pathlib import Path

import torch  # ty:ignore
import torch.nn as nn  # ty:ignore
import torch.optim as optim  # ty:ignore
from torch.utils.data import DataLoader  # ty:ignore

from .data import Grid, IntersectionDataset
from .model import DeepConvNet

_logger = logging.getLogger(__name__)

KERNEL_SIZE = 9
INITIAL_FILTERS = 8
NUM_LAYERS = 7


def _train_model(
    model: DeepConvNet,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    epochs: int = 5,
    learning_rate: float = 0.001,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_path: str | PathLike = "best_intersection_model.pth",
):
    """Train the model."""
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3)

    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for patches, labels in train_loader:
            patches, labels = patches.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(patches)

            outputs = outputs.squeeze()
            labels = labels.squeeze()

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            predictions = (outputs > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss /= len(train_loader)
        train_acc = correct / total

        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0

            with torch.no_grad():
                for patches, labels in val_loader:
                    patches, labels = patches.to(device), labels.to(device)
                    outputs = model(patches)

                    outputs = outputs.squeeze()
                    labels = labels.squeeze()

                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    predictions = (outputs > 0.5).float()
                    correct += (predictions == labels).sum().item()
                    total += labels.size(0)

            val_loss /= len(val_loader)
            val_acc = correct / total

            scheduler.step(val_loss)

            _logger.info(f"Epoch {epoch + 1}/{epochs}")
            _logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            _logger.info(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model.save(save_path)
                _logger.info(f"  → Model saved to {save_path}")
        else:
            _logger.info(f"Epoch {epoch + 1}/{epochs}")
            _logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

            # Save model after each epoch if no validation set
            model.save(save_path)

    # Save final model regardless
    save_path = Path(save_path)
    final_path = save_path.with_stem(save_path.stem + "_final")
    model.save(final_path)
    _logger.info(f"Final model saved to {final_path}")

    return model


def train_model(
    image_paths: Sequence[Path],
    grids: Sequence[Grid],
    save_path: str | PathLike = "intersection_model.pth",
    epochs: int = 5,
    learning_rate: float = 0.001,
    batch_size: int = 32,
    val_fraction: float = 0.2,
    patch_size: int = 128,
    augment: bool = False,
    device: str | None = None,
) -> DeepConvNet:
    """
    Train an intersection model on images with known grids.

    The best model (lowest validation loss) goes to `save_path`, the model
    after the last epoch to `<save_path stem>_final.pth`.

    Args:
        image_paths: training images
        grids: one grid per image, as rows of (x, y) intersection points
            (the `points` of a `SegmentedTable`)
        save_path: where to save the trained model
        epochs: number of passes over the training data
        learning_rate: Adam learning rate
        batch_size: patches per training step
        val_fraction: part of the samples kept for validation
        patch_size: side of the square patch around each sample
        augment: randomly rotate patches by multiples of 90 degrees
        device: torch device, default: cuda if available, else cpu

    Example:
        >>> from taulu import SegmentedTable
        >>> images = [Path("table_01.png"), Path("table_02.png")]
        >>> grids = [SegmentedTable.from_saved(i.with_suffix(".json")).points for i in images]
        >>> train_model(images, grids, "my_model.pth")
    """
    if len(image_paths) != len(grids):
        raise ValueError("give exactly one grid per image")

    dataset = IntersectionDataset(
        image_paths, grids, patch_size=patch_size, augment=augment
    )

    val_size = int(val_fraction * len(dataset))
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [len(dataset) - val_size, val_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size) if val_size else None

    _logger.info(f"Training on {len(train_dataset)} patches, validating on {val_size}")
    model = DeepConvNet(
        kernel_size=KERNEL_SIZE, initial_filters=INITIAL_FILTERS, num_layers=NUM_LAYERS
    )
    return _train_model(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
        save_path=save_path,
    )
