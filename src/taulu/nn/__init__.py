"""
Learned intersection detection.

A small CNN (`DeepConvNet`) learns the "intersection likelihood" map that
`TableDetector` normally builds with a hand-made cross kernel. The grid
growing algorithm then runs on the model output instead.

Requires: `pip install taulu[nn]`. If you need a specific torch build (CUDA
version, CPU only), install torch first, see
[PyTorch installation instructions](https://pytorch.org/get-started/locally/).

Train a model on images with corrected grids (the JSON that `taulu <image>`
or `SegmentedTable.save` writes)::

    taulu train table_01.png table_02.png -o model.pth

Use it from Python, from a TOML config (`intersection_model = "model.pth"`)
or from the command line (`taulu table.png -t header.png --model model.pth`)::

    >>> from taulu import Taulu
    >>> taulu = Taulu("header.png", intersection_model="model.pth")
    >>> grid = taulu.segment_table("table.png")
"""

try:
    import torch  # ty:ignore
except ImportError as e:
    raise ImportError(
        "taulu.nn needs PyTorch, install it with `pip install taulu[nn]`"
    ) from e

from . import data, model, run, train
from .model import DeepConvNet
from .run import apply_kernel_to_image_tiled
from .train import train_model

GPU_AVAILABLE = torch.cuda.is_available()

__all__ = [
    "GPU_AVAILABLE",
    "DeepConvNet",
    "apply_kernel_to_image_tiled",
    "data",
    "model",
    "run",
    "train",
    "train_model",
]
