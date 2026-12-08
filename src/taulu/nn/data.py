import math
import random
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch  # ty:ignore
from PIL import Image
from torch.utils.data import Dataset  # ty:ignore

type Point = tuple[int, int]
type Grid = Sequence[Sequence[Point]]
type Sample = tuple[int, int, int, float]

NEAR_MISS_OFFSETS = (
    (10, 0),
    (-10, 0),
    (0, 10),
    (0, -10),
    (5, 5),
    (-5, 5),
    (5, -5),
    (-5, -5),
)


class IntersectionDataset(Dataset):
    """
    Patches around grid intersections (positives) and around other places
    (negatives) for training `DeepConvNet`.

    Negatives come from three sources: random points away from intersections,
    points on the rules between neighbouring intersections, and points just
    next to an intersection.
    """

    def __init__(
        self,
        image_paths: Sequence[Path],
        grids: Sequence[Grid],
        patch_size: int = 128,
        negative_samples_per_positive: int = 5,
        line_sample_density: float = 0.08,
        augment: bool = False,
    ):
        """
        Args:
            image_paths: training images
            grids: one grid per image, as rows of (x, y) intersection points
                (the `points` of a `SegmentedTable`)
            patch_size: side of the square patch around each sample
            negative_samples_per_positive: random negatives per intersection
            line_sample_density: negatives per pixel of rule length
            augment: randomly rotate patches by multiples of 90 degrees
        """
        self.half_patch = patch_size // 2
        self.patch_size = patch_size
        self.neg_ratio = negative_samples_per_positive
        self.line_density = line_sample_density
        self.augment = augment

        self.images = [
            np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
            for path in image_paths
        ]
        self.samples = [
            sample
            for img_idx, grid in enumerate(grids)
            for sample in self._samples_for(img_idx, grid)
        ]

    def _inside(self, x: int, y: int, h: int, w: int) -> bool:
        return (
            self.half_patch <= x < w - self.half_patch
            and self.half_patch <= y < h - self.half_patch
        )

    def _samples_for(self, img_idx: int, grid: Grid) -> Iterator[Sample]:
        h, w = self.images[img_idx].shape
        coords = [(int(x), int(y)) for row in grid for x, y in row]

        positives = (
            (img_idx, x, y, 1.0) for x, y in coords if self._inside(x, y, h, w)
        )
        near_misses = (
            (img_idx, x + dx, y + dy, 0.0)
            for x, y in coords
            for dx, dy in NEAR_MISS_OFFSETS
            if self._inside(x + dx, y + dy, h, w)
        )
        columns = [list(col) for col in zip(*grid, strict=False)]
        segments = [
            (line[i], line[i + 1])
            for line in [*grid, *columns]
            for i in range(len(line) - 1)
        ]
        on_lines = (
            (img_idx, x, y, 0.0)
            for a, b in segments
            for x, y in self._points_on_segment(a, b)
            if self._inside(x, y, h, w)
        )

        yield from positives
        yield from self._random_negatives(img_idx, coords, h, w)
        yield from on_lines
        yield from near_misses

    def _random_negatives(
        self, img_idx: int, coords: list[Point], h: int, w: int
    ) -> Iterator[Sample]:
        if w <= 2 * self.half_patch or h <= 2 * self.half_patch:
            return
        exclusion = self.patch_size // 5
        points = np.asarray(coords).reshape(-1, 2)

        def far_enough(x: int, y: int) -> bool:
            near = (np.abs(points[:, 0] - x) <= exclusion) & (
                np.abs(points[:, 1] - y) <= exclusion
            )
            return not near.any()

        for _ in range(len(coords) * self.neg_ratio):
            candidates = (
                (
                    random.randrange(self.half_patch, w - self.half_patch),
                    random.randrange(self.half_patch, h - self.half_patch),
                )
                for _ in range(100)
            )
            found = next((c for c in candidates if far_enough(*c)), None)
            if found is not None:
                yield (img_idx, *found, 0.0)

    def _points_on_segment(self, a: Sequence[int], b: Sequence[int]) -> Iterator[Point]:
        length = math.dist(a, b)
        expected = length * self.line_density
        count = max(1, int(random.gauss(expected, math.sqrt(expected))))
        for _ in range(count):
            t = random.uniform(0.1, 0.9)
            yield (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_idx, x, y, label = self.samples[idx]
        img = self.images[img_idx]

        patch = img[
            y - self.half_patch : y + self.half_patch,
            x - self.half_patch : x + self.half_patch,
        ]

        if self.augment and random.random() > 0.5:
            patch = np.rot90(patch, random.randrange(4))

        patch = torch.from_numpy(patch.copy()).unsqueeze(0)
        label = torch.tensor([label], dtype=torch.float32)

        return patch, label
