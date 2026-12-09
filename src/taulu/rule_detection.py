"""
Detect candidate rules (table lines) in a header image.

Used by the annotator to suggest lines, so the user accepts or removes
suggestions instead of drawing every line by hand.
"""

from collections.abc import Iterator

import cv2 as cv
import numpy as np
from cv2.typing import MatLike

from . import img_util as imu

type Rule = tuple[int, int, int, int]


def _fit_components(mask: MatLike, vertical: bool, min_len: float) -> Iterator[Rule]:
    """Fit one straight rule through each long enough connected component."""
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    axis = cv.CC_STAT_HEIGHT if vertical else cv.CC_STAT_WIDTH
    for i in (i for i in range(1, n) if stats[i, axis] >= min_len):
        x, y, w, h = stats[i, :4]
        ys, xs = np.nonzero(labels == i)
        points = np.column_stack([xs, ys]).astype(np.float32)
        vx, vy, x0, y0 = cv.fitLine(points, cv.DIST_L2, 0, 0.01, 0.01).ravel()
        if vertical:
            top, bottom = y, y + h - 1
            yield (
                round(x0 + (top - y0) * vx / vy),
                int(top),
                round(x0 + (bottom - y0) * vx / vy),
                int(bottom),
            )
        else:
            left, right = x, x + w - 1
            yield (
                int(left),
                round(y0 + (left - x0) * vy / vx),
                int(right),
                round(y0 + (right - x0) * vy / vx),
            )


def _merge(rules: Iterator[Rule], vertical: bool, dist: float) -> list[Rule]:
    """
    Merge rules that lie closer than `dist` to each other (double borders,
    lines broken by text). The longest rule of a group is kept.
    """

    def position(r: Rule) -> float:
        return (r[0] + r[2]) / 2 if vertical else (r[1] + r[3]) / 2

    def length(r: Rule) -> int:
        return abs(r[3] - r[1]) if vertical else abs(r[2] - r[0])

    merged: list[Rule] = []
    for rule in sorted(rules, key=position):
        if merged and position(rule) - position(merged[-1]) < dist:
            merged[-1] = max(merged[-1], rule, key=length)
        else:
            merged.append(rule)
    return merged


def suggest_rules(
    img: MatLike,
    min_vertical: float = 0.25,
    min_horizontal: float = 0.3,
    sensitivity: float = 0.04,
) -> list[Rule]:
    """
    Find candidate horizontal and vertical rules in a header image.

    Args:
        img: header image (BGR or grayscale)
        min_vertical: minimum length of a vertical rule, as a fraction of the
            image height (sub-column rules often span only part of the header)
        min_horizontal: minimum length of a horizontal rule, as a fraction of
            the image width
        sensitivity: Sauvola binarization `k`

    Returns:
        rules as `(x0, y0, x1, y1)` in image pixels, verticals first (left to
        right), then horizontals (top to bottom)
    """
    h, w = img.shape[:2]
    binary = imu.sauvola(img, k=sensitivity)

    # a small dilation across the rule direction lets slightly skewed rules
    # survive the opening; short kernels keep curved rules in one piece
    vertical = cv.dilate(binary, np.ones((1, 3), np.uint8))
    vertical = cv.morphologyEx(
        vertical, cv.MORPH_OPEN, np.ones((max(3, h // 5), 1), np.uint8)
    )
    horizontal = cv.dilate(binary, np.ones((3, 1), np.uint8))
    horizontal = cv.morphologyEx(
        horizontal, cv.MORPH_OPEN, np.ones((1, max(3, w // 15)), np.uint8)
    )

    verticals = _merge(
        _fit_components(vertical, True, h * min_vertical), True, max(10, w * 0.008)
    )
    horizontals = _merge(
        _fit_components(horizontal, False, w * min_horizontal),
        False,
        max(10, h * 0.05),
    )
    return verticals + horizontals
