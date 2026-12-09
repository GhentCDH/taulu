"""
Implements the grid finding algorithm, that is able to find the intersections of horizontal and vertical rules.
"""

import json
import logging
import math
import os
from itertools import pairwise
from os import PathLike
from pathlib import Path
from typing import cast

import cv2 as cv
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

from taulu._core import astar as rust_astar
from taulu._core import detect_row_offsets as rust_detect_row_offsets
from taulu.types import Point, PointFloat

from . import img_util as imu
from ._core import TableGrower
from .constants import WINDOW
from .decorators import log_calls
from .error import TauluException
from .img_util import ensure_gray
from .split import Split
from .table_indexer import TableIndexer
from .table_template import _Rule

show_time = 0

logger = logging.getLogger(__name__)


def clamp(
    num: float | int, min_bound: float | int, max_bound: float | int
) -> float | int:
    return max(min(num, max_bound), min_bound)


def vector_average_slope(lines: list[tuple[PointFloat, PointFloat]]) -> float:
    sin_sum = 0
    cos_sum = 0
    for left, right in lines:
        dx = right[0] - left[0]
        dy = right[1] - left[1]
        angle = math.atan2(dy, dx)

        sin_sum += math.sin(angle)
        cos_sum += math.cos(angle)

    avg_angle = math.atan2(sin_sum, cos_sum)

    # Convert back to slope
    if math.isclose(math.cos(avg_angle), 0.0, abs_tol=1e-9):
        return float("inf")  # vertical line
    else:
        return math.tan(avg_angle)


def circular_median_angle(angles):
    """Return the circular median of angles in radians."""
    import math

    def circular_distance(a, b):
        diff = abs(a - b) % (2 * math.pi)
        return min(diff, 2 * math.pi - diff)

    angles = [angle % (2 * math.pi) for angle in angles]
    n = len(angles)

    best_median = None
    min_total_distance = float("inf")

    # Try each angle as a potential "cut point" for linearization
    for cut_point in angles:
        # Reorder angles relative to this cut point
        reordered = sorted(angles, key=lambda x: (x - cut_point) % (2 * math.pi))

        # Find median in this ordering
        if n % 2 == 1:
            candidate = reordered[n // 2]
        else:
            a1, a2 = reordered[n // 2 - 1], reordered[n // 2]
            # Take circular average of the two middle angles
            diff = (a2 - a1) % (2 * math.pi)
            if diff > math.pi:
                diff = diff - 2 * math.pi
            candidate = (a1 + diff / 2) % (2 * math.pi)

        # Calculate total circular distance to all points
        total_distance = sum(circular_distance(candidate, angle) for angle in angles)

        if total_distance < min_total_distance:
            min_total_distance = total_distance
            best_median = candidate

    return best_median


def median_slope(lines: list[tuple[PointFloat, PointFloat]]) -> float:
    angles = []

    for (x1, y1), (x2, y2) in lines:
        dx = x2 - x1
        dy = y2 - y1
        angle = math.atan2(dy, dx)
        angles.append(angle)

    median_angle = circular_median_angle(angles)

    # Convert back to slope
    if math.isclose(math.cos(median_angle), 0.0, abs_tol=1e-9):
        return float("inf")  # Vertical
    else:
        return math.tan(median_angle)


class TableDetector:
    """
    Detects table grid intersections using morphological filtering and template matching.

    This detector implements a multi-stage pipeline:

    1. **Binarization**: Sauvola adaptive thresholding to handle varying lighting
    2. **Morphological operations**: Dilation to connect broken rule segments
    3. **Cross-kernel matching**: Template matching with a cross-shaped kernel to find
       rule intersections where horizontal and vertical lines meet
    4. **Grid growing**: Iterative point detection starting from a known seed point

    The cross-kernel is designed to match the specific geometry of your table rules.
    It should be sized so that after morphology, it aligns with actual corner shapes.

    ## Tuning Guidelines

    - **intersection_kernel_size**: Increase if you need more selectivity (fewer false positives)
    - **line_thickness/line_thickness_horizontal**: Should match rule thickness after morphology
    - **line_gap_fill**: Increase to connect more broken lines, but this thickens rules
    - **binarization_sensitivity**: Increase to threshold more aggressively (remove noise)
    - **search_radius**: Increase for documents with more warping/distortion
    - **position_weight**: Increase to prefer corners closer to expected positions

    ## Visual Debugging

    Set `visual=True` in methods to see intermediate results and tune parameters.
    """

    def __init__(
        self,
        intersection_kernel_size: int = 21,
        line_thickness: int = 6,
        line_thickness_horizontal: int | None = None,
        line_gap_fill: int | None = None,
        binarization_sensitivity: float = 0.04,
        binarization_window: int = 15,
        detection_scale: float = 1.0,
        search_radius: int = 40,
        position_weight: float = 0.4,
        pathfinding_threshold: float = 0.2,
        min_rows: int = 5,
        detection_threshold: float = 0.3,
        extrapolation_distance: int = 4,
        growing_resets: int = 3,
        reset_fraction: float = 0.5,
    ):
        """
        Args:
            intersection_kernel_size (int): the size of the cross kernel
                a larger kernel size often means that more penalty is applied, often leading
                to more sparse results
            line_thickness (int): the width of one of the edges in the cross filter, should be
                roughly equal to the width of the rules in the image after morphology is applied
            line_thickness_horizontal (int | None): useful if the horizontal rules and vertical rules
                have different sizes
            line_gap_fill (int | None): the size of the morphology operators that are applied before
                the cross kernel. 'bridges the gaps' of broken-up lines
            binarization_sensitivity (float): threshold parameter for sauvola thresholding
            binarization_window (int): window_size parameter for sauvola thresholding
            detection_scale (float): scale of the image that binarization, intersection
                matching and grid growing run on; all sizes in pixels are given at full
                size and scaled along. Lower is much faster on large images.
            search_radius (int): area in which to search for a new max value in `find_nearest` etc.
            position_weight (float): how much the point finding algorithm penalizes points that are further in the region [0, 1]
            pathfinding_threshold (float): minimum confidence score during table growing based on heuristic jump on which to skip astar pathfinding
            min_rows (int): minimum number of rows to find before stopping the table finding algorithm
            detection_threshold (float): the threshold for accepting a new point when growing the table
            extrapolation_distance (int): how many points away to look when calculating the median slope
            growing_resets (int): The amount of cuts (large deletions) to do in the grid during table growing
            reset_fraction (float): The portion of the already-chosen corner points to delete during cutting
        """
        self._validate_parameters(
            intersection_kernel_size,
            line_thickness,
            line_thickness_horizontal,
            line_gap_fill,
            search_radius,
            binarization_sensitivity,
            binarization_window,
            position_weight,
            pathfinding_threshold,
            growing_resets,
            reset_fraction,
        )

        # the detector works on the image downscaled by detection_scale, so
        # every size in pixels is scaled along (kernels stay odd)
        self._scale = detection_scale

        def scaled(pixels: int, odd: bool = False, minimum: int = 1) -> int:
            n = max(minimum, round(pixels * detection_scale))
            return n | 1 if odd else n

        self._intersection_kernel_size = scaled(
            intersection_kernel_size, odd=True, minimum=3
        )
        # thinner arms than 2 px no longer match rules that are only 1 px wide
        self._line_thickness = scaled(line_thickness, minimum=2)
        self._line_thickness_horizontal = scaled(
            line_thickness
            if line_thickness_horizontal is None
            else line_thickness_horizontal,
            minimum=2,
        )
        # a dilation of n pixels makes rules n - 1 pixels wider: scale that
        gap_fill = line_gap_fill if line_gap_fill is not None else line_thickness
        self._line_gap_fill = 1 + round((gap_fill - 1) * detection_scale)
        self._search_radius = search_radius
        self._binarization_sensitivity = binarization_sensitivity
        self._binarization_window = scaled(binarization_window, odd=True, minimum=3)
        self._position_weight = position_weight
        self._pathfinding_threshold = pathfinding_threshold
        self._min_rows = min_rows
        self._detection_threshold = detection_threshold
        self._extrapolation_distance = extrapolation_distance
        self._growing_resets = growing_resets
        self._reset_fraction = reset_fraction

        self._cross_kernel = self._create_cross_kernel()

    def _validate_parameters(
        self,
        intersection_kernel_size: int,
        line_thickness: int,
        line_thickness_horizontal: int | None,
        line_gap_fill: int | None,
        search_radius: int,
        binarization_sensitivity: float,
        binarization_window: int,
        position_weight: float,
        pathfinding_threshold: float,
        growing_resets: int,
        reset_fraction: float,
    ) -> None:
        """Validate initialization parameters."""
        if intersection_kernel_size % 2 == 0:
            raise ValueError("intersection_kernel_size must be odd")
        if (
            intersection_kernel_size <= 0
            or line_thickness <= 0
            or search_radius <= 0
            or binarization_window <= 0
        ):
            raise ValueError("Size parameters must be positive")
        if line_thickness_horizontal is not None and line_thickness_horizontal <= 0:
            raise ValueError("line_thickness_horizontal must be positive")
        if line_gap_fill is not None and line_gap_fill <= 0:
            raise ValueError("line_gap_fill must be positive")
        if not 0 <= position_weight <= 1:
            raise ValueError("position_weight must be in [0, 1]")
        if binarization_sensitivity <= 0:
            raise ValueError("binarization_sensitivity must be positive")
        if pathfinding_threshold < 0 or pathfinding_threshold > 1:
            raise ValueError("pathfinding_threshold must be in [0, 1]")
        if reset_fraction < 0 or reset_fraction > 1:
            raise ValueError("reset_fraction must be in [0, 1]")
        if growing_resets < 0:
            raise ValueError("growing_resets must be zero or positive")

    def _create_gaussian_weights(self, region_size: int) -> NDArray:
        """
        Create a square 2D Gaussian weight mask used to bias `find_nearest`
        toward points close to the search center.

        Args:
            region_size (int): Side length of the square mask.

        Returns:
            NDArray: ``(region_size, region_size)`` float32 weight mask, peak 1.0
            at the center, falling off to ``1 - position_weight`` at the edge.
        """
        if self._position_weight == 0:
            return np.ones((region_size, region_size), dtype=np.float32)

        y = np.linspace(-1, 1, region_size)
        x = np.linspace(-1, 1, region_size)
        xv, yv = np.meshgrid(x, y)
        dist_squared = xv**2 + yv**2

        # Prevent log(0) when position_weight is 1
        if self._position_weight >= 0.999:
            sigma = 0.1  # Small sigma for very sharp peak
        else:
            sigma = np.sqrt(-1 / (2 * np.log(1 - self._position_weight)))

        weights = np.exp(-dist_squared / (2 * sigma**2))

        return weights.astype(np.float32)

    def _create_cross_kernel(self) -> NDArray:
        kernel = np.zeros(
            (self._intersection_kernel_size, self._intersection_kernel_size),
            dtype=np.uint8,
        )
        center = self._intersection_kernel_size // 2

        # Create horizontal bar
        h_start = max(0, center - self._line_thickness_horizontal // 2)
        h_end = min(
            self._intersection_kernel_size,
            center + (self._line_thickness_horizontal + 1) // 2,
        )
        kernel[h_start:h_end, :] = 255

        # Create vertical bar
        v_start = max(0, center - self._line_thickness // 2)
        v_end = min(
            self._intersection_kernel_size, center + (self._line_thickness + 1) // 2
        )
        kernel[:, v_start:v_end] = 255

        return kernel

    def _apply_morphology(self, binary: MatLike) -> MatLike:
        # Define a horizontal kernel (adjust width as needed)
        kernel_hor = cv.getStructuringElement(cv.MORPH_RECT, (self._line_gap_fill, 1))
        kernel_ver = cv.getStructuringElement(cv.MORPH_RECT, (1, self._line_gap_fill))

        # Apply dilation
        dilated = cv.dilate(binary, kernel_hor, iterations=1)
        dilated = cv.dilate(dilated, kernel_ver, iterations=1)

        return dilated

    def _apply_cross_matching(self, img: MatLike) -> MatLike:
        """Apply cross kernel template matching."""
        pad_y = self._cross_kernel.shape[0] // 2
        pad_x = self._cross_kernel.shape[1] // 2

        padded = cv.copyMakeBorder(
            img, pad_y, pad_y, pad_x, pad_x, borderType=cv.BORDER_CONSTANT, value=0
        )

        filtered = cv.matchTemplate(padded, self._cross_kernel, cv.TM_SQDIFF_NORMED)
        # Invert and normalize to 0-255 range
        filtered = cv.normalize(1.0 - filtered, None, 0, 255, cv.NORM_MINMAX)
        return filtered.astype(np.uint8)

    def apply(
        self, img: MatLike, visual: bool = False, visual_notebook: bool = False
    ) -> MatLike:
        """
        Apply the grid detection filter to the input image.

        Args:
            img (MatLike): the input image
            visual (bool): whether to show intermediate steps via OpenCV windows
            visual_notebook (bool): whether to show intermediate steps inline in a Jupyter notebook

        Returns:
            MatLike: the filtered image, with high values (whiter pixels) at intersections of horizontal and vertical rules
        """

        stages = self.stages(img)

        for title, key in (("thresholded", "binary"), ("dilated", "dilated")):
            if visual:
                imu.show(stages[key], title=title)
            if visual_notebook:
                imu.show_notebook(stages[key], title=title)

        return stages["intersections"]

    def detection_size(self, img: MatLike) -> tuple[int, int]:
        """(width, height) of `img` at detection scale."""
        h, w = img.shape[:2]
        return max(1, round(w * self._scale)), max(1, round(h * self._scale))

    def to_detection_scale(self, img: MatLike, like: MatLike | None = None) -> MatLike:
        """
        Resize `img` to the detection size of `like` (default: of `img`
        itself). Maps that already have that size are returned as they are,
        so full-size and detection-scale maps can both be passed.
        """
        size = self.detection_size(like if like is not None else img)
        if tuple(img.shape[1::-1]) == size:
            return img
        return cv.resize(img, size, interpolation=cv.INTER_AREA)

    def stages(self, img: MatLike) -> dict[str, MatLike]:
        """
        The intermediate images of `apply`, for inspecting the parameters.

        All images are at detection scale (`detection_scale` times the size
        of `img`).

        Returns:
            `binary` (after Sauvola thresholding, depends on
            `binarization_sensitivity`), `dilated` (after gap filling,
            `line_gap_fill`) and `intersections` (the cross-kernel response,
            `intersection_kernel_size` and `line_thickness`).
        """
        if img is None or img.size == 0:
            raise ValueError("Input image is empty or None")

        binary = imu.sauvola(
            self.to_detection_scale(img),
            k=self._binarization_sensitivity,
            window_size=self._binarization_window,
        )
        dilated = self._apply_morphology(binary)
        return {
            "binary": binary,
            "dilated": dilated,
            "intersections": self._apply_cross_matching(dilated),
        }

    @log_calls(level=logging.DEBUG, include_return=True)
    def find_nearest(
        self, filtered: MatLike, point: Point, region: int | None = None
    ) -> tuple[Point, float]:
        """
        Find the nearest 'corner match' in the image, along with its score [0,1]

        Args:
            filtered (MatLike): the filtered image (obtained through `apply`)
            point (tuple[int, int]): the approximate target point (x, y)
            region (None | int): alternative value for search region,
                overwriting the `__init__` parameter `search_radius`

        Returns:
            tuple[Point, float]: the best-matching pixel ``(x, y)`` and its
            confidence in ``[0, 1]``. If the search window falls outside the
            image, the input ``point`` is returned with confidence ``0.0``.
        """

        if filtered is None or filtered.size == 0:
            raise ValueError("Filtered image is empty or None")

        region_size = region if region is not None else self._search_radius
        x, y = point

        # Calculate crop boundaries
        crop_x = max(0, x - region_size // 2)
        crop_y = max(0, y - region_size // 2)
        crop_width = min(region_size, filtered.shape[1] - crop_x)
        crop_height = min(region_size, filtered.shape[0] - crop_y)

        # Handle edge cases
        if crop_width <= 0 or crop_height <= 0:
            logger.warning(f"Point {point} is outside image bounds")
            return point, 0.0

        cropped = filtered[crop_y : crop_y + crop_height, crop_x : crop_x + crop_width]

        if cropped.size == 0:
            return point, 0.0

        # Always apply Gaussian weighting by extending crop if needed
        if cropped.shape[0] == region_size and cropped.shape[1] == region_size:
            # Perfect size - apply weights directly
            weights = self._create_gaussian_weights(region_size)
            weighted = cropped.astype(np.float32) * weights
        else:
            # Extend crop to match region_size, apply weights, then restore
            extended = np.zeros((region_size, region_size), dtype=cropped.dtype)

            # Calculate offset to center the cropped region in extended array
            offset_y = (region_size - cropped.shape[0]) // 2
            offset_x = (region_size - cropped.shape[1]) // 2

            # Place cropped region in center of extended array
            extended[
                offset_y : offset_y + cropped.shape[0],
                offset_x : offset_x + cropped.shape[1],
            ] = cropped

            # Apply Gaussian weights to extended array
            weights = self._create_gaussian_weights(region_size)
            weighted_extended = extended.astype(np.float32) * weights

            # Extract the original region back out
            weighted = weighted_extended[
                offset_y : offset_y + cropped.shape[0],
                offset_x : offset_x + cropped.shape[1],
            ]

        best_idx = np.argmax(weighted)
        best_y, best_x = np.unravel_index(best_idx, cropped.shape)

        result_point = (
            int(crop_x + best_x),
            int(crop_y + best_y),
        )
        result_confidence = float(weighted[best_y, best_x]) / 255.0

        return result_point, result_confidence

    def detect_row_heights(
        self,
        img: MatLike,
        filtered: MatLike,
        top_row: list[Point | None],
        min_row_height: int,
        max_row_height: int,
        path_scale: float = 0.25,
        prominence: float = 18.0,
        cluster_tolerance: int | None = None,
        min_columns_for_rule: float = 0.4,
        straight_cost: int = 10,
        diagonal_cost: int = 14,
        off_line_cost: int = 20,
        lines: MatLike | None = None,
    ) -> list[int]:
        """
        Detect variable row heights from the cross-correlation map by following
        each vertical rule downward via A* and finding peaks of cross-correlation
        along that path.

        The path follows the binarized rules (`lines`), stepping down,
        down-left or down-right, so it stays on rules that slant because the
        page was photographed in perspective.

        Args:
            img: Original (full-resolution) table image.
            filtered: Cross-correlation map produced by `apply()` (full resolution).
            top_row: Top points of vertical rules in image space. ``None`` entries
                (where header alignment failed for that rule) are skipped.
            min_row_height: Minimum allowed row height in pixels.
            max_row_height: Maximum allowed row height in pixels.
            path_scale: Downscale factor used when running A* (purely for speed).
                The detected path is rescaled back to full resolution for sampling.
            prominence: Minimum peak value [0, 255] in the cross-correlation profile.
            cluster_tolerance: Cross-column matching tolerance in pixels.
                Defaults to ``min_row_height // 2``.
            min_columns_for_rule: Fraction of columns that must agree on a peak.
            straight_cost: A* cost of a step straight down.
            diagonal_cost: A* cost of a step down-left or down-right.
            off_line_cost: Extra A* cost of a step that leaves the rules.
            lines: The binarized and dilated image (`stages(img)["dilated"]`,
                full resolution). Computed from `img` when not given.

        Returns:
            List of per-row heights (consecutive differences of detected offsets).
            Empty if detection failed.
        """
        # work at detection scale, like the rest of the detector; the heights
        # are returned in full-size pixels
        scale = self._scale
        valid_points = [
            (float(p[0]) * scale, float(p[1]) * scale) for p in top_row if p is not None
        ]
        if not valid_points:
            return []

        filtered = self.to_detection_scale(ensure_gray(filtered), like=img)
        lines = (
            self.stages(img)["dilated"]
            if lines is None
            else self.to_detection_scale(lines, like=img)
        )
        # path_scale is relative to the full image; the lines are already
        # downscaled by `scale`
        path_scale = min(1.0, path_scale / scale)
        if path_scale != 1.0:
            # area averaging keeps thin rules visible after downscaling
            small = cv.resize(
                lines, None, fx=path_scale, fy=path_scale, interpolation=cv.INTER_AREA
            )
            scaled_lines = np.where(small > 40, 255, 0).astype(np.uint8)
        else:
            scaled_lines = lines

        min_height = max(1, round(min_row_height * scale))
        max_height = max(min_height, round(max_row_height * scale))
        tol = (
            max(1, round(cluster_tolerance * scale))
            if cluster_tolerance is not None
            else max(1, min_height // 2)
        )

        offsets = rust_detect_row_offsets(
            filtered,
            scaled_lines,
            valid_points,
            float(path_scale),
            int(min_height),
            int(max_height),
            float(prominence),
            int(tol),
            float(min_columns_for_rule),
            int(straight_cost),
            int(diagonal_cost),
            int(off_line_cost),
        )

        if not offsets:
            return []

        full_size = [round(o / scale) for o in offsets]
        return [full_size[0], *(b - a for a, b in pairwise(full_size))]

    def find_table_points(
        self,
        img: MatLike | PathLike[str],
        top_row: list[Point | None],
        cell_widths: list[int],
        cell_heights: list[int] | int,
        visual: bool = False,
        visual_notebook: bool = False,
        window: str = WINDOW,
        goals_width: int | None = None,
        filtered: MatLike | PathLike[str] | None = None,
        smooth: bool = False,
        smooth_strength: float = 0.5,
        smooth_iterations: int = 1,
    ) -> "SegmentedTable":
        """
        Parse the image to a `SegmentedTable` structure that holds all of the
        intersections between horizontal and vertical rules, starting near the `left_top` point

        Args:
            img (MatLike): the input image of a table
            top_row (list[tuple[int, int]]): initial guess at topmost row of corner points (from template matching)
            cell_widths (list[int]): the expected widths of the cells (based on a header template)
            cell_heights (list[int]): the expected height of the rows of data.
                The last value from this list is used until the image has no more vertical space.
            visual (bool): whether to show intermediate steps
            window (str): the name of the OpenCV window to use for visualization
            goals_width (int | None): the width of the goal region when searching for the next point.
                If None, defaults to 1.5 * search_radius
            filtered (MatLike | PathLike[str] | None): if provided, this image is used instead of
                calculating the filtered image from scratch
            smooth (bool): if True, smooth the grid after detection
            smooth_strength (float): blend factor per smoothing iteration (0.0-1.0). Default: 0.5
            smooth_iterations (int): number of smoothing passes. Default: 1

        Returns:
            a SegmentedTable object
        """

        if goals_width is None:
            goals_width = self._search_radius * 3 // 2

        if not cell_widths:
            raise ValueError("cell_widths must contain at least one value")

        if not isinstance(img, np.ndarray):
            tmp_img = cv.imread(os.fspath(cast(PathLike[str], img)))
            assert tmp_img is not None
            img = tmp_img

        img = cast(MatLike, img)

        # everything below works at detection scale; the corners are scaled
        # back to full-size pixels at the end
        if filtered is None:
            filtered = self.apply(img, visual, visual_notebook)
        else:
            if not isinstance(filtered, np.ndarray):
                filtered = cv.imread(os.fspath(filtered))
            filtered = self.to_detection_scale(ensure_gray(filtered), like=img)

        if visual:
            imu.show(filtered, window=window)
        if visual_notebook:
            imu.show_notebook(filtered, title="filtered")

        if isinstance(cell_heights, int):
            cell_heights = [cell_heights]

        scale = self._scale
        search_radius = max(1, round(self._search_radius * scale))
        top_row = [
            (round(p[0] * scale), round(p[1] * scale)) if p is not None else None
            for p in top_row
        ]
        for i, point in enumerate(top_row):
            if point is None:
                continue
            adjusted, confidence = self.find_nearest(filtered, point, search_radius * 2)
            top_row[i] = None if confidence < 0.15 else adjusted

        if not any(top_row):
            logger.error("No good starting candidates given")

        img = self.to_detection_scale(img)

        if visual:
            imu.push(img)

        cell_widths = [int(w * scale) for w in cell_widths]
        cell_heights = [int(h * scale) for h in cell_heights]

        img_gray = ensure_gray(img)
        filtered_gray = ensure_gray(filtered)

        table_grower = TableGrower(
            filtered_gray,
            cell_widths,
            cell_heights,
            top_row,
            search_radius,
            self._position_weight,
            self._extrapolation_distance,
            self._detection_threshold,
            self._pathfinding_threshold,
            self._min_rows,
            self._growing_resets,
            self._reset_fraction,
        )

        def show_grower_progress(wait: bool = False):
            img_orig = np.copy(img)
            corners = table_grower.get_all_corners()
            for y in range(len(corners)):
                for x in range(len(corners[y])):
                    if corners[y][x] is not None:
                        img_orig = imu.draw_points(
                            img_orig,
                            [corners[y][x]],  # type:ignore
                            color=(0, 0, 255),
                            thickness=30,
                        )

            edge = table_grower.get_edge_points()

            for point, score in edge:
                color = (100, int(clamp(score * 255, 0, 255)), 100)
                imu.draw_point(img_orig, point, color=color, thickness=20)

            imu.show(img_orig, wait=wait)

        if visual:
            threshold = self._detection_threshold

            # python implementation of rust loops, for visualization purposes
            # note this is a LOT slower
            while table_grower.grow_point(img_gray, filtered_gray) is not None:
                show_grower_progress()

            show_grower_progress(True)

            original_threshold = threshold

            loops_without_change = 0

            while not table_grower.is_table_complete():
                loops_without_change += 1

                if loops_without_change > 50:
                    break

                if table_grower.extrapolate_one(img_gray, filtered_gray) is not None:
                    show_grower_progress()

                    loops_without_change = 0

                    grown = False
                    while table_grower.grow_point(img_gray, filtered_gray) is not None:
                        show_grower_progress()
                        grown = True
                        threshold = min(0.1 + 0.9 * threshold, original_threshold)
                        table_grower.set_threshold(threshold)

                    if not grown:
                        threshold *= 0.9
                        table_grower.set_threshold(threshold)

                else:
                    threshold *= 0.9
                    table_grower.set_threshold(threshold)

                    if table_grower.grow_point(img_gray, filtered_gray) is not None:
                        show_grower_progress()
                        loops_without_change = 0

        else:
            table_grower.grow_table(img_gray, filtered_gray)

        if smooth:
            table_grower.smooth_grid(smooth_strength, smooth_iterations)
        corners = table_grower.get_all_corners()
        if not corners or not corners[0]:
            raise TauluException(
                "no table grid found: no corner near the header was strong enough "
                "to start from; check the Intersections image (binarization and "
                "line parameters) or raise detection_scale"
            )
        logger.info(
            f"Table growth complete, found {len(corners)} rows and {len(corners[0])} columns"
        )
        # rescale corners back to original size
        if self._scale != 1.0:
            for y in range(len(corners)):
                for x in range(len(corners[y])):
                    if corners[y][x] is not None:
                        corners[y][x] = (
                            int(corners[y][x][0] / self._scale),  # type:ignore
                            int(corners[y][x][1] / self._scale),  # type:ignore
                        )

        return SegmentedTable(corners)  # type: ignore

    def _visualize_grid(self, img: MatLike, points: list[list[Point]]) -> None:
        """Visualize the detected grid points."""
        all_points = [point for row in points for point in row]
        drawn = imu.draw_points(img, all_points)
        imu.show(drawn, wait=True)

    def _visualize_path_finding(
        self,
        path: list[Point],
        current: Point,
        next_point: Point,
        previous_row_target: Point | None = None,
        region_center: Point | None = None,
        region_size: int | None = None,
    ) -> None:
        """Visualize the path finding process for debugging."""
        global show_time

        screen = imu.pop()

        # if gray, convert to BGR
        if len(screen.shape) == 2 or screen.shape[2] == 1:
            debug_img = cv.cvtColor(screen, cv.COLOR_GRAY2BGR)

        debug_img = imu.draw_points(debug_img, path, color=(200, 200, 0), thickness=2)
        debug_img = imu.draw_points(
            debug_img, [current], color=(0, 255, 0), thickness=3
        )
        debug_img = imu.draw_points(
            debug_img, [next_point], color=(0, 0, 255), thickness=2
        )

        # Draw previous row target if available
        if previous_row_target is not None:
            debug_img = imu.draw_points(
                debug_img, [previous_row_target], color=(255, 0, 255), thickness=2
            )

        # Draw search region if available
        if region_center is not None and region_size is not None:
            top_left = (
                max(0, region_center[0] - region_size // 2),
                max(0, region_center[1] - region_size // 2),
            )
            bottom_right = (
                min(debug_img.shape[1], region_center[0] + region_size // 2),
                min(debug_img.shape[0], region_center[1] + region_size // 2),
            )
            cv.rectangle(
                debug_img,
                top_left,
                bottom_right,
                color=(255, 0, 0),
                thickness=2,
                lineType=cv.LINE_AA,
            )

        imu.push(debug_img)

        show_time += 1
        if show_time % 10 != 1:
            return

        imu.show(debug_img, title="Next column point", wait=False)
        # time.sleep(0.003)

    @log_calls(level=logging.DEBUG, include_return=True)
    def _astar(
        self,
        img: np.ndarray,
        start: tuple[int, int],
        goals: list[tuple[int, int]],
        direction: str,
    ) -> list[Point] | None:
        """
        Find the best path between the start point and one of the goal points on the image.

        Args:
            img: Grayscale image to follow rules through.
            start: Starting pixel ``(x, y)``.
            goals: Candidate end pixels.
            direction: Either ``"horizontal"`` or ``"vertical"``.

        Returns:
            list[Point] | None: Path from start to the closest reachable goal,
            or ``None`` if no path exists.
        """

        if not goals:
            return None

        if self._scale != 1.0:
            img = cv.resize(img, None, fx=self._scale, fy=self._scale)
            start = (int(start[0] * self._scale), int(start[1] * self._scale))
            goals = [(int(g[0] * self._scale), int(g[1] * self._scale)) for g in goals]

        # calculate bounding box with margin
        all_points = [*goals, start]
        xs = [p[0] for p in all_points]
        ys = [p[1] for p in all_points]

        margin = 30
        top_left = (max(0, min(xs) - margin), max(0, min(ys) - margin))
        bottom_right = (
            min(img.shape[1], max(xs) + margin),
            min(img.shape[0], max(ys) + margin),
        )

        # check bounds
        if (
            top_left[0] >= bottom_right[0]
            or top_left[1] >= bottom_right[1]
            or top_left[0] >= img.shape[1]
            or top_left[1] >= img.shape[0]
        ):
            return None

        # transform coordinates to cropped image
        start_local = (start[0] - top_left[0], start[1] - top_left[1])
        goals_local = [(g[0] - top_left[0], g[1] - top_left[1]) for g in goals]

        cropped = img[top_left[1] : bottom_right[1], top_left[0] : bottom_right[0]]

        if cropped.size == 0:
            return None

        path = rust_astar(cropped, start_local, goals_local, direction)

        if path is None:
            return None

        if self._scale != 1.0:
            path = [(int(p[0] / self._scale), int(p[1] / self._scale)) for p in path]
            top_left = (int(top_left[0] / self._scale), int(top_left[1] / self._scale))

        return [(p[0] + top_left[0], p[1] + top_left[1]) for p in path]


class SegmentedTable(TableIndexer):
    """
    Represents a detected table grid as a 2D array of intersection points.

    Returned by `Taulu.segment_table`. Provides methods for querying cell
    locations, cropping cells/regions from the source image, and interactive
    visualization. Can be saved to and restored from JSON.
    """

    _right_offset: int | None = None

    def __init__(self, points: list[list[Point]], right_offset: int | None = None):
        """
        Args:
            points: 2D list of intersections between horizontal and vertical
                rules, in row-major order.
            right_offset: For tables built from a `Split`, the column index
                where the right half begins. ``None`` for single-page tables.
        """
        self._points = points
        self._right_offset = right_offset

    @property
    def points(self) -> list[list[Point]]:
        """The raw 2D grid of intersection points."""
        return self._points

    def row(self, i: int) -> list[Point]:
        """Return the ``i``-th row of intersection points."""
        assert 0 <= i and i < len(self._points)
        return self._points[i]

    @property
    def cols(self) -> int:
        """Number of cell columns (one fewer than vertical rules; two fewer
        for split tables, accounting for the seam between halves)."""
        if self._right_offset is not None:
            return len(self.row(0)) - 2
        else:
            return len(self.row(0)) - 1

    @property
    def rows(self) -> int:
        """Number of cell rows (one fewer than horizontal rules)."""
        return len(self._points) - 1

    @property
    def right_offset(self) -> int | None:
        """Column index where the right half begins, or ``None``."""
        return self._right_offset

    @staticmethod
    def from_split(
        split_grids: Split["SegmentedTable"], offsets: Split[Point]
    ) -> "SegmentedTable":
        """
        Convert two ``SegmentedTable`` objects into one that can segment the original (non-cropped) image.

        Args:
            split_grids (Split[SegmentedTable]): SegmentedTable objects for the left and right part of the table
            offsets (Split[tuple[int, int]]): the offsets in the original image where each crop started

        Returns:
            SegmentedTable: a merged grid spanning both halves.

        Raises:
            ValueError: if no row is fully populated in both halves.
        """

        def offset_points(points, offset):
            return [
                [
                    (p[0] + offset[0], p[1] + offset[1]) if p is not None else None
                    for p in row
                ]
                for row in points
            ]

        split_points = split_grids.apply(
            lambda grid, offset: offset_points(grid.points, offset), offsets
        )
        points = []
        rows = min(split_grids.left.rows, split_grids.right.rows)
        for row in range(rows + 1):
            left_row = split_points.left[row]
            right_row = split_points.right[row]

            # Skip rows that contain None values
            if any(p is None for p in left_row) or any(p is None for p in right_row):
                logger.warning(
                    f"Skipping row {row} in from_split due to incomplete grid data"
                )
                continue

            row_points = []
            row_points.extend(left_row)
            row_points.extend(right_row)
            points.append(row_points)
        if not points:
            raise ValueError(
                "Cannot create SegmentedTable from split: no complete rows found in both grids"
            )
        table_grid = SegmentedTable(points, split_grids.left.cols)
        return table_grid

    def save(self, path: str | Path):
        """
        Persist the table grid to a JSON file.

        Saves the grid corner points and right_offset (for split tables) to disk,
        allowing the grid to be reloaded later without re-running detection.

        Args:
            path: Path to save the JSON file.

        Example:
            >>> grid = taulu.segment_table("table.png")
            >>> grid.save("grid.json")
        """
        with open(path, "w") as f:
            json.dump({"points": self.points, "right_offset": self._right_offset}, f)

    @staticmethod
    def from_saved(path: str | Path) -> "SegmentedTable":
        """
        Load a previously saved SegmentedTable from a JSON file.

        Args:
            path: Path to the JSON file created by `save()`.

        Returns:
            A SegmentedTable instance with the saved corner points.

        Example:
            >>> grid = SegmentedTable.from_saved("grid.json")
            >>> cell = grid.crop_cell(image, (0, 0))
        """
        with open(path) as f:
            points = json.load(f)
            right_offset = points.get("right_offset", None)
            points = [[(p[0], p[1]) for p in pointes] for pointes in points["points"]]
            return SegmentedTable(points, right_offset)

    def add_left_col(self, width: int):
        """
        Prepend a column to the grid by shifting the first column ``width``
        pixels to the left and inserting it as a new column.

        Args:
            width: Width of the new column in pixels.
        """
        for row in self._points:
            first = row[0]
            new_first = (first[0] - width, first[1])
            row.insert(0, new_first)

    def add_top_row(self, height: int):
        """
        Prepend a row to the grid by shifting the first row ``height`` pixels
        upward and inserting it as a new row.

        Args:
            height: Height of the new row in pixels.
        """
        new_row = []
        for point in self._points[0]:
            new_row.append((point[0], point[1] - height))

        self.points.insert(0, new_row)

    def _surrounds(self, rect: list[Point], point: tuple[float, float]) -> bool:
        """Check if ``point`` (x, y) lies inside the quadrilateral ``rect``
        (lt, rt, rb, lb)."""
        lt, rt, rb, lb = rect
        x, y = point

        top = _Rule(*lt, *rt)
        if top._y_at_x(x) > y:
            return False

        right = _Rule(*rt, *rb)
        if right._x_at_y(y) < x:
            return False

        bottom = _Rule(*lb, *rb)
        if bottom._y_at_x(x) < y:
            return False

        left = _Rule(*lb, *lt)
        if left._x_at_y(y) > x:
            return False

        return True

    def cell(self, point: tuple[float, float]) -> tuple[int, int]:
        """
        Get the cell indices (row, col) containing a pixel coordinate.

        Searches through all cells to find which one contains the given point,
        accounting for the non-rectangular (perspective-warped) cell boundaries.

        Args:
            point: Pixel coordinates (x, y) in the original image.

        Returns:
            (row, col) indices of the containing cell, or (-1, -1) if the point
            is outside all cells.

        Example:
            >>> grid = taulu.segment_table("table.png")
            >>> row, col = grid.cell((150, 200))
            >>> if row >= 0:
            ...     print(f"Point is in cell ({row}, {col})")
        """
        for r in range(len(self._points) - 1):
            offset = 0
            for c in range(len(self.row(0)) - 1):
                if self._right_offset is not None and c == self._right_offset:
                    offset = -1
                    continue

                if self._surrounds(
                    [
                        self._points[r][c],
                        self._points[r][c + 1],
                        self._points[r + 1][c + 1],
                        self._points[r + 1][c],
                    ],
                    point,
                ):
                    return (r, c + offset)

        return (-1, -1)

    def cell_polygon(self, cell: tuple[int, int]) -> tuple[Point, Point, Point, Point]:
        """
        Get the four corner coordinates of a cell.

        Returns the corners in clockwise order starting from top-left,
        suitable for use with OpenCV drawing functions.

        Args:
            cell: Cell indices as (row, col).

        Returns:
            Four corner points as ((x,y), (x,y), (x,y), (x,y)) in order:
            top-left, top-right, bottom-right, bottom-left.

        Raises:
            TauluException: If row or col indices are out of bounds.

        Example:
            >>> lt, rt, rb, lb = grid.cell_polygon((0, 0))
            >>> pts = np.array([lt, rt, rb, lb], dtype=np.int32)
            >>> cv2.polylines(image, [pts], True, (0, 255, 0), 2)
        """
        r, c = cell

        self._check_row_idx(r)
        self._check_col_idx(c)

        if self._right_offset is not None and c >= self._right_offset:
            c = c + 1

        return (
            self._points[r][c],
            self._points[r][c + 1],
            self._points[r + 1][c + 1],
            self._points[r + 1][c],
        )

    def region(
        self, start: tuple[int, int], end: tuple[int, int]
    ) -> tuple[Point, Point, Point, Point]:
        """
        Get the bounding polygon for a rectangular region of cells.

        Returns the four corner coordinates that enclose all cells from
        start to end (inclusive).

        Args:
            start: Top-left cell as (row, col).
            end: Bottom-right cell as (row, col).

        Returns:
            Four corner points (lt, rt, rb, lb) enclosing the region,
            each as (x, y) pixel coordinates.

        Raises:
            TauluException: If any row or col indices are out of bounds.

        Example:
            >>> # Get bounding box for cells (0,0) through (2,3)
            >>> lt, rt, rb, lb = grid.region((0, 0), (2, 3))
        """
        r0, c0 = start
        r1, c1 = end

        self._check_row_idx(r0)
        self._check_row_idx(r1)
        self._check_col_idx(c0)
        self._check_col_idx(c1)

        if self._right_offset is not None and c0 >= self._right_offset:
            c0 = c0 + 1

        if self._right_offset is not None and c1 >= self._right_offset:
            c1 = c1 + 1

        lt = self._points[r0][c0]
        rt = self._points[r0][c1 + 1]
        rb = self._points[r1 + 1][c1 + 1]
        lb = self._points[r1 + 1][c0]

        return lt, rt, rb, lb

    def visualize_points(self, img: MatLike):
        """
        Draw the detected table points on the image for visual verification
        """
        import colorsys

        def clr(index, total_steps):
            hue = index / total_steps  # Normalized hue between 0 and 1
            r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
            return int(r * 255), int(g * 255), int(b * 255)

        for i, row in enumerate(self._points):
            for p in row:
                cv.circle(img, p, 4, clr(i, len(self._points)), -1)

        imu.show(img)

    def text_regions(
        self, img: MatLike, row: int, margin_x: int = 10, margin_y: int = -3
    ) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """
        Split a row into spans of consecutive cells whose vertical separators
        are obscured by text (i.e. continuous handwriting crosses the rule).

        Args:
            img: Source table image.
            row: Row index to scan.
            margin_x: Horizontal margin around each rule crop, in pixels.
            margin_y: Vertical margin around each rule crop, in pixels.

        Returns:
            List of ``((row, start_col), (row, end_col))`` spans (inclusive).
        """

        def vertical_rule_crop(row: int, col: int):
            self._check_col_idx(col)
            self._check_row_idx(row)

            if self._right_offset is not None and col >= self._right_offset:
                col = col + 1

            top = self._points[row][col]
            bottom = self._points[row + 1][col]

            left = int(min(top[0], bottom[0]))
            right = int(max(top[0], bottom[0]))

            return img[
                int(top[1]) - margin_y : int(bottom[1]) + margin_y,
                left - margin_x : right + margin_x,
            ]

        result = []

        start = None
        for col in range(self.cols):
            crop = vertical_rule_crop(row, col)
            text_over_score = imu.text_presence_score(crop)
            text_over = text_over_score > -0.10

            if not text_over:
                if start is not None:
                    result.append(((row, start), (row, col - 1)))
                start = col

        if start is not None:
            result.append(((row, start), (row, self.cols - 1)))

        return result
