"""
The Taulu class is a convenience class that hides the inner workings
of taulu as much as possible.
"""

import logging
import os
from os import PathLike
from os.path import exists
from pathlib import Path
from time import perf_counter
from typing import Literal, cast

import cv2
from cv2.typing import MatLike
from numpy.typing import NDArray

from taulu.table_template import TableTemplate

from .config import TauluConfig
from .error import TauluException
from .grid import SegmentedTable, TableDetector
from .split import Split
from .template_matcher import FeatureDetector, TemplateMatcher

# needed: header images, header templates, parameters

logger = logging.getLogger(__name__)


# Helper function to get parameter value for a side
def get_param(param, side: str):
    if isinstance(param, Split):
        return getattr(param, side)
    return param


type Splittable[T] = Split[T] | T


def _running_in_notebook() -> bool:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        return ip is not None and "IPKernelApp" in ip.config
    except Exception:
        return False


def _read_image(path: PathLike[str] | str) -> MatLike:
    image = cv2.imread(os.fspath(path)) if exists(path) else None
    if image is None:
        raise TauluException(f"could not read image {os.fspath(path)}")
    return image


class Taulu:
    """
    High-level API for table segmentation from images.

    Taulu orchestrates header alignment, grid detection, and table segmentation
    into a single workflow.

    Workflow:
        1. Create annotated header images via `Taulu.annotate()`
        2. Initialize Taulu with header(s) and parameters
        3. Call `segment_table()` to get a `SegmentedTable` with cell boundaries

    For two-page tables, use `Split[T]` to provide different parameters for
    left and right sides.

    Example:
        >>> import cv2
        >>> from taulu import Taulu
        >>> Taulu.annotate("table_image.png", "header.png")
        >>> taulu = Taulu("header.png")
        >>> grid = taulu.segment_table("table_page_01.png")
        >>> cell_image = grid.crop_cell(cv2.imread("table_page_01.png"), (0, 0))
    """

    def __init__(
        self,
        template_path: Splittable[PathLike[str]] | Splittable[str],
        row_height_factor: Splittable[float] | Splittable[list[float]] | None = None,
        annotation_path: Splittable[PathLike[str]] | Splittable[str] | None = None,
        binarization_sensitivity: Splittable[float] = 0.25,
        search_radius: Splittable[int] = 60,
        position_weight: Splittable[float] = 0.4,
        line_thickness: Splittable[int] = 10,
        line_gap_fill: Splittable[int] = 4,
        intersection_kernel_size: Splittable[int] = 41,
        detection_scale: Splittable[float] = 1.0,
        pathfinding_threshold: Splittable[float] = 0.2,
        min_rows: Splittable[int] = 5,
        extrapolation_distance: Splittable[int] = 3,
        detection_threshold: Splittable[float] = 0.3,
        smooth: bool = False,
        smooth_strength: float = 0.5,
        smooth_iterations: int = 1,
        smooth_degree: int = 1,
        growing_resets: Splittable[int] = 0,
        reset_fraction: Splittable[float] = 0.5,
        feature_detector: Splittable[FeatureDetector] = "akaze",
        matching_scale: float = 1.0,
        auto_row_heights: bool = False,
        min_row_height_factor: Splittable[float] = 0.5,
        max_row_height_factor: Splittable[float] = 1.5,
        row_detection_path_scale: float = 0.25,
        intersection_model: PathLike[str] | str | None = None,
    ):
        """
        Args:
            template_path: Path to header template image(s). Use `Split` for two-page tables.
            row_height_factor: Row height relative to header (e.g., 0.8 for 80%). Default: [1.0]
            annotation_path: Explicit annotation JSON path. Default: inferred from image path.
            binarization_sensitivity: Binarization threshold (0.0-1.0). Higher = less noise. Default: 0.25
            search_radius: Corner search area in pixels. Default: 60
            position_weight: Position penalty weight [0, 1]. Default: 0.4
            line_thickness: Cross-kernel width matching line thickness. Default: 10
            line_gap_fill: Morphological dilation size. Default: 4
            intersection_kernel_size: Cross-kernel size (odd). Default: 41
            detection_scale: Image downscale factor (0, 1]. Default: 1.0
            pathfinding_threshold: Confidence to skip A* pathfinding. Default: 0.2
            min_rows: Minimum rows before completion. Default: 5
            extrapolation_distance: Rows to examine for extrapolation. Default: 3
            detection_threshold: Corner acceptance confidence [0, 1]. Default: 0.3
            smooth: Apply grid smoothing after detection. Default: False
            smooth_strength: Blend factor per smoothing iteration (0.0-1.0). Default: 0.5
            smooth_iterations: Number of smoothing passes. Default: 1
            smooth_degree: Polynomial degree for smoothing regression (1 or 2). Default: 1
            growing_resets: Number of grid cuts during growing. Default: 0
            reset_fraction: Fraction of points to delete per cut. Default: 0.5
            feature_detector: Feature matching method for header alignment. One of "orb"
                (fast, patent-free), "sift" (robust, uses FLANN), or "akaze" (robust,
                patent-free). Default: "akaze"
            matching_scale: Downscale factor (0, 1] for header alignment only. Lower
                values speed up feature matching. Default: 1.0
            auto_row_heights: If True, detect variable per-row heights from the
                cross-correlation map at runtime (overriding `row_height_factor`).
                Default: False
            min_row_height_factor: Minimum row height as a fraction of the header
                height when `auto_row_heights` is enabled. Default: 0.5
            max_row_height_factor: Maximum row height as a fraction of the header
                height when `auto_row_heights` is enabled. Default: 1.5
            row_detection_path_scale: Downscale factor (0, 1] for the A* path
                following used by `auto_row_heights`. Lower = faster, less precise.
                Default: 0.25
            intersection_model: Path to a trained `taulu.nn` model. If given, the model
                output replaces the cross-kernel intersection filter. Needs `taulu[nn]`.
                Default: None
        """
        self._intersection_model = None
        if intersection_model is not None:
            from .nn import DeepConvNet

            self._intersection_model = DeepConvNet.load(intersection_model)

        self._detection_scale = detection_scale
        self._auto_row_heights = auto_row_heights
        self._min_row_height_factor = min_row_height_factor
        self._max_row_height_factor = max_row_height_factor
        self._row_detection_path_scale = row_detection_path_scale
        self._smooth = smooth
        self._smooth_strength = smooth_strength
        self._smooth_iterations = smooth_iterations
        self._smooth_degree = smooth_degree

        if row_height_factor is None:
            row_height_factor = [1.0]

        self._row_height_factor = row_height_factor

        if isinstance(template_path, Split) or isinstance(annotation_path, Split):
            header = Split(Path(template_path.left), Path(template_path.right))

            if not exists(header.left.with_suffix(".png")) or not exists(
                header.right.with_suffix(".png")
            ):
                raise TauluException(
                    "The header images you provided do not exist (or they aren't .png files)"
                )

            if annotation_path is None:
                if not exists(header.left.with_suffix(".json")) or not exists(
                    header.right.with_suffix(".json")
                ):
                    raise TauluException(
                        "You need to annotate the headers of your table first\n\nsee the Taulu.annotate method"
                    )

                template_left = TableTemplate.from_saved(
                    header.left.with_suffix(".json")
                )
                template_right = TableTemplate.from_saved(
                    header.right.with_suffix(".json")
                )

            else:
                if not exists(annotation_path.left) or not exists(  # ty: ignore[unresolved-attribute]
                    annotation_path.right  # ty: ignore[unresolved-attribute]
                ):
                    raise TauluException(
                        "The header annotation files you provided do not exist (or they aren't .json files)"
                    )

                template_left = TableTemplate.from_saved(annotation_path.left)  # ty: ignore[unresolved-attribute]
                template_right = TableTemplate.from_saved(annotation_path.right)  # ty: ignore[unresolved-attribute]

            self._header = Split(_read_image(header.left), _read_image(header.right))

            self._aligner = Split(
                TemplateMatcher(
                    self._header.left,
                    method=get_param(feature_detector, "left"),
                    scale=matching_scale,
                ),
                TemplateMatcher(
                    self._header.right,
                    method=get_param(feature_detector, "right"),
                    scale=matching_scale,
                ),
            )

            self._template = Split(template_left, template_right)

            self._cell_heights = Split(
                self._template.left.cell_heights(get_param(row_height_factor, "left")),
                self._template.right.cell_heights(
                    get_param(row_height_factor, "right")
                ),
            )

            # Create TableDetector for left and right with potentially different parameters
            self._grid_detector = Split(
                TableDetector(
                    intersection_kernel_size=get_param(
                        intersection_kernel_size, "left"
                    ),
                    line_thickness=get_param(line_thickness, "left"),
                    line_gap_fill=get_param(line_gap_fill, "left"),
                    search_radius=get_param(search_radius, "left"),
                    binarization_sensitivity=get_param(
                        binarization_sensitivity, "left"
                    ),
                    position_weight=get_param(position_weight, "left"),
                    detection_scale=get_param(self._detection_scale, "left"),
                    pathfinding_threshold=get_param(pathfinding_threshold, "left"),
                    min_rows=get_param(min_rows, "left"),
                    extrapolation_distance=get_param(extrapolation_distance, "left"),
                    detection_threshold=get_param(detection_threshold, "left"),
                    growing_resets=get_param(growing_resets, "left"),
                    reset_fraction=get_param(reset_fraction, "left"),
                ),
                TableDetector(
                    intersection_kernel_size=get_param(
                        intersection_kernel_size, "right"
                    ),
                    line_thickness=get_param(line_thickness, "right"),
                    line_gap_fill=get_param(line_gap_fill, "right"),
                    search_radius=get_param(search_radius, "right"),
                    binarization_sensitivity=get_param(
                        binarization_sensitivity, "right"
                    ),
                    position_weight=get_param(position_weight, "right"),
                    detection_scale=get_param(self._detection_scale, "right"),
                    pathfinding_threshold=get_param(pathfinding_threshold, "right"),
                    min_rows=get_param(min_rows, "right"),
                    extrapolation_distance=get_param(extrapolation_distance, "right"),
                    detection_threshold=get_param(detection_threshold, "right"),
                    growing_resets=get_param(growing_resets, "right"),
                    reset_fraction=get_param(reset_fraction, "right"),
                ),
            )

        else:
            template_path = Path(template_path)
            self._header = _read_image(template_path)
            self._aligner = TemplateMatcher(
                self._header,
                method=cast(FeatureDetector, feature_detector),
                scale=matching_scale,
            )
            self._template = TableTemplate.from_saved(
                template_path.with_suffix(".json")
            )

            # For single header, parameters should not be Split objects
            if any(
                isinstance(param, Split)
                for param in [
                    binarization_sensitivity,
                    search_radius,
                    position_weight,
                    line_thickness,
                    line_gap_fill,
                    intersection_kernel_size,
                    detection_scale,
                    min_rows,
                    extrapolation_distance,
                    detection_threshold,
                    row_height_factor,
                    growing_resets,
                    reset_fraction,
                    feature_detector,
                ]
            ):
                raise TauluException(
                    "Split parameters can only be used with split headers (tuple header_path)"
                )

            self._cell_heights = self._template.cell_heights(
                cast(list[float] | float, self._row_height_factor)
            )

            self._grid_detector = TableDetector(
                intersection_kernel_size=intersection_kernel_size,  # ty: ignore
                line_thickness=line_thickness,  # ty: ignore
                line_gap_fill=line_gap_fill,  # ty: ignore
                search_radius=search_radius,  # ty: ignore
                binarization_sensitivity=binarization_sensitivity,  # ty: ignore
                position_weight=position_weight,  # ty: ignore
                detection_scale=self._detection_scale,  # ty: ignore
                pathfinding_threshold=pathfinding_threshold,  # ty: ignore
                min_rows=min_rows,  # ty: ignore
                extrapolation_distance=extrapolation_distance,  # ty: ignore
                detection_threshold=detection_threshold,  # ty: ignore
                growing_resets=growing_resets,  # ty:ignore
                reset_fraction=reset_fraction,  # ty:ignore
            )

    @classmethod
    def from_config(cls, config: TauluConfig) -> "Taulu":
        """
        Create a :class:`Taulu` instance from a :class:`~taulu.config.TauluConfig`.

        Args:
            config: A populated :class:`~taulu.config.TauluConfig` instance.

        Returns:
            A :class:`Taulu` instance configured according to ``config``.

        Example:
            >>> from taulu import Taulu
            >>> from taulu.config import TauluConfig
            >>> config = TauluConfig.from_toml("my_table.toml")
            >>> taulu = Taulu.from_config(config)
        """
        return cls(**{name: getattr(config, name) for name in config.model_fields})

    @staticmethod
    def annotate(
        image_path: PathLike[str] | str,
        output_path: Splittable[PathLike[str]] | Splittable[str],
        *,
        backend: Literal["auto", "browser", "notebook", "gui"] = "auto",
        open_browser: bool = True,
        port: int = 0,
    ):
        """
        Open the header annotator, to create the header template(s) for Taulu.

        The annotator is a web page. In a script it opens in your browser and
        this call blocks until you click Save. In a Jupyter notebook it shows
        as a widget in the cell output.

        In the annotator:

        1. **Crop**: drag a rectangle around the header row(s) of the table.
        2. **Lines**: taulu suggests the rules it finds in the crop (dashed).
           Accept them (click, or `A` for all), draw missing ones, delete
           wrong ones. You need all vertical rules that continue into the
           table body, plus the top and bottom rule of the header.
        3. **Save**: writes the cropped header to `output_path` (.png) and the
           rules next to it (.json).

        Annotating an existing output again opens the saved crop and rules.

        Args:
            image_path: Table image with a clear view of the header.
            output_path: Where to save the header image. The annotation JSON
                gets the same name with `.json`. Give a `Split` of two paths
                to annotate the left and right header of a two-page table in
                one session.
            backend: `"auto"` (widget in a notebook, browser otherwise),
                `"browser"` or `"notebook"`. `"gui"` is an old name for
                `"browser"`.
            open_browser: Open the page automatically (browser backend). If
                False, open the printed URL yourself, for example over ssh
                with port forwarding.
            port: Port for the browser backend; 0 picks a free one.

        Returns:
            Browser backend: a dict from header name (`"header"`, or `"left"`
            and `"right"`) to `TableTemplate`, or None when cancelled.
            Notebook backend: the widget (needs `taulu[notebook]`). After
            Save, `widget.done` is True and `widget.result` holds that dict.

        Raises:
            TauluException: If image_path doesn't exist or output_path is a directory

        Examples:
            >>> from taulu import Taulu, Split
            >>> Taulu.annotate("scan_page_01.png", "header.png")
            >>> Taulu.annotate(
            ...     "scan_page_01.png", Split("header_left.png", "header_right.png")
            ... )
        """
        from .web.annotator import AnnotatorApp
        from .web.server import serve

        if not exists(image_path):
            raise TauluException(f"Image path {image_path} does not exist")
        if backend not in ("auto", "browser", "notebook", "gui"):
            raise TauluException(
                "backend must be one of: 'auto', 'browser', 'notebook'"
            )
        try:
            app = AnnotatorApp(image_path, output_path)
        except (OSError, ValueError) as e:
            raise TauluException(str(e)) from e

        use_notebook = backend == "notebook" or (
            backend == "auto" and _running_in_notebook()
        )
        if use_notebook:
            from .web.widget import make_widget

            return make_widget(app)

        return serve(app, port=port, open_browser=open_browser)

    @staticmethod
    def tune(
        images: list[PathLike[str] | str] | None = None,
        config: TauluConfig | PathLike[str] | str | None = None,
        *,
        template_path: Splittable[PathLike[str]] | Splittable[str] | None = None,
        output: PathLike[str] | str = "taulu.toml",
        backend: Literal["auto", "browser", "notebook"] = "auto",
        open_browser: bool = True,
        port: int = 0,
    ):
        """
        Open the parameter tuner: sliders for the `TauluConfig` parameters
        and a live segmentation preview of your images.

        Annotate the header(s) first (`Taulu.annotate`). In the tuner, add a
        few typical pages (or pass them as `images`), look at one image or a
        3x3 grid, change parameters and see the grids update. In the single
        view, the Binary and Intersections layers show what the binarization
        and line parameters do. Save writes the config as TOML to `output`.

        Args:
            images: Table images to start with; more can be added in the UI.
            config: A `TauluConfig`, or the path of a TOML config to start from.
            template_path: Header template(s); overrides the config's. Needed
                when no config is given.
            output: Where Save writes the TOML (asks before overwriting).
            backend: `"auto"` (widget in a notebook, browser otherwise),
                `"browser"` or `"notebook"`.
            open_browser: Open the page automatically (browser backend).
            port: Port for the browser backend; 0 picks a free one.

        Returns:
            Browser backend: the last saved `TauluConfig` (None if nothing
            was saved), once you click Done. Notebook backend: the widget;
            `widget.result` is the last saved `TauluConfig`.

        Example:
            >>> from taulu import Split, Taulu
            >>> Taulu.tune(
            ...     ["page_01.png", "page_02.png"],
            ...     template_path=Split("header_left.png", "header_right.png"),
            ... )
        """
        from .web.server import serve
        from .web.tuner import TunerApp

        if backend not in ("auto", "browser", "notebook"):
            raise TauluException(
                "backend must be one of: 'auto', 'browser', 'notebook'"
            )
        if isinstance(template_path, Split):
            template_path = Split(
                os.fspath(template_path.left), os.fspath(template_path.right)
            )
        elif template_path is not None:
            template_path = os.fspath(template_path)
        try:
            if isinstance(config, TauluConfig):
                base = config
            elif config is not None:
                base = TauluConfig.from_toml(config)
            elif template_path is not None:
                base = TauluConfig(template_path=template_path)
            else:
                raise TauluException(
                    "give a config or template_path; annotate the header first with Taulu.annotate"
                )
            if template_path is not None:
                base = base.model_copy(update={"template_path": template_path})
            app = TunerApp(base, images=images, output=output)
        except (OSError, ValueError) as e:
            raise TauluException(str(e)) from e

        if backend == "notebook" or (backend == "auto" and _running_in_notebook()):
            from .web.widget import make_widget

            return make_widget(app)

        return serve(app, port=port, open_browser=open_browser)

    def align(
        self,
        image: MatLike,
        visual: bool = False,
        visual_notebook: bool = False,
    ) -> NDArray | Split[NDArray]:
        """
        Find the header template(s) in `image`.

        The result only depends on the image, the templates, `feature_detector`
        and `matching_scale`. Pass it to `segment_table(alignment=...)` to
        segment the same image again with other parameters without repeating
        this (slow) step.

        Returns:
            The homography from template to image, or a `Split` of two.
        """
        now = perf_counter()
        h = self._aligner.align(
            image,
            visual=visual,
            visual_notebook=visual_notebook,
        )
        logger.info(f"Header alignment took {perf_counter() - now:.2f} seconds")
        return h

    def segment_table(
        self,
        image: MatLike | PathLike[str] | str,
        filtered: MatLike | PathLike[str] | str | None = None,
        debug_view: bool = False,
        debug_view_notebook: bool = False,
        alignment: NDArray | Split[NDArray] | None = None,
    ) -> SegmentedTable:
        """
        Segment a table image into a grid of cells.

        Orchestrates header alignment, grid detection, corner growing, and
        extrapolation to produce a complete grid structure.

        Args:
            image: Table image to segment (file path or numpy array).
            filtered: Optional pre-filtered binary image for corner detection.
                If provided, binarization parameters are ignored.
            alignment: Result of `align(image)` from a `Taulu` with the same
                templates, `feature_detector` and `matching_scale`. Skips the
                header alignment step.
            debug_view: Show intermediate processing steps via OpenCV windows. Press 'n' to advance,
                'q' to quit. Default: False
            debug_view_notebook: Show intermediate processing steps inline in a Jupyter notebook
                using matplotlib. Default: False

        Returns:
            SegmentedTable: Grid structure with methods for cell access (`crop_cell`,
                `cell_polygon`), visualization (`show_cells`), and persistence
                (`save`, `from_saved`).

        Raises:
            TauluException: If image cannot be loaded or grid detection fails.
        """

        if not isinstance(image, MatLike):
            image = cast(str | PathLike[str], image)
            image = _read_image(image)

        intersections: MatLike | None = None
        if isinstance(filtered, MatLike):
            intersections = cast(MatLike, filtered)
        elif filtered is not None:
            intersections = cv2.imread(os.fspath(filtered), cv2.IMREAD_GRAYSCALE)
            if intersections is None:
                raise TauluException(f"could not read image {os.fspath(filtered)}")
        elif self._intersection_model is not None:
            from .nn import apply_kernel_to_image_tiled

            now = perf_counter()
            intersections = apply_kernel_to_image_tiled(
                self._intersection_model, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            )
            logger.info(f"Intersection model took {perf_counter() - now:.2f} seconds")

        h = (
            alignment
            if alignment is not None
            else self.align(
                cast(MatLike, image),
                visual=debug_view,
                visual_notebook=debug_view_notebook,
            )
        )

        # find the starting point for the table grid algorithm

        def make_top_row(template: TableTemplate, aligner: TemplateMatcher, h: NDArray):
            top_row = []
            for x in range(template.cols + 1):
                on_template = template.intersection((1, x))
                on_template = (int(on_template[0]), int(on_template[1]))

                on_img = aligner.template_to_img(h, on_template)

                top_row.append(on_img)

            return top_row

        if isinstance(self._aligner, Split):
            top_row = Split(
                make_top_row(self._template.left, self._aligner.left, h.left),  # ty:ignore
                make_top_row(self._template.right, self._aligner.right, h.right),  # ty:ignore
            )
        else:
            top_row = make_top_row(self._template, self._aligner, h)  # ty:ignore

        cell_heights = self._cell_heights
        filtered_pre: MatLike | Split | None = intersections

        if self._auto_row_heights:
            now_ar = perf_counter()
            # binary line image to follow the vertical rules; computed together
            # with the intersections when those are not given
            lines: MatLike | Split | None = None
            if filtered_pre is None and isinstance(self._grid_detector, Split):
                # Split has its own `apply`, so name the TableDetector method explicitly
                sides = self._grid_detector.apply(TableDetector.stages, image)
                filtered_pre = Split(
                    sides.left["intersections"], sides.right["intersections"]
                )
                lines = Split(sides.left["dilated"], sides.right["dilated"])
            elif filtered_pre is None:
                one = self._grid_detector.stages(cast(MatLike, image))
                filtered_pre, lines = one["intersections"], one["dilated"]
            if isinstance(self._grid_detector, Split):
                assert isinstance(self._template, Split)
                header_h = Split(
                    self._template.left.cell_height(1.0),  # ty:ignore[unresolved-attribute]
                    self._template.right.cell_height(1.0),  # ty:ignore[unresolved-attribute]
                )
                min_h = Split(
                    int(header_h.left * get_param(self._min_row_height_factor, "left")),
                    int(
                        header_h.right * get_param(self._min_row_height_factor, "right")
                    ),
                )
                max_h = Split(
                    int(header_h.left * get_param(self._max_row_height_factor, "left")),
                    int(
                        header_h.right * get_param(self._max_row_height_factor, "right")
                    ),
                )
                detected = self._grid_detector.detect_row_heights(
                    image,
                    filtered_pre,
                    top_row,
                    min_h,
                    max_h,
                    path_scale=self._row_detection_path_scale,
                    lines=lines,
                )
                # detected is Split[list[int]]; fall back per side if empty.
                cell_heights = Split(
                    detected.left or self._cell_heights.left,  # ty:ignore[unresolved-attribute]
                    detected.right or self._cell_heights.right,  # ty:ignore[unresolved-attribute]
                )
            else:
                header_h_one = self._template.cell_height(1.0)
                min_h_one = int(header_h_one * cast(float, self._min_row_height_factor))
                max_h_one = int(header_h_one * cast(float, self._max_row_height_factor))
                detected_one = self._grid_detector.detect_row_heights(
                    image,  # ty:ignore[invalid-argument-type]
                    cast(MatLike, filtered_pre),
                    top_row,  # ty:ignore
                    min_h_one,
                    max_h_one,
                    path_scale=self._row_detection_path_scale,
                    lines=cast(MatLike | None, lines),
                )
                cell_heights = detected_one or self._cell_heights
            ar_time = perf_counter() - now_ar
            logger.info(f"Row-height detection took {ar_time:.2f} seconds")

        now = perf_counter()
        table = self._grid_detector.find_table_points(
            image,  # ty:ignore
            top_row,  # ty:ignore
            self._template.cell_widths(0),
            cell_heights,  # ty:ignore
            visual=debug_view,
            visual_notebook=debug_view_notebook,
            filtered=filtered_pre,  # ty:ignore
            smooth=self._smooth,
            smooth_strength=self._smooth_strength,
            smooth_iterations=self._smooth_iterations,
            smooth_degree=self._smooth_degree,
        )
        grid_time = perf_counter() - now
        logger.info(f"Grid detection took {grid_time:.2f} seconds")

        if debug_view_notebook:
            self._aligner.show_matches_notebook()

        if isinstance(table, Split):
            table = SegmentedTable.from_split(table, (0, 0))  # ty: ignore

        return table
