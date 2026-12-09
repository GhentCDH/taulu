"""
Python side of the parameter tuner.

The frontend sends parameter values as `{name: value}` where a per-side value
is `{"left": ..., "right": ...}`. Each image is segmented in its own call, so
results come in one by one; a call with an outdated `generation` is skipped.
"""

import base64
import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, cast, get_args

import cv2 as cv
import numpy as np
from cv2.typing import MatLike
from pydantic import ValidationError

from ..config import TauluConfig
from ..error import TauluException
from ..grid import TableDetector
from ..split import Split
from .app import Payload, RpcError, WebApp, rpc
from .images import encode_image

DISPLAY_SIDE = 2400
MAX_PARALLEL = 4
# detection is fast and still precise with the long side around this size
DETECTION_TARGET_SIDE = 2000


def suggested_detection_scale(images: list[MatLike]) -> float:
    """
    A detection scale that brings the largest image's long side to about
    `DETECTION_TARGET_SIDE` pixels (rounded down to 0.05), or 1.0 for small
    images.
    """
    longest = max((max(image.shape[:2]) for image in images), default=0)
    if longest <= DETECTION_TARGET_SIDE:
        return 1.0
    return max(0.1, math.floor(DETECTION_TARGET_SIDE / longest * 20) / 20)


@dataclass
class Group:
    name: str
    main: bool  # shown at the top; other groups sit under "More parameters"
    tip: str = ""


@dataclass
class Param:
    name: str
    group: str
    kind: str  # "float", "int", "bool" or "choice"
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] = field(default_factory=list)
    help: str = ""
    # labels for a bool: (off, on)
    labels: tuple[str, str] = ("off", "on")
    # only show the param when these params have these values
    show_if: dict[str, Any] = field(default_factory=dict)
    label: str = ""


GROUPS = [
    Group(
        "Intersection detection",
        True,
        "Tune this first. Switch the grid off and look at the Binary and "
        "Intersections layers. Binary should show the rules of the table in "
        "white, as continuous lines. Intersections should show a dot where "
        "two rules cross, and little else.",
    ),
    Group("Rows", True),
    Group("Grid", True),
    Group("Speed", True),
    Group("Corner search", False),
    Group("Growing", False),
    Group("Header alignment", False),
]

# slider ranges are practical tuning ranges, not hard limits
PARAMS = [
    Param(
        "binarization_sensitivity",
        "Intersection detection",
        "float",
        0.01,
        0.5,
        0.01,
        help="How dark a pixel must be, compared to its surroundings, to count "
        "as ink (Sauvola k). Look at the Binary layer.\n"
        "Raise it when paper texture, stains or show-through appear as white "
        "specks.\nLower it when faint or thin rules break up or disappear.",
    ),
    Param(
        "line_gap_fill",
        "Intersection detection",
        "int",
        1,
        20,
        1,
        help="Closes small gaps in the rules by growing the white pixels this "
        "many pixels. Look at the Binary layer.\n"
        "Raise it when rules are dashed or broken (faded ink, scan noise).\n"
        "Keep it low otherwise: it also makes rules thicker and merges text "
        "into blobs that give false intersections.",
    ),
    Param(
        "line_thickness",
        "Intersection detection",
        "int",
        1,
        40,
        1,
        help="Width of the arms of the cross that is matched against the "
        "Binary image, in pixels. Set it to about the thickness of the rules "
        "in the Binary layer.\n"
        "Raise it when the dots are weak or split in two along thick rules.\n"
        "Lower it when the dots are large blurs, or text near the rules gives "
        "dots.",
    ),
    Param(
        "intersection_kernel_size",
        "Intersection detection",
        "int",
        5,
        101,
        2,
        help="Length of the arms of that cross, in pixels (odd). Look at the "
        "Intersections layer.\n"
        "Raise it when text, stamps or short strokes give dots: longer arms "
        "only match real crossings of long rules.\n"
        "Lower it when real corners have no dot, for example where rules are "
        "short or broken near the corner. Keep it below the smallest cell.",
    ),
    Param(
        "auto_row_heights",
        "Rows",
        "bool",
        labels=("fixed", "auto"),
        label="row heights",
        help="Fixed: every row is the row height factor times the header height.\n"
        "Auto: measure the rows from the horizontal rules along the vertical "
        "rules. Use auto when rows differ in height, or when you do not know "
        "the factor.",
    ),
    Param(
        "row_height_factor",
        "Rows",
        "float",
        0.2,
        2,
        0.01,
        show_if={"auto_row_heights": False},
        help="Row height as a fraction of the header height. Measure one data "
        "row and divide by the header height.\n"
        "If the grid skips rules or puts rows between them, this is off. "
        "Small errors are corrected by the search radius.",
    ),
    Param(
        "min_row_height_factor",
        "Rows",
        "float",
        0.1,
        1.5,
        0.05,
        show_if={"auto_row_heights": True},
        help="Shortest row that auto detection accepts, as a fraction of the "
        "header height. Raise it when lines of text are taken for rules.",
    ),
    Param(
        "max_row_height_factor",
        "Rows",
        "float",
        0.5,
        3,
        0.05,
        show_if={"auto_row_heights": True},
        help="Longest row that auto detection accepts, as a fraction of the "
        "header height. Longer gaps are split into rows of equal height. "
        "Lower it when rules are missed and rows come out twice too high.",
    ),
    Param(
        "search_radius",
        "Grid",
        "int",
        5,
        200,
        1,
        help="How far, in pixels, a corner may be from where the grid "
        "expects it.\n"
        "Raise it for curved or warped pages, when the grid lags behind the "
        "real rules.\n"
        "Lower it when corners jump to text, stains or a neighbouring rule. "
        "Keep it below half the smallest row height.",
    ),
    Param(
        "smoothing",
        "Grid",
        "float",
        0,
        1,
        0.05,
        help="Pulls every corner toward a straight line through its row and "
        "column neighbours. 0 is off; 1 makes every row and column straight.\n"
        "Use a little (0.1 to 0.3) when single corners jump to text or "
        "stains. More makes the grid straighter, but it can cut through "
        "pages that really curve.",
    ),
    Param(
        "matching_scale",
        "Speed",
        "float",
        0.1,
        1,
        0.05,
        help="Image scale for finding the header (feature matching). Lower "
        "is faster: 0.5 is about 4 times faster than 1.\n"
        "Too low and the header is not found (you get an error).\n"
        "In the tuner, a change re-aligns every image once, so the first run "
        "after a change is slower.",
    ),
    Param(
        "detection_scale",
        "Speed",
        "float",
        0.1,
        1,
        0.05,
        help="Scale of the image that binarization, intersection matching and "
        "grid growing run on. Line thickness, kernel size and the other pixel "
        "sizes stay in full-size pixels; taulu scales them along.\n"
        "Lower is much faster on large images: the tuner starts at a scale "
        "that brings the long side to about 2000 pixels.\n"
        "Raise it when corners are off by a few pixels, thin or faint rules "
        "disappear in the Binary layer, or auto row heights miss rows.",
    ),
    Param(
        "position_weight",
        "Corner search",
        "float",
        0,
        1,
        0.05,
        help="How much a corner candidate is penalised for being far from "
        "where the grid expects it. Higher is more conservative; lower "
        "allows more deviation on warped pages.",
    ),
    Param(
        "detection_threshold",
        "Corner search",
        "float",
        0,
        1,
        0.01,
        help="Minimum strength of an intersection dot to accept a corner. "
        "Lower it when good corners are rejected; raise it when the grid "
        "accepts noise.",
    ),
    Param(
        "pathfinding_threshold",
        "Corner search",
        "float",
        0,
        1,
        0.01,
        help="Above this confidence, the grower jumps straight to the next "
        "corner; below it, it follows the rule with A* (slower, more "
        "robust).",
    ),
    Param(
        "min_rows",
        "Growing",
        "int",
        1,
        100,
        1,
        help="Minimum number of rows before the grower may stop. Raise it "
        "when the grid stops too early.",
    ),
    Param(
        "extrapolation_distance",
        "Growing",
        "int",
        1,
        50,
        1,
        help="Number of earlier rows used to predict the next one. Higher is "
        "smoother but reacts slower to changes in row height.",
    ),
    Param(
        "growing_resets",
        "Growing",
        "int",
        0,
        10,
        1,
        help="Times the grower removes its weakest corners and grows them "
        "again. Can fix bad corners, costs time.",
    ),
    Param(
        "reset_fraction",
        "Growing",
        "float",
        0,
        1,
        0.05,
        help="Fraction of corners removed in each reset.",
    ),
    Param(
        "feature_detector",
        "Header alignment",
        "choice",
        choices=["orb", "sift", "akaze"],
        help="Feature matching method to find the header. akaze is a good "
        "default, sift is the most robust and slowest, orb the fastest.",
    ),
]
TUNABLE = {p.name for p in PARAMS} - {"smoothing"}
SMOOTH_MAX_ITERATIONS = 5


def smoothing_settings(level: float) -> dict[str, Any]:
    """
    Map one smoothing level in [0, 1] to `smooth`, `smooth_strength` and
    `smooth_iterations`.

    The level is the share of a corner's offset from its regression line that
    all passes together remove (`1 - (1 - strength) ** iterations`). Higher
    levels use more passes, so corrections spread further over the grid.
    """
    level = min(max(float(level), 0.0), 1.0)
    if level == 0:
        return {"smooth": False}
    iterations = 1 + round(level * (SMOOTH_MAX_ITERATIONS - 1))
    return {
        "smooth": True,
        "smooth_strength": round(1 - (1 - level) ** (1 / iterations), 3),
        "smooth_iterations": iterations,
    }


def smoothing_level(config: TauluConfig) -> float:
    """The smoothing level (see `smoothing_settings`) of a config."""
    if not config.smooth:
        return 0.0
    return round(1 - (1 - config.smooth_strength) ** config.smooth_iterations, 2)


# alignment depends only on these (plus the image and the templates)
ALIGNMENT_KEYS = ("feature_detector", "matching_scale")
# what Taulu uses when the config value is None
NONE_MEANS = {"row_height_factor": 1.0}


def _splittable(name: str) -> bool:
    if name not in TauluConfig.model_fields:
        return False
    annotation = TauluConfig.model_fields[name].annotation
    return "Split" in repr(annotation) or any(
        "Split" in repr(a) for a in get_args(annotation)
    )


def _to_ui(value: Any) -> Any:
    if isinstance(value, Split):
        return {"left": value.left, "right": value.right}
    return value


def _from_ui(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"left", "right"}:
        return Split(value["left"], value["right"])
    return value


def decode_image(data_url: Any) -> MatLike:
    """Decode a `data:image/...;base64,...` URL from a browser upload."""
    try:
        _, data = str(data_url).split(",", 1)
        buf = np.frombuffer(base64.b64decode(data), np.uint8)
    except ValueError as e:
        raise RpcError("the upload is not a base64 data URL") from e
    image = cv.imdecode(buf, cv.IMREAD_COLOR)
    if image is None:
        raise RpcError("the upload is not an image OpenCV can read")
    return image


@dataclass
class Entry:
    name: str
    image: MatLike


class TunerApp(WebApp):
    """
    Tune `TauluConfig` parameters while looking at segmentations.

    The result (after Done) is the last saved `TauluConfig`, or None.
    """

    script = "tuner"
    title = "taulu tune"

    def __init__(
        self,
        config: TauluConfig,
        images: list[PathLike[str] | str] | None = None,
        output: PathLike[str] | str = "taulu.toml",
    ):
        super().__init__()
        self.config = config
        self.output = Path(output)
        self.images: dict[str, Entry] = {}
        self._next_id = 0
        self._alignments: dict[tuple[str, str], Any] = {}
        self._latest: dict[str, int] = {}
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(MAX_PARALLEL)
        for path in images or []:
            image = cv.imread(os.fspath(path)) if Path(path).is_file() else None
            if image is None:
                raise FileNotFoundError(f"could not read image {path}")
            self._add(Path(path).name, image)

    def _add(self, name: str, image: MatLike) -> dict:
        with self._lock:
            image_id = str(self._next_id)
            self._next_id += 1
            self.images[image_id] = Entry(name, image)
        return self._describe(image_id)

    def _describe(self, image_id: str) -> dict:
        entry = self.images[image_id]
        return {
            "id": image_id,
            "name": entry.name,
            "image": encode_image(entry.image, max_side=DISPLAY_SIDE),
        }

    def _entry(self, image_id: Any) -> Entry:
        entry = self.images.get(str(image_id))
        if entry is None:
            raise RpcError(f"unknown image {image_id!r}")
        return entry

    def _config(self, values: Any) -> TauluConfig:
        if not isinstance(values, dict):
            raise RpcError("values must be an object")
        changes = {
            k: _from_ui(v)
            for k, v in values.items()
            if k in TUNABLE
            # keep None when the UI shows what None means, so it is not saved
            and not (getattr(self.config, k) is None and v == NONE_MEANS.get(k))
        }
        if "smoothing" in values and values["smoothing"] != smoothing_level(
            self.config
        ):
            try:
                changes |= smoothing_settings(values["smoothing"])
            except (TypeError, ValueError) as e:
                raise RpcError("smoothing must be a number") from e
        try:
            return TauluConfig(**(dict(self.config) | changes))
        except ValidationError as e:
            raise RpcError(str(e)) from e

    def _alignment(self, image_id: str, config: TauluConfig, taulu: Any) -> Any:
        key = (
            image_id,
            json.dumps([_to_ui(getattr(config, k)) for k in ALIGNMENT_KEYS]),
        )
        if key not in self._alignments:
            self._alignments[key] = taulu.align(self.images[image_id].image)
        return self._alignments[key]

    @rpc
    def load(self, _payload: Payload) -> dict:
        fields = TauluConfig.model_fields
        params = [
            asdict(p)
            | {
                "default": fields[p.name].default if p.name in fields else 0,
                "splittable": _splittable(p.name),
            }
            for p in PARAMS
        ]

        def value(name: str) -> Any:
            if name == "smoothing":
                return smoothing_level(self.config)
            current = getattr(self.config, name)
            return _to_ui(current if current is not None else NONE_MEANS.get(name))

        initial = {p.name: value(p.name) for p in PARAMS}
        template = self.config.template_path
        return {
            "groups": [asdict(g) for g in GROUPS],
            "params": params,
            # `initial` is the config as loaded (what reset goes back to);
            # `values` adds the suggestions for these images
            "initial": initial,
            "values": initial | self._suggestions(),
            "split": isinstance(template, Split),
            "templates": [template.left, template.right]
            if isinstance(template, Split)
            else [template],
            "output": str(self.output),
            "images": [self._describe(i) for i in self.images],
        }

    def _suggestions(self) -> dict[str, Any]:
        """Values that suit the current images better than the defaults."""
        # only replace the default, never a scale the config sets
        if self.config.detection_scale != 1.0:
            return {}
        scale = suggested_detection_scale([e.image for e in self.images.values()])
        return {"detection_scale": scale} if scale != 1.0 else {}

    @rpc
    def add_image(self, payload: Payload) -> dict:
        entry = self._add(
            str(payload.get("name", "image")), decode_image(payload.get("data"))
        )
        return entry | {"suggestions": self._suggestions()}

    @rpc
    def remove_image(self, payload: Payload) -> None:
        image_id = str(payload.get("id"))
        with self._lock:
            self.images.pop(image_id, None)
            self._alignments = {
                k: v for k, v in self._alignments.items() if k[0] != image_id
            }

    @rpc
    def segment(self, payload: Payload) -> dict:
        """Segment one image; returns points, or an error, or `stale`."""
        from ..taulu import Taulu

        image_id = str(payload.get("id"))
        entry = self._entry(image_id)
        generation = int(payload.get("generation", 0))
        with self._lock:
            self._latest[image_id] = max(self._latest.get(image_id, 0), generation)

        with self._slots:
            if generation < self._latest[image_id]:
                return {"stale": True}
            try:
                config = self._config(payload.get("values", {}))
                start = time.perf_counter()
                taulu = Taulu.from_config(config)
                table = taulu.segment_table(
                    entry.image,
                    alignment=self._alignment(image_id, config, taulu),
                )
            except (RpcError, TauluException, ValueError, AssertionError) as e:
                message = e.message if isinstance(e, TauluException) else str(e)
                return {"error": message or type(e).__name__}
        return {
            "points": table.points,
            "rows": table.rows,
            "cols": table.cols,
            "seconds": round(time.perf_counter() - start, 2),
        }

    @rpc
    def stages(self, payload: Payload) -> dict:
        """The binary and intersection images for one image and side."""
        from ..taulu import Taulu

        entry = self._entry(payload.get("id"))
        try:
            detector = Taulu.from_config(
                self._config(payload.get("values", {}))
            )._grid_detector
        except TauluException as e:
            raise RpcError(e.message) from e
        if isinstance(detector, Split):
            detector = (
                detector.right if payload.get("side") == "right" else detector.left
            )
        stages = cast(TableDetector, detector).stages(entry.image)
        # "binary" is shown after gap filling: that is what the cross kernel
        # is matched against, so line_gap_fill is visible too
        # the stages are at detection scale; draw them at the image's full size
        size = (entry.image.shape[1], entry.image.shape[0])
        return {
            "binary": encode_image(stages["dilated"], DISPLAY_SIDE, size=size),
            "intersections": encode_image(
                stages["intersections"], DISPLAY_SIDE, size=size
            ),
        }

    @rpc
    def toml(self, payload: Payload) -> dict:
        return {"text": self._config(payload.get("values", {})).to_toml()}

    @rpc
    def save(self, payload: Payload) -> dict:
        config = self._config(payload.get("values", {}))
        if self.output.exists() and not payload.get("overwrite"):
            return {"exists": True, "path": str(self.output)}
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(config.to_toml())
        self.result = config
        return {"saved": str(self.output)}

    @rpc
    def close(self, _payload: Payload) -> None:
        """End the session; the result stays the last saved config."""
        self.finish(self.result)
