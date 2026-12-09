"""
Python side of the parameter tuner.

The frontend sends parameter values as `{name: value}` where a per-side value
is `{"left": ..., "right": ...}`. Each image is segmented in its own call, so
results come in one by one; a call with an outdated `generation` is skipped.
"""

import base64
import json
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


@dataclass
class Param:
    name: str
    group: str
    kind: str  # "float", "int", "bool" or "choice"
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] = field(default_factory=list)


# slider ranges are practical tuning ranges, not hard limits
PARAMS = [
    Param("binarization_sensitivity", "Binarization", "float", 0.01, 0.5, 0.01),
    Param("line_gap_fill", "Lines", "int", 1, 20, 1),
    Param("line_thickness", "Lines", "int", 1, 40, 1),
    Param("intersection_kernel_size", "Lines", "int", 5, 101, 2),
    Param("search_radius", "Corner search", "int", 5, 200, 1),
    Param("position_weight", "Corner search", "float", 0, 1, 0.05),
    Param("detection_threshold", "Corner search", "float", 0, 1, 0.01),
    Param("pathfinding_threshold", "Corner search", "float", 0, 1, 0.01),
    Param("row_height_factor", "Rows", "float", 0.2, 2, 0.01),
    Param("auto_row_heights", "Rows", "bool"),
    Param("min_row_height_factor", "Rows", "float", 0.1, 1.5, 0.05),
    Param("max_row_height_factor", "Rows", "float", 0.5, 3, 0.05),
    Param("min_rows", "Growing", "int", 1, 100, 1),
    Param("extrapolation_distance", "Growing", "int", 1, 50, 1),
    Param("growing_resets", "Growing", "int", 0, 10, 1),
    Param("reset_fraction", "Growing", "float", 0, 1, 0.05),
    Param("smooth", "Smoothing", "bool"),
    Param("smooth_strength", "Smoothing", "float", 0, 1, 0.05),
    Param("smooth_iterations", "Smoothing", "int", 1, 10, 1),
    Param("smooth_degree", "Smoothing", "int", 1, 2, 1),
    Param("detection_scale", "Speed", "float", 0.1, 1, 0.05),
    Param("matching_scale", "Speed", "float", 0.1, 1, 0.05),
    Param("feature_detector", "Speed", "choice", choices=["orb", "sift", "akaze"]),
]
TUNABLE = {p.name for p in PARAMS}
# alignment depends only on these (plus the image and the templates)
ALIGNMENT_KEYS = ("feature_detector", "matching_scale")
# what Taulu uses when the config value is None
NONE_MEANS = {"row_height_factor": 1.0}


def _splittable(name: str) -> bool:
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
        params = [
            asdict(p)
            | {
                "description": TauluConfig.model_fields[p.name].description,
                "default": TauluConfig.model_fields[p.name].default,
                "splittable": _splittable(p.name),
            }
            for p in PARAMS
        ]
        template = self.config.template_path
        return {
            "params": params,
            "values": {
                p.name: _to_ui(
                    getattr(self.config, p.name)
                    if getattr(self.config, p.name) is not None
                    else NONE_MEANS.get(p.name)
                )
                for p in PARAMS
            },
            "split": isinstance(template, Split),
            "templates": [template.left, template.right]
            if isinstance(template, Split)
            else [template],
            "output": str(self.output),
            "images": [self._describe(i) for i in self.images],
        }

    @rpc
    def add_image(self, payload: Payload) -> dict:
        return self._add(
            str(payload.get("name", "image")), decode_image(payload.get("data"))
        )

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
        return {
            name: encode_image(stages[name], max_side=DISPLAY_SIDE)
            for name in ("binary", "intersections")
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
