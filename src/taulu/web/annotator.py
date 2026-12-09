"""
Python side of the header annotator.

The frontend works in source image pixels: a header is a crop rectangle
`[x, y, w, h]` plus rules `[x0, y0, x1, y1]` on the full image. Python crops,
converts rules to header pixels and writes the usual `header.png` +
`header.json` pair.
"""

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2 as cv
from cv2.typing import MatLike

from ..config import TauluConfig
from ..rule_detection import suggest_rules
from ..split import Split
from ..table_template import TableTemplate, _Rule
from .app import Payload, RpcError, WebApp, rpc
from .images import encode_image
from .segment import segment_preview

type Crop = tuple[int, int, int, int]
type RuleList = list[tuple[int, int, int, int]]

MIN_RULE_GAP = 5


@dataclass
class Header:
    name: str
    output: Path

    @property
    def annotation(self) -> Path:
        return self.output.with_suffix(".json")


def clamp_crop(crop: Any, width: int, height: int) -> Crop:
    """Clamp `[x, y, w, h]` to the image; raise if nothing is left."""
    try:
        x, y, w, h = (round(float(v)) for v in crop)
    except (TypeError, ValueError) as e:
        raise RpcError("crop must be [x, y, width, height]") from e
    x0, y0 = max(0, min(x, x + w)), max(0, min(y, y + h))
    x1, y1 = min(width, max(x, x + w)), min(height, max(y, y + h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise RpcError("the header crop is empty")
    return x0, y0, x1 - x0, y1 - y0


def _parse_rules(rules: Any) -> RuleList:
    try:
        return [(round(a), round(b), round(c), round(d)) for a, b, c, d in rules]
    except (TypeError, ValueError) as e:
        raise RpcError("rules must be a list of [x0, y0, x1, y1]") from e


def _shift(rules: RuleList, dx: int, dy: int) -> RuleList:
    return [(x0 + dx, y0 + dy, x1 + dx, y1 + dy) for x0, y0, x1, y1 in rules]


def check_rules(
    rules: Sequence[Sequence[int]], crop: Sequence[int] | None = None
) -> dict:
    """
    Describe the header that `rules` define, and what is wrong with it.

    Returns:
        `{"cols", "rows", "intersections": [[x, y], ...], "warnings": [str]}`
    """
    parsed = [_Rule(*r) for r in rules]
    template = TableTemplate(rules)
    h_rules, v_rules = template._h_rules, template._v_rules
    warnings: list[str] = []

    if diagonal := sum(not (r._is_horizontal() or r._is_vertical()) for r in parsed):
        warnings.append(f"{diagonal} diagonal rule(s) are ignored")
    if len(h_rules) < 2:
        warnings.append("add the top and the bottom horizontal rule of the header")
    if len(h_rules) > 2:
        warnings.append(
            "taulu uses only the top two horizontal rules, remove the others"
        )
    if len(v_rules) < 2:
        warnings.append("add at least two vertical rules")
    if any(b._x - a._x < MIN_RULE_GAP for a, b in pairwise(v_rules)):
        warnings.append("two vertical rules are almost on top of each other")
    if any(b._y - a._y < MIN_RULE_GAP for a, b in pairwise(h_rules)):
        warnings.append("two horizontal rules are almost on top of each other")

    intersections = [
        point
        for h in h_rules[:2]
        for v in v_rules
        if (point := h.intersection(v)) is not None
    ]
    if crop is not None:
        x, y, w, h = crop
        margin = 0.05 * max(w, h)
        outside = [
            p
            for p in intersections
            if not (x - margin <= p[0] <= x + w + margin)
            or not (y - margin <= p[1] <= y + h + margin)
        ]
        if outside:
            warnings.append(f"{len(outside)} intersection(s) fall outside the crop")

    return {
        "cols": max(0, len(v_rules) - 1),
        "rows": max(0, len(h_rules) - 1),
        "intersections": [[round(px, 1), round(py, 1)] for px, py in intersections],
        "warnings": warnings,
    }


class AnnotatorApp(WebApp):
    """
    Annotate one or two (split table) headers on a table image.

    The result (after Save) is a dict from header name to `TableTemplate`.
    """

    script = "annotator"
    title = "taulu annotate"

    def __init__(
        self,
        image_path: PathLike[str] | str,
        output: PathLike[str] | str | Split[PathLike[str]] | Split[str],
    ):
        super().__init__()
        self.image_path = Path(image_path)
        image = cv.imread(os.fspath(self.image_path))
        if image is None:
            raise FileNotFoundError(f"could not read image {self.image_path}")
        self.image: MatLike = image

        if isinstance(output, Split):
            self.headers = [
                Header("left", Path(os.fspath(output.left))),
                Header("right", Path(os.fspath(output.right))),
            ]
        else:
            self.headers = [Header("header", Path(output))]
        for header in self.headers:
            if header.output.is_dir():
                raise ValueError(f"output {header.output} is a directory")

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h

    def _header(self, name: Any) -> Header:
        header = next((h for h in self.headers if h.name == name), None)
        if header is None:
            raise RpcError(f"unknown header {name!r}")
        return header

    def _existing(self, header: Header) -> dict:
        """An earlier annotation of `header`, in source pixels, if it has a crop."""
        try:
            data = json.loads(header.annotation.read_text())
            x, y, w, h = data["source"]["crop"]
            rules = _parse_rules(
                [[r["x0"], r["y0"], r["x1"], r["y1"]] for r in data["rules"]]
            )
        except (OSError, KeyError, TypeError, ValueError, RpcError):
            return {"crop": None, "rules": []}
        return {"crop": [x, y, w, h], "rules": _shift(rules, x, y)}

    @rpc
    def load(self, _payload: Payload) -> dict:
        return {
            "image": encode_image(self.image),
            "source": str(self.image_path),
            "headers": [
                {"name": h.name, "output": str(h.output), **self._existing(h)}
                for h in self.headers
            ],
        }

    @rpc
    def suggest(self, payload: Payload) -> dict:
        x, y, w, h = clamp_crop(payload.get("crop"), *self.size)
        rules = suggest_rules(self.image[y : y + h, x : x + w])
        return {"rules": _shift(rules, x, y)}

    @rpc
    def preview(self, payload: Payload) -> dict:
        crop = payload.get("crop")
        return check_rules(
            _parse_rules(payload.get("rules", [])),
            clamp_crop(crop, *self.size) if crop is not None else None,
        )

    def _parsed_headers(self, payload: Payload) -> list[tuple[Header, Crop, RuleList]]:
        states = {s.get("name"): s for s in payload.get("headers", [])}
        missing = [h.name for h in self.headers if h.name not in states]
        if missing:
            raise RpcError(f"missing header(s): {', '.join(missing)}")
        parsed = []
        for header in self.headers:
            state = states[header.name]
            if state.get("crop") is None:
                raise RpcError(f"crop the {header.name} header first")
            crop = clamp_crop(state["crop"], *self.size)
            rules = _parse_rules(state.get("rules", []))
            if problems := check_rules(rules)["warnings"]:
                raise RpcError(f"{header.name}: {problems[0]}")
            parsed.append((header, crop, rules))
        return parsed

    def _write(self, crop: Crop, rules: RuleList, output: Path):
        x, y, w, h = crop
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv.imwrite(os.fspath(output), self.image[y : y + h, x : x + w]):
            raise RpcError(f"could not write {output}")
        TableTemplate(_shift(rules, -x, -y)).save(
            output.with_suffix(".json"),
            source={"image": str(self.image_path), "crop": [x, y, w, h]},
        )

    @rpc
    def test(self, payload: Payload) -> dict:
        """Segment the source image with the current annotation(s)."""
        headers = self._parsed_headers(payload)
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{h.name}.png" for h, *_ in headers]
            for (_, crop, rules), path in zip(headers, paths, strict=True):
                self._write(crop, rules, path)
            template = (
                Split(str(paths[0]), str(paths[1]))
                if len(paths) == 2
                else str(paths[0])
            )
            points = segment_preview(TauluConfig(template_path=template), self.image)
        return {"points": points}

    @rpc
    def save(self, payload: Payload) -> dict:
        headers = self._parsed_headers(payload)
        for header, crop, rules in headers:
            self._write(crop, rules, header.output)
        self.finish(
            {
                header.name: TableTemplate(_shift(rules, -crop[0], -crop[1]))
                for header, crop, rules in headers
            }
        )
        return {"saved": [str(h.output) for h, *_ in headers]}
