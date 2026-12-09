"""Tests for the annotator's Python methods (no browser needed)."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from util import files_exist, table_image_path

from taulu import Split, TableTemplate, TauluConfig
from taulu.web import RpcError
from taulu.web.annotator import AnnotatorApp, check_rules, clamp_crop
from taulu.web.segment import segment_preview

EXAMPLES = Path(__file__).parent.parent / "examples"

# where the example headers were cropped from data/table_00.png
CROPS = {"left": [818, 984, 1240, 268], "right": [2123, 990, 1297, 228]}

needs_table = pytest.mark.skipif(
    not files_exist(table_image_path(0)), reason="data/table_00.png is missing"
)


def example_rules(side: str) -> list[list[int]]:
    """Rules of the example header, in table_00.png pixels."""
    x, y, *_ = CROPS[side]
    data = json.loads((EXAMPLES / f"table_00_header_{side}.json").read_text())
    return [[r["x0"] + x, r["y0"] + y, r["x1"] + x, r["y1"] + y] for r in data["rules"]]


def test_clamp_crop():
    assert clamp_crop([-10, -5, 50, 40], 100, 100) == (0, 0, 40, 35)
    assert clamp_crop([90, 90, 50, 50], 100, 100) == (90, 90, 10, 10)
    # a rectangle dragged up and to the left has a negative size
    assert clamp_crop([50, 50, -20, -10], 100, 100) == (30, 40, 20, 10)
    with pytest.raises(RpcError):
        clamp_crop([200, 200, 10, 10], 100, 100)
    with pytest.raises(RpcError):
        clamp_crop("nonsense", 100, 100)


def test_check_rules_good_header():
    result = check_rules(example_rules("left"), tuple(CROPS["left"]))
    assert result["warnings"] == []
    assert (result["cols"], result["rows"]) == (7, 1)
    assert len(result["intersections"]) == 2 * 8


def test_check_rules_warnings():
    verticals = [[10, 0, 10, 100], [50, 0, 50, 100]]
    top = [0, 10, 100, 10]
    middle = [0, 50, 100, 50]
    bottom = [0, 90, 100, 90]

    assert any(
        "top and the bottom" in w for w in check_rules([*verticals, top])["warnings"]
    )
    assert any(
        "top two" in w
        for w in check_rules([*verticals, top, middle, bottom])["warnings"]
    )
    assert any("two vertical" in w for w in check_rules([top, bottom])["warnings"])
    assert any(
        "almost on top" in w
        for w in check_rules([*verticals, [12, 0, 12, 100], top, bottom])["warnings"]
    )
    assert any(
        "diagonal" in w
        for w in check_rules([*verticals, top, bottom, [0, 0, 100, 100]])["warnings"]
    )


@needs_table
def test_load_without_existing_annotation(tmp_path):
    app = AnnotatorApp(
        table_image_path(0), Split(tmp_path / "l.png", tmp_path / "r.png")
    )
    loaded = app.load({})
    assert loaded["image"]["width"] == 4160
    assert [h["name"] for h in loaded["headers"]] == ["left", "right"]
    assert all(h["crop"] is None and h["rules"] == [] for h in loaded["headers"])


@needs_table
def test_suggest_in_source_pixels():
    app = AnnotatorApp(table_image_path(0), "unused.png")
    rules = app.suggest({"crop": CROPS["left"]})["rules"]
    assert len(rules) == len(example_rules("left"))
    x, y, w, h = CROPS["left"]
    assert all(x <= r[0] <= x + w and y <= r[1] <= y + h for r in rules)


@needs_table
def test_save_and_load_round_trip(tmp_path):
    outputs = Split(tmp_path / "left.png", tmp_path / "right.png")
    state = {
        "headers": [
            {"name": side, "crop": CROPS[side], "rules": example_rules(side)}
            for side in ("left", "right")
        ]
    }

    app = AnnotatorApp(table_image_path(0), outputs)
    assert app.save(state) == {"saved": [str(outputs.left), str(outputs.right)]}
    assert app.done
    assert set(app.result) == {"left", "right"}

    # the written files match the shipped example annotation
    for side in ("left", "right"):
        saved = TableTemplate.from_saved(tmp_path / f"{side}.json")
        example = TableTemplate.from_saved(EXAMPLES / f"table_00_header_{side}.json")
        assert saved.cell_widths() == example.cell_widths()

    # opening the annotation again restores crop and rules in source pixels
    reopened = AnnotatorApp(table_image_path(0), outputs).load({})
    for header in reopened["headers"]:
        assert header["crop"] == CROPS[header["name"]]
        assert header["rules"] == [tuple(r) for r in example_rules(header["name"])]


@needs_table
def test_save_requires_all_crops(tmp_path):
    app = AnnotatorApp(
        table_image_path(0), Split(tmp_path / "l.png", tmp_path / "r.png")
    )
    with pytest.raises(RpcError, match="crop the right header"):
        app.save(
            {
                "headers": [
                    {
                        "name": "left",
                        "crop": CROPS["left"],
                        "rules": example_rules("left"),
                    },
                    {"name": "right", "crop": None, "rules": []},
                ]
            }
        )
    assert not app.done


@needs_table
def test_segment_preview():
    image = cv2.imread(table_image_path(0))
    assert image is not None
    template = Split(
        str(EXAMPLES / "table_00_header_left.png"),
        str(EXAMPLES / "table_00_header_right.png"),
    )
    points = segment_preview(
        TauluConfig(template_path=template, auto_row_heights=True), image
    )
    # table_00 has 13 data rows, so 14 rows of corners
    assert len(points) == 14


def test_segment_preview_reports_taulu_errors():
    with pytest.raises(RpcError, match="could not read image"):
        segment_preview(
            TauluConfig(template_path="missing.png"), np.zeros((10, 10, 3), np.uint8)
        )
