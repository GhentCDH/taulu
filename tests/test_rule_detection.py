import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from taulu.rule_detection import suggest_rules

EXAMPLES = Path(__file__).parent.parent / "examples"


def _split(rules) -> tuple[list[float], list[float]]:
    """Midpoint positions of vertical (x) and horizontal (y) rules."""
    vertical = [(r[0] + r[2]) / 2 for r in rules if abs(r[0] - r[2]) < abs(r[1] - r[3])]
    horizontal = [
        (r[1] + r[3]) / 2 for r in rules if abs(r[0] - r[2]) >= abs(r[1] - r[3])
    ]
    return sorted(vertical), sorted(horizontal)


@pytest.mark.parametrize("side", ["left", "right"])
def test_suggestions_match_annotation(side):
    header = EXAMPLES / f"table_00_header_{side}.png"
    annotated = [
        (r["x0"], r["y0"], r["x1"], r["y1"])
        for r in json.loads(header.with_suffix(".json").read_text())["rules"]
    ]

    img = cv2.imread(str(header))
    assert img is not None
    found_v, found_h = _split(suggest_rules(img))
    want_v, want_h = _split(annotated)

    assert len(found_v) == len(want_v)
    assert len(found_h) == len(want_h)
    # verticals are compared at their midpoints, which are close for straight rules
    assert np.allclose(found_v, want_v, atol=8)


def test_blank_image_has_no_rules():
    assert suggest_rules(np.full((200, 600, 3), 255, np.uint8)) == []
