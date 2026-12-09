"""Auto row height detection on a page photographed in perspective."""

from pathlib import Path

import cv2
import pytest
from util import files_exist, table_image_path

import taulu.grid as grid
from taulu import Split, Taulu, TauluConfig

EXAMPLES = Path(__file__).parent.parent / "examples"
TEMPLATES = Split(
    str(EXAMPLES / "table_00_header_left.png"),
    str(EXAMPLES / "table_00_header_right.png"),
)


@pytest.mark.skipif(
    not files_exist(table_image_path(0)), reason="data/table_00.png is missing"
)
def test_auto_row_heights_follow_slanted_rules(monkeypatch):
    # the vertical rules in table_00 slant up to 130 px over the table; the
    # rows are 130-165 px high everywhere on the page
    detected = []
    original = grid.TableDetector.detect_row_heights

    def spy(self, *args, **kwargs):
        heights = original(self, *args, **kwargs)
        detected.append(heights)
        return heights

    monkeypatch.setattr(grid.TableDetector, "detect_row_heights", spy)
    image = cv2.imread(table_image_path(0))
    assert image is not None
    table = Taulu.from_config(
        TauluConfig(template_path=TEMPLATES, auto_row_heights=True)
    ).segment_table(image)

    assert table.rows == 13
    for heights in detected:
        assert len(heights) >= 12
        assert all(125 <= h <= 170 for h in heights), heights
