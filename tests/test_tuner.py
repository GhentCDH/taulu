"""Tests for the parameter tuner and the pieces it relies on."""

from pathlib import Path

import cv2
import pytest
from util import files_exist, table_image_path

from taulu import Split, Taulu, TauluConfig

EXAMPLES = Path(__file__).parent.parent / "examples"
TEMPLATES = Split(
    str(EXAMPLES / "table_00_header_left.png"),
    str(EXAMPLES / "table_00_header_right.png"),
)

needs_table = pytest.mark.skipif(
    not files_exist(table_image_path(0)), reason="data/table_00.png is missing"
)


@needs_table
def test_cached_alignment_gives_same_grid():
    image = cv2.imread(table_image_path(0))
    assert image is not None
    taulu = Taulu.from_config(TauluConfig(template_path=TEMPLATES))
    alignment = taulu.align(image)

    # another Taulu with other detection parameters can reuse the alignment
    other = Taulu.from_config(TauluConfig(template_path=TEMPLATES, search_radius=80))
    assert (
        other.segment_table(image, alignment=alignment).points
        == other.segment_table(image).points
    )
