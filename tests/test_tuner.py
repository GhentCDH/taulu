"""Tests for the parameter tuner and the pieces it relies on."""

from os import PathLike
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


def _app(tmp_path, **kwargs):
    from taulu.web.tuner import TunerApp

    return TunerApp(
        TauluConfig(template_path=TEMPLATES),
        images=[table_image_path(0)],
        output=tmp_path / "tuned.toml",
        **kwargs,
    )


@needs_table
def test_load_describes_params_and_images(tmp_path):
    loaded = _app(tmp_path).load({})
    params = {p["name"]: p for p in loaded["params"]}
    assert params["search_radius"]["splittable"]
    assert not params["smoothing"]["splittable"]
    assert params["intersection_kernel_size"]["step"] == 2
    assert params["row_height_factor"]["show_if"] == {"auto_row_heights": False}
    assert all(p["help"] for p in loaded["params"])
    assert loaded["values"]["search_radius"] == 40
    assert loaded["values"]["smoothing"] == 0.0
    groups = {g["name"]: g for g in loaded["groups"]}
    assert groups["Intersection detection"]["main"]
    assert "Binary" in groups["Intersection detection"]["tip"]
    assert not groups["Growing"]["main"]
    assert {p["group"] for p in loaded["params"]} <= set(groups)
    assert loaded["split"] and len(loaded["templates"]) == 2
    assert [i["name"] for i in loaded["images"]] == ["table_00.png"]


@needs_table
def test_segment_and_per_side_values(tmp_path):
    app = _app(tmp_path)
    result = app.segment(
        {"id": "0", "generation": 1, "values": {"auto_row_heights": True}}
    )
    assert (result["rows"], result["cols"]) == (13, 20)

    split = app.segment(
        {
            "id": "0",
            "generation": 2,
            "values": {"search_radius": {"left": 50, "right": 70}},
        }
    )
    assert "points" in split
    # an older generation than the latest one is skipped
    assert app.segment({"id": "0", "generation": 1, "values": {}}) == {"stale": True}


@needs_table
def test_segment_reports_bad_values(tmp_path):
    result = _app(tmp_path).segment(
        {"id": "0", "generation": 1, "values": {"search_radius": "wide"}}
    )
    assert "error" in result


@needs_table
def test_add_and_remove_image(tmp_path):
    import base64

    from taulu.web import RpcError

    app = _app(tmp_path)
    image = cv2.imread(table_image_path(0))
    assert image is not None
    _, png = cv2.imencode(".png", image[:500, :500])
    data = "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()
    added = app.add_image({"name": "crop.png", "data": data})
    assert added["image"]["width"] == 500
    app.remove_image({"id": added["id"]})
    assert added["id"] not in app.images
    with pytest.raises(RpcError):
        app.add_image({"name": "x", "data": "data:image/png;base64,bm90IGFuIGltYWdl"})


@needs_table
def test_stages_per_side(tmp_path):
    stages = _app(tmp_path).stages({"id": "0", "side": "right", "values": {}})
    assert set(stages) == {"binary", "intersections"}
    assert stages["binary"]["width"] == 4160


@needs_table
def test_toml_save_and_close(tmp_path):
    app = _app(tmp_path)
    values = {"search_radius": {"left": 50, "right": 70}, "smoothing": 0.5}
    assert "[search_radius]" in app.toml({"values": values})["text"]

    assert "saved" in app.save({"values": values})
    # a second save asks before it overwrites
    assert app.save({"values": values}) == {
        "exists": True,
        "path": str(tmp_path / "tuned.toml"),
    }
    assert "saved" in app.save({"values": values, "overwrite": True})

    loaded = TauluConfig.from_toml(tmp_path / "tuned.toml")
    assert loaded.smooth and loaded.search_radius.right == 70  # ty: ignore[unresolved-attribute]

    app.close({})
    assert app.done and app.result.smooth


@needs_table
def test_unchanged_none_value_is_not_saved(tmp_path):
    app = _app(tmp_path)
    values = app.load({})["values"]
    assert values["row_height_factor"] == 1.0
    assert "row_height_factor" not in app.toml({"values": values})["text"]
    values["row_height_factor"] = 0.9
    assert "row_height_factor = 0.9" in app.toml({"values": values})["text"]


def test_tune_needs_templates():
    from taulu.error import TauluException

    with pytest.raises(TauluException, match="annotate the header first"):
        Taulu.tune(backend="browser")


@needs_table
def test_tune_browser_backend(monkeypatch, tmp_path):
    from taulu.web import server as web_server
    from taulu.web.tuner import TunerApp

    calls = {}

    def fake_serve(app, port, open_browser):
        calls.update(app=app, port=port, open_browser=open_browser)
        return "config"

    monkeypatch.setattr(web_server, "serve", fake_serve)
    toml = tmp_path / "base.toml"
    toml.write_text(TauluConfig(template_path="x.png", search_radius=33).to_toml())

    result = Taulu.tune(
        [table_image_path(0)],
        toml,
        template_path=Split[PathLike[str]](
            EXAMPLES / "table_00_header_left.png",
            EXAMPLES / "table_00_header_right.png",
        ),
        output=tmp_path / "out.toml",
        backend="browser",
        open_browser=False,
    )
    app = calls["app"]
    assert result == "config" and isinstance(app, TunerApp)
    assert app.config.search_radius == 33
    assert isinstance(app.config.template_path, Split)
    assert len(app.images) == 1 and not calls["open_browser"]


@needs_table
def test_tune_notebook_backend(tmp_path):
    pytest.importorskip("anywidget")
    widget = Taulu.tune(
        [table_image_path(0)],
        template_path=TEMPLATES,
        output=tmp_path / "t.toml",
        backend="notebook",
    )
    assert widget.app.script == "tuner"
    assert widget.result is None


@needs_table
def test_header_not_found_is_a_clear_error(tmp_path):
    result = _app(tmp_path).segment(
        {"id": "0", "generation": 1, "values": {"matching_scale": 0.1}}
    )
    assert "could not find the header" in result["error"]


def test_smoothing_level_round_trip():
    from taulu.web.tuner import smoothing_level, smoothing_settings

    assert smoothing_settings(0) == {"smooth": False}
    for level in (0.1, 0.25, 0.5, 0.75, 1.0):
        settings = smoothing_settings(level)
        assert settings["smooth"]
        assert 1 <= settings["smooth_iterations"] <= 5
        config = TauluConfig(template_path="h.png", **settings)
        assert smoothing_level(config) == level
    # more smoothing uses more passes
    assert (
        smoothing_settings(0.9)["smooth_iterations"]
        > smoothing_settings(0.2)["smooth_iterations"]
    )


@needs_table
def test_unchanged_smoothing_keeps_the_config(tmp_path):
    from taulu.web.tuner import TunerApp

    config = TauluConfig(
        template_path=TEMPLATES, smooth=True, smooth_strength=0.4, smooth_iterations=2
    )
    app = TunerApp(config, images=[table_image_path(0)], output=tmp_path / "t.toml")
    values = app.load({})["values"]
    # the config is not on the slider's curve, so an untouched slider keeps it
    tuned = app._config(values)
    assert (tuned.smooth_strength, tuned.smooth_iterations) == (0.4, 2)


def test_suggested_detection_scale():
    import numpy as np

    from taulu.web.tuner import suggested_detection_scale

    def image(h, w):
        return np.zeros((h, w), np.uint8)

    assert suggested_detection_scale([]) == 1.0
    assert suggested_detection_scale([image(1500, 2000)]) == 1.0
    # long side 4160 -> 2000 / 4160 = 0.48, rounded down to 0.45
    assert suggested_detection_scale([image(3120, 4160)]) == 0.45
    # the largest image decides
    assert suggested_detection_scale([image(3120, 4160), image(5311, 6585)]) == 0.3


@needs_table
def test_large_images_get_a_lower_detection_scale(tmp_path):
    from taulu.web.tuner import TunerApp

    loaded = _app(tmp_path).load({})
    assert loaded["initial"]["detection_scale"] == 1.0
    assert loaded["values"]["detection_scale"] == 0.45

    # a scale that the config sets is kept
    config = TauluConfig(template_path=TEMPLATES, detection_scale=0.8)
    app = TunerApp(config, images=[table_image_path(0)], output=tmp_path / "t.toml")
    assert app.load({})["values"]["detection_scale"] == 0.8


@needs_table
def test_stages_at_detection_scale_are_drawn_full_size(tmp_path):
    stages = _app(tmp_path).stages(
        {"id": "0", "side": "left", "values": {"detection_scale": 0.25}}
    )
    assert (stages["binary"]["width"], stages["binary"]["height"]) == (4160, 3120)
    assert stages["binary"]["scale"] == pytest.approx(0.25, abs=0.01)


@needs_table
def test_low_detection_scale_finds_the_same_grid():
    import numpy as np

    image = cv2.imread(table_image_path(0))
    assert image is not None
    alignment = Taulu.from_config(TauluConfig(template_path=TEMPLATES)).align(image)

    def grid(scale):
        config = TauluConfig(
            template_path=TEMPLATES, row_height_factor=0.85, detection_scale=scale
        )
        return Taulu.from_config(config).segment_table(image, alignment=alignment)

    full, small = grid(1.0), grid(0.3)
    assert (small.rows, small.cols) == (full.rows, full.cols) == (13, 20)
    offsets = np.abs(np.array(small.points) - np.array(full.points))
    assert np.percentile(offsets, 95) <= 8
