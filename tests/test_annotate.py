import pytest
from util import files_exist, table_image_path

from taulu import Split, Taulu
from taulu.error import TauluException
from taulu.web import server as web_server
from taulu.web.annotator import AnnotatorApp

needs_table = pytest.mark.skipif(
    not files_exist(table_image_path(0)),
    reason="Files needed for test are missing",
)


def test_annotate_missing_image():
    with pytest.raises(TauluException):
        Taulu.annotate("does-not-exist.png", "header.png", backend="browser")


@needs_table
def test_annotate_rejects_bad_backend(tmp_path):
    with pytest.raises(TauluException):
        Taulu.annotate(table_image_path(0), tmp_path / "h.png", backend="opencv")  # ty: ignore[invalid-argument-type]


@needs_table
@pytest.mark.parametrize("backend", ["browser", "gui"])
def test_annotate_browser_backend(monkeypatch, tmp_path, backend):
    calls = {}

    def fake_serve(app, port, open_browser):
        calls.update(app=app, port=port, open_browser=open_browser)
        return "result"

    monkeypatch.setattr(web_server, "serve", fake_serve)
    outputs = Split(tmp_path / "l.png", tmp_path / "r.png")
    result = Taulu.annotate(
        table_image_path(0), outputs, backend=backend, open_browser=False, port=1234
    )

    assert result == "result"
    assert isinstance(calls["app"], AnnotatorApp)
    assert [h.name for h in calls["app"].headers] == ["left", "right"]
    assert (calls["port"], calls["open_browser"]) == (1234, False)


@needs_table
def test_annotate_notebook_backend(tmp_path):
    pytest.importorskip("anywidget")
    widget = Taulu.annotate(table_image_path(0), tmp_path / "h.png", backend="notebook")
    assert isinstance(widget.app, AnnotatorApp)
    assert not widget.done


@pytest.mark.visual
@needs_table
def test_annotate_in_browser(tmp_path):
    """Opens the annotator in your browser; crop, accept lines and save."""
    result = Taulu.annotate(table_image_path(0), tmp_path / "header.png")
    assert result is not None
    assert (tmp_path / "header.json").exists()
