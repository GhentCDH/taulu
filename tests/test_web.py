"""Tests for the shared web layer: WebApp dispatch, the bundle and the HTTP server."""

import json
import threading
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import numpy as np
import pytest

from taulu.web import RpcError, WebApp, rpc
from taulu.web import server as web_server
from taulu.web.bundle import bundle
from taulu.web.images import encode_image


class EchoApp(WebApp):
    script = "echo"
    title = "echo"

    @rpc
    def echo(self, payload):
        return payload

    @rpc
    def fail(self, _payload):
        raise RpcError("bad input")

    @rpc
    def crash(self, _payload):
        raise ValueError("boom")

    @rpc
    def done(self, payload):
        self.finish(payload["value"])
        return "bye"

    def not_exposed(self, _payload):
        return "secret"


def test_dispatch_only_rpc_methods():
    app = EchoApp()
    assert app.dispatch("echo", {"a": 1}) == {"a": 1}
    with pytest.raises(RpcError):
        app.dispatch("not_exposed", {})
    with pytest.raises(RpcError):
        app.dispatch("missing", {})


def test_encode_image_downscales_and_keeps_original_size():
    img = np.zeros((1000, 2000, 3), np.uint8)
    encoded = encode_image(img, max_side=500)
    assert encoded["url"].startswith("data:image/jpeg;base64,")
    assert (encoded["width"], encoded["height"]) == (2000, 1000)
    assert encoded["scale"] == 0.25
    assert encode_image(img)["scale"] == 1.0


def test_widget_rpc(monkeypatch):
    pytest.importorskip("anywidget")
    from taulu.web import widget as web_widget

    monkeypatch.setattr(web_widget, "bundle", lambda _script: "export default {};")
    widget = web_widget.make_widget(EchoApp())
    sent: list[dict] = []
    monkeypatch.setattr(widget, "send", sent.append)

    widget._on_rpc(widget, {"id": 1, "method": "echo", "payload": {"a": 1}}, [])
    widget._on_rpc(widget, {"id": 2, "method": "fail", "payload": {}}, [])
    widget._on_rpc(widget, {"id": 3, "method": "crash", "payload": {}}, [])
    widget._on_rpc(widget, {"unrelated": True}, [])
    widget._on_rpc(widget, {"id": 4, "method": "done", "payload": {"value": 7}}, [])

    assert sent == [
        {"id": 1, "result": {"a": 1}},
        {"id": 2, "error": "bad input"},
        {"id": 3, "error": "ValueError: boom"},
        {"id": 4, "result": "bye"},
    ]
    assert widget.done and widget.result == 7


def test_bundle_unknown_app():
    with pytest.raises(FileNotFoundError):
        bundle("does-not-exist")


@pytest.fixture
def served(monkeypatch):
    """Run serve() in a thread; yield (base url, token, app, result holder)."""
    monkeypatch.setattr(web_server, "bundle", lambda _script: "export default {};")
    app = EchoApp()
    ready = threading.Event()
    urls: list[str] = []
    result: dict = {}

    def announce(url):
        urls.append(url)
        ready.set()

    def run():
        result["value"] = web_server.serve(app, open_browser=False, announce=announce)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert ready.wait(5)
    parts = urlsplit(urls[0])
    token = parts.fragment.removeprefix("token=")
    yield f"{parts.scheme}://{parts.netloc}", token, app, result
    app.finish(None)
    thread.join(5)


def _post(base, method, payload, token):
    request = urllib.request.Request(
        f"{base}/api/{method}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", web_server.TOKEN_HEADER: token},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_server_serves_page_and_bundle(served):
    base, *_ = served
    with urllib.request.urlopen(f"{base}/", timeout=5) as response:
        assert "<title>echo</title>" in response.read().decode()
    with urllib.request.urlopen(f"{base}/app.js", timeout=5) as response:
        assert response.read().decode() == "export default {};"
    with urllib.request.urlopen(f"{base}/style.css", timeout=5) as response:
        assert ".taulu" in response.read().decode()


def test_server_rpc(served):
    base, token, *_ = served
    assert _post(base, "echo", {"x": [1, 2]}, token) == (200, {"result": {"x": [1, 2]}})
    assert _post(base, "fail", {}, token) == (400, {"error": "bad input"})
    assert _post(base, "crash", {}, token) == (500, {"error": "ValueError: boom"})
    assert _post(base, "missing", {}, token)[0] == 400


def test_server_rejects_bad_token(served):
    base, *_ = served
    assert _post(base, "echo", {}, "wrong") == (403, {"error": "bad token"})


def test_server_returns_result_on_finish(served):
    base, token, app, result = served
    assert _post(base, "done", {"value": 42}, token) == (200, {"result": "bye"})
    assert app.wait(5)
    # serve() returns in its thread once the app is finished
    for _ in range(50):
        if "value" in result:
            break
        threading.Event().wait(0.1)
    assert result["value"] == 42


def test_encode_image_reports_a_given_size():
    small = np.zeros((250, 500, 3), np.uint8)
    encoded = encode_image(small, size=(2000, 1000))
    assert (encoded["width"], encoded["height"]) == (2000, 1000)
    assert encoded["scale"] == 0.25
