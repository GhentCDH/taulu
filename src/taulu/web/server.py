"""
Serve a `WebApp` in the browser with the standard library only.

The server listens on 127.0.0.1 and every API call must carry a random
token, so other users and web pages cannot call the RPC methods.
"""

import json
import logging
import secrets
import webbrowser
from collections.abc import Callable
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any
from urllib.parse import urlsplit

from .app import RpcError, WebApp
from .bundle import bundle, stylesheet

logger = logging.getLogger(__name__)

TOKEN_HEADER = "X-Taulu-Token"

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="style.css">
</head>
<body class="taulu-page">
<div id="app"></div>
<script type="module">
import app from "./app.js";
app.render({{ model: null, el: document.getElementById("app") }});
</script>
</body>
</html>
"""


class _Server(ThreadingHTTPServer):
    # join handler threads on close, so the response to the final call
    # (save, cancel) reaches the browser before the process continues
    daemon_threads = False

    def __init__(self, address, app: WebApp, token: str):
        super().__init__(address, _Handler)
        self.app = app
        self.token = token


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format: str, *args: Any):
        logger.debug(format, *args)

    def _send(self, status: int, body: str | bytes, content_type: str):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, value: Any):
        self._send(status, json.dumps(value), "application/json")

    def do_GET(self):
        app = self.server.app
        match urlsplit(self.path).path:
            case "/":
                page = PAGE.format(title=escape(app.title))
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            case "/app.js":
                self._send(HTTPStatus.OK, bundle(app.script), "text/javascript")
            case "/style.css":
                self._send(HTTPStatus.OK, stylesheet(), "text/css")
            case "/favicon.ico":
                self._send(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
            case _:
                self._send(HTTPStatus.NOT_FOUND, "not found", "text/plain")

    def do_POST(self):
        path = urlsplit(self.path).path
        if not path.startswith("/api/"):
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        if not secrets.compare_digest(
            self.headers.get(TOKEN_HEADER, ""), self.server.token
        ):
            return self._json(HTTPStatus.FORBIDDEN, {"error": "bad token"})

        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            result = self.server.app.dispatch(path.removeprefix("/api/"), payload)
        except (RpcError, json.JSONDecodeError) as e:
            return self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
        except Exception as e:
            logger.exception("RPC %s failed", path)
            return self._json(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"}
            )
        self._json(HTTPStatus.OK, {"result": result})


def _print_url(url: str):
    # flush: the URL must show at once, also when stdout is a pipe or file
    print(f"taulu: open {url}", flush=True)


def serve(
    app: WebApp,
    port: int = 0,
    open_browser: bool = True,
    announce: Callable[[str], None] = _print_url,
) -> Any:
    """
    Serve `app` until it calls `finish` (or Ctrl+C), then return its result.

    Args:
        app: the web app to serve
        port: port on 127.0.0.1, 0 picks a free one
        open_browser: open the page in the default browser
        announce: called with the page URL (default: print it)
    """
    token = secrets.token_urlsafe(16)
    server = _Server(("127.0.0.1", port), app, token)
    url = f"http://127.0.0.1:{server.server_port}/#token={token}"

    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    announce(url)
    if open_browser:
        webbrowser.open(url)

    try:
        # short waits keep Ctrl+C responsive
        while not app.wait(0.2):
            pass
    except KeyboardInterrupt:
        app.finish(None)
    finally:
        server.shutdown()
        server.server_close()
    return app.result
