import threading
from collections.abc import Callable
from typing import Any

type Payload = dict[str, Any]


class RpcError(Exception):
    """An error that is shown to the user as is (bad input, missing file)."""


def rpc[F: Callable[..., Any]](method: F) -> F:
    """Mark a `WebApp` method as callable from JavaScript."""
    method._rpc = True
    return method


class WebApp:
    """
    Base class for a web UI.

    Subclasses set `script` (the app file in `static/`, without `.js`) and
    `title`, and mark the methods that JavaScript may call with `@rpc`. Each
    RPC method takes one JSON object and returns something JSON serializable.

    A UI ends by calling `finish(result)`; the host (server or widget) then
    hands `result` back to the Python caller.
    """

    script: str = ""
    title: str = "taulu"

    def __init__(self):
        self.result: Any = None
        self._done = threading.Event()

    def dispatch(self, method: str, payload: Payload) -> Any:
        handler = getattr(self, method, None)
        if handler is None or not getattr(handler, "_rpc", False):
            raise RpcError(f"unknown method {method!r}")
        return handler(payload)

    def finish(self, result: Any = None):
        self.result = result
        self._done.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    @rpc
    def cancel(self, _payload: Payload) -> None:
        """Close the UI without a result."""
        self.finish(None)
