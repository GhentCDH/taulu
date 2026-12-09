"""
Show a `WebApp` in a notebook with anywidget (`pip install taulu[notebook]`).

The widget loads the same bundle as the browser page. RPC calls arrive as
custom messages `{id, method, payload}` and are answered with
`{id, result}` or `{id, error}`.
"""

import logging
from typing import Any

from .app import RpcError, WebApp
from .bundle import bundle, stylesheet

logger = logging.getLogger(__name__)

try:
    import anywidget
except ImportError as e:
    raise ImportError(
        "the notebook UI needs anywidget, install it with `pip install taulu[notebook]`"
    ) from e


class WebAppWidget(anywidget.AnyWidget):
    """Base widget; `make_widget` sets `_esm` and `_css` per app."""

    def __init__(self, app: WebApp, **kwargs):
        super().__init__(**kwargs)
        self.app = app
        self.on_msg(self._on_rpc)

    def _on_rpc(self, _widget, content: Any, _buffers):
        if not isinstance(content, dict) or "method" not in content:
            return
        reply: dict[str, Any] = {"id": content.get("id")}
        try:
            reply["result"] = self.app.dispatch(
                content["method"], content.get("payload") or {}
            )
        except RpcError as e:
            reply["error"] = str(e)
        except Exception as e:
            logger.exception("RPC %s failed", content["method"])
            reply["error"] = f"{type(e).__name__}: {e}"
        self.send(reply)

    def __repr__(self) -> str:
        # notebooks show this text only when they cannot render the widget
        return (
            f"<{self.app.title} widget: the notebook could not show it. "
            "The frontend needs the anywidget and jupyter-widgets extensions; "
            "run Jupyter from the environment where taulu[notebook] is installed.>"
        )

    @property
    def done(self) -> bool:
        """True once the user saved (or cancelled) in the widget."""
        return self.app.done

    @property
    def result(self) -> Any:
        """What the app returned when it finished, e.g. the saved templates."""
        return self.app.result


def make_widget(app: WebApp) -> WebAppWidget:
    """A notebook widget that runs `app`."""
    widget_class = type(
        f"{type(app).__name__}Widget",
        (WebAppWidget,),
        {"_esm": bundle(app.script), "_css": stylesheet(), "__module__": __name__},
    )
    return widget_class(app)
