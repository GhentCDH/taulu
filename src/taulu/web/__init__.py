"""
Small web UIs for taulu (header annotation, later parameter tuning).

Each UI is a `WebApp`: a set of Python RPC methods plus one JavaScript app.
The same app runs in a browser tab (`server.serve`) or in a notebook
(`widget.make_widget`), so the frontend is written once.
"""

from .app import RpcError, WebApp, rpc

__all__ = ["RpcError", "WebApp", "rpc"]
