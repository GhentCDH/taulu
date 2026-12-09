"""
Join the shared frontend code and one app into a single ES module.

anywidget loads exactly one module and relative imports do not resolve in a
notebook, so the frontend uses no `import` statements: `static/core/*.js`
only declare top-level functions and constants, and the app file ends with
`export default { render }`. The browser page loads the same bundle.
"""

from functools import cache
from pathlib import Path

STATIC = Path(__file__).parent / "static"


@cache
def bundle(script: str) -> str:
    """The ES module for app `script` (a file name in `static/`, without `.js`)."""
    app = STATIC / f"{script}.js"
    if not app.is_file():
        raise FileNotFoundError(f"no web app named {script!r}")
    parts = [*sorted((STATIC / "core").glob("*.js")), app]
    return "\n".join(f"// --- {p.name}\n{p.read_text()}" for p in parts)


@cache
def stylesheet() -> str:
    return (STATIC / "core" / "style.css").read_text()
