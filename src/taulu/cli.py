"""
Command line interface.

Segment one table image and print the grid as JSON (`taulu <image>` is short
for `taulu segment <image>`)::

    taulu table.png -t header.png
    taulu table.png -t header_left.png -t header_right.png --search-radius 80
    taulu table.png -c table.toml -o grid.json
    taulu table.png -c table.toml --model model.pth

Train an intersection model (needs `taulu[nn]`) on images with grid JSON
files next to them::

    taulu train table_01.png table_02.png -o model.pth

Annotate the header(s) in the browser::

    taulu annotate table.png -o header.png
    taulu annotate table.png -o header_left.png -o header_right.png

Options given on the command line override values from the TOML config.
Numeric options apply to both sides of a split table; use a TOML config for
per-side values.
"""

import json
import logging
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import ValidationError
from rich.markup import escape
from typer.core import TyperGroup

from .config import TauluConfig
from .split import Split

CLI_FIELDS = (
    "binarization_sensitivity",
    "search_radius",
    "line_thickness",
    "line_gap_fill",
    "intersection_kernel_size",
    "detection_scale",
    "detection_threshold",
    "pathfinding_threshold",
    "position_weight",
    "min_rows",
    "row_height_factor",
    "auto_row_heights",
    "smooth",
    "growing_resets",
    "feature_detector",
    "matching_scale",
)

PARAMS = "Detection parameters"


class Detector(StrEnum):
    orb = "orb"
    sift = "sift"
    akaze = "akaze"


def _help(name: str) -> str:
    field = TauluConfig.model_fields[name]
    default = "" if field.default is None else f" [default: {field.default}]"
    return escape(f"{field.description}{default}")


def _opt(name: str, *flags: str, panel: str | None = PARAMS) -> Any:
    return typer.Option(*flags, help=_help(name), rich_help_panel=panel)


def _setup_logging(verbose: bool):
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _fail(message: str) -> typer.Exit:
    typer.echo(f"taulu: {message}", err=True)
    return typer.Exit(1)


def _one_or_split(values: list[Path], flag: str) -> str | Split[str]:
    match values:
        case [single]:
            return str(single)
        case [left, right]:
            return Split(str(left), str(right))
        case _:
            raise _fail(f"{flag} takes one or two values")


class DefaultSegmentGroup(TyperGroup):
    """Runs `segment` when the first argument is not a command name."""

    # ctx is typer's private vendored click Context, so it is typed as Any
    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if args and args[0] not in self.commands and args[0] not in ("--help", "-h"):
            args = ["segment", *args]
        return super().parse_args(ctx, args)


app = typer.Typer(
    cls=DefaultSegmentGroup,
    add_completion=False,
    no_args_is_help=True,
    help="Segment tables from images. `taulu <image>` is short for `taulu segment <image>`.",
)


@app.command()
def segment(
    image: Annotated[Path, typer.Argument(help="Table image to segment.")],
    config: Annotated[
        list[Path] | None,
        typer.Option(
            "-c", "--config", help="TOML config file. Repeat to merge, later wins."
        ),
    ] = None,
    template: Annotated[
        list[Path] | None,
        typer.Option(
            "-t",
            "--template",
            help="Header template image. Give it twice (left, right) for split tables.",
        ),
    ] = None,
    annotation: Annotated[
        list[Path] | None,
        typer.Option(
            "-a",
            "--annotation",
            help="Header annotation JSON. Default: next to the template.",
        ),
    ] = None,
    model: Annotated[
        Path | None, _opt("intersection_model", "--model", panel=None)
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Write JSON here instead of stdout."),
    ] = None,
    indent: Annotated[int | None, typer.Option(help="Indent the JSON output.")] = None,
    verbose: Annotated[
        bool, typer.Option("-v", "--verbose", help="Log progress to stderr.")
    ] = False,
    binarization_sensitivity: Annotated[
        float | None, _opt("binarization_sensitivity")
    ] = None,
    search_radius: Annotated[int | None, _opt("search_radius")] = None,
    line_thickness: Annotated[int | None, _opt("line_thickness")] = None,
    line_gap_fill: Annotated[int | None, _opt("line_gap_fill")] = None,
    intersection_kernel_size: Annotated[
        int | None, _opt("intersection_kernel_size")
    ] = None,
    detection_scale: Annotated[float | None, _opt("detection_scale")] = None,
    detection_threshold: Annotated[float | None, _opt("detection_threshold")] = None,
    pathfinding_threshold: Annotated[
        float | None, _opt("pathfinding_threshold")
    ] = None,
    position_weight: Annotated[float | None, _opt("position_weight")] = None,
    min_rows: Annotated[int | None, _opt("min_rows")] = None,
    row_height_factor: Annotated[float | None, _opt("row_height_factor")] = None,
    auto_row_heights: Annotated[bool, _opt("auto_row_heights")] = False,
    smooth: Annotated[bool, _opt("smooth")] = False,
    growing_resets: Annotated[int | None, _opt("growing_resets")] = None,
    feature_detector: Annotated[Detector | None, _opt("feature_detector")] = None,
    matching_scale: Annotated[float | None, _opt("matching_scale")] = None,
):
    """Segment a table image into cells and output the grid as JSON."""
    _setup_logging(verbose)
    args = locals()
    # bool flags only switch features on, so False means "not given"
    overrides: dict[str, Any] = {
        name: args[name] for name in CLI_FIELDS if args[name] not in (None, False)
    }
    if template:
        overrides["template_path"] = _one_or_split(template, "--template")
    if annotation:
        overrides["annotation_path"] = _one_or_split(annotation, "--annotation")
    if model:
        overrides["intersection_model"] = str(model)

    # imported here so `taulu --help` does not load OpenCV and the Rust core
    from .error import TauluException
    from .taulu import Taulu

    try:
        base = dict(TauluConfig.from_toml(*config)) if config else {}
        merged = base | overrides
        if "template_path" not in merged:
            raise _fail("give a header template with -t or a config with -c")
        taulu = Taulu.from_config(TauluConfig(**merged))
        table = taulu.segment_table(image)
    except TauluException as e:
        raise _fail(e.message) from e
    except (ValidationError, ImportError, OSError) as e:
        raise _fail(str(e)) from e

    result = {
        "image": str(image),
        "rows": table.rows,
        "cols": table.cols,
        "right_offset": table.right_offset,
        "points": table.points,
    }
    text = json.dumps(result, indent=indent)
    if output:
        output.write_text(text + "\n")
    else:
        typer.echo(text)


@app.command()
def train(
    images: Annotated[
        list[Path],
        typer.Argument(help="Training images. Each needs a grid JSON (see --labels)."),
    ],
    output: Annotated[
        Path, typer.Option("-o", "--output", help="Where to save the best model.")
    ] = Path("intersection_model.pth"),
    labels: Annotated[
        Path | None,
        typer.Option(
            help="Directory with <image stem>.json grids. Default: next to each image."
        ),
    ] = None,
    epochs: Annotated[int, typer.Option(help="Passes over the training data.")] = 5,
    learning_rate: Annotated[float, typer.Option(help="Adam learning rate.")] = 1e-3,
    batch_size: Annotated[int, typer.Option(help="Patches per training step.")] = 32,
    val_fraction: Annotated[
        float, typer.Option(help="Part of the samples kept for validation.")
    ] = 0.2,
    patch_size: Annotated[
        int, typer.Option(help="Side of the square patch around each sample.")
    ] = 128,
    augment: Annotated[
        bool, typer.Option(help="Randomly rotate patches by multiples of 90 degrees.")
    ] = False,
    device: Annotated[
        str | None, typer.Option(help="Torch device. Default: cuda if available.")
    ] = None,
    verbose: Annotated[
        bool, typer.Option("-v", "--verbose", help="Log progress to stderr.")
    ] = True,
):
    """
    Train an intersection model on images with known grids.

    A grid JSON is what `taulu <image>` or `SegmentedTable.save` writes. Check
    and correct those grids before you train on them.
    """
    _setup_logging(verbose)
    label_paths = [
        (labels / image.name).with_suffix(".json")
        if labels
        else image.with_suffix(".json")
        for image in images
    ]
    missing = [str(p) for p in [*images, *label_paths] if not p.exists()]
    if missing:
        raise _fail("missing files: " + ", ".join(missing))

    try:
        from .nn import train_model
    except ImportError as e:
        raise _fail(str(e)) from e
    from .grid import SegmentedTable

    grids = [SegmentedTable.from_saved(p).points for p in label_paths]
    train_model(
        images,
        grids,
        save_path=output,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        val_fraction=val_fraction,
        patch_size=patch_size,
        augment=augment,
        device=device,
    )


@app.command()
def annotate(
    image: Annotated[Path, typer.Argument(help="Table image with a clear header.")],
    output: Annotated[
        list[Path],
        typer.Option(
            "-o",
            "--output",
            help="Header image to write (.json goes next to it). Give it twice (left, right) for split tables.",
        ),
    ],
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Open the annotator in the browser."),
    ] = True,
    port: Annotated[
        int, typer.Option(help="Port on 127.0.0.1, 0 picks a free one.")
    ] = 0,
):
    """
    Annotate the table header(s) in a web page.

    Crop the header, accept or draw its rules, and save.
    Running it again on the same output opens the saved annotation.
    """
    from .error import TauluException
    from .taulu import Taulu

    target = _one_or_split(output, "--output")
    try:
        result = Taulu.annotate(
            image, target, backend="browser", open_browser=open_browser, port=port
        )
    except TauluException as e:
        raise _fail(e.message) from e
    if result is None:
        raise _fail("cancelled, nothing saved")


@app.command()
def tune(
    images: Annotated[
        list[Path] | None,
        typer.Argument(help="Table images to start with; add more in the page."),
    ] = None,
    config: Annotated[
        list[Path] | None,
        typer.Option(
            "-c", "--config", help="TOML config to start from. Repeat to merge."
        ),
    ] = None,
    template: Annotated[
        list[Path] | None,
        typer.Option(
            "-t",
            "--template",
            help="Header template image. Give it twice (left, right) for split tables.",
        ),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("-o", "--output", help="Where Save writes the tuned TOML."),
    ] = Path("taulu.toml"),
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Open the tuner in the browser."),
    ] = True,
    port: Annotated[
        int, typer.Option(help="Port on 127.0.0.1, 0 picks a free one.")
    ] = 0,
):
    """
    Tune the detection parameters in a web page.

    Move the sliders and see the segmentation of one image or a 3x3 grid
    update. Save writes the parameters as TOML; Done ends the session.
    """
    from .error import TauluException
    from .taulu import Taulu

    try:
        base = TauluConfig.from_toml(*config) if config else None
        result = Taulu.tune(
            [str(i) for i in images or []],
            base,
            template_path=_one_or_split(template, "--template") if template else None,
            output=output,
            backend="browser",
            open_browser=open_browser,
            port=port,
        )
    except TauluException as e:
        raise _fail(e.message) from e
    except (OSError, ValidationError) as e:
        raise _fail(str(e)) from e
    if result is None:
        raise _fail("nothing saved")
    typer.echo(f"saved {output}")


def main(argv: list[str] | None = None):
    """Entry point for the `taulu` command."""
    app(args=argv, prog_name="taulu")


if __name__ == "__main__":
    main()
