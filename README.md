<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./data/banner-dark.svg">
    <img alt="palette" src="./data/banner.svg" width="400">
  </picture>
  <br>
  <i>Segmentation of tables from images</i>
  <br>
  <br>
  <a href="https://pypi.org/project/taulu/">
    <img src="https://img.shields.io/pypi/v/taulu" alt="PyPi version of taulu" />
  </a>
  <img alt="GitHub Actions Workflow Status" src="https://img.shields.io/github/actions/workflow/status/ghentcdh/taulu/maturin.yml">
  <a href="https://github.com/ghentcdh/taulu/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/ghentcdh/taulu" alt="License" />
  </a>
  <a href="https://ghentcdh.github.io/taulu">
    <img src="https://img.shields.io/badge/docs-pdoc-blue" alt="Documentation" />
  </a>
  <br>
  <a href="https://colab.research.google.com/github/ghentcdh/taulu/blob/main/examples/demo.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open demo in Colab" />
  </a>
  <a href="https://doi.org/10.5281/zenodo.20311441">
    <img src="https://zenodo.org/badge/959982828.svg" alt="DOI">
  </a>
</p>

<p align="center">
  <img src="./data/trailer.gif" alt="Taulu demo" width="700"/>
</p>

<p align="center">
  <a href="https://ghentcdh.github.io/taulu">Documentation</a>
  ·
  <a href="./CHANGELOG.md">Changelog</a>
  ·
  <a href="./examples">Examples</a>
  ·
  <a href="https://colab.research.google.com/github/ghentcdh/taulu/blob/main/examples/demo.ipynb">Colab demo</a>
</p>

> [!WARNING]
> **v3.0** renamed several classes and parameters. See the [migration guide](./CHANGELOG.md#300---2026-03-25) and run `uv run -m taulu.migrate config.toml --inplace` to upgrade TOML configs.

## Features

- **Rust core** (PyO3) for grid growing, A\* pathfinding, row detection
- **Two-page tables** via `Split` — different headers and parameters per side
- **Auto row heights** detected from cross-correlation peaks
- **TOML config** with JSON Schema for editor autocomplete
- **Header annotator** in the browser or as a notebook widget, with suggested lines and live checks
- **Parameter tuner** with sliders and a live segmentation preview of one image or a 3×3 grid
- **Notebook cell viewer** for inspecting the result
- **OpenCV debug view** for live parameter tuning

## Data Requirements

Images of tables with **clearly visible rules** (cell borders).

For the automated workflow, tables should include a recognizable header — used to locate the first cell and infer column widths.

Tables should be roughly axis-aligned. Minor warping is fine.

## Installation

```bash
pip install taulu
# or
uv add taulu
```

For the notebook tools (the annotator widget and `show_cells`), install the `notebook` extra: `pip install taulu[notebook]`.

## Command line

```bash
taulu annotate table.png -o header.png        # annotate the header in the browser
taulu tune page_*.png -t header.png           # tune parameters, Save writes taulu.toml
taulu table.png -c taulu.toml > grid.json
taulu table.png -t header.png > grid.json
taulu table.png -t header_left.png -t header_right.png --search-radius 80
taulu table.png -c table.toml -o grid.json
```

The output is JSON with `rows`, `cols`, `right_offset` and the grid `points`. Options on the command line override the TOML config. Run `taulu --help` for all options.

## Learned intersection detection

Taulu can replace its hand-made intersection filter with a small CNN that you train on your own tables. Install the `nn` extra (`pip install taulu[nn]`; install torch first if you need a specific CUDA or CPU build).

```bash
# 1. segment some images and correct the grids (table_01.json, ...)
taulu table_01.png -c table.toml -o table_01.json
# 2. train on the images with their grid JSON next to them
taulu train table_01.png table_02.png -o model.pth
# 3. segment with the model
taulu table_03.png -c table.toml --model model.pth
```

In a TOML config, set `intersection_model = "model.pth"`.

## Quickstart

```python
from taulu import Taulu

Taulu.annotate("table.png", "header.png")          # one-time, opens the annotator
taulu = Taulu("header.png")
grid = taulu.segment_table("table.png")
grid.show_cells("table.png")                        # click cells to inspect
```

For two-page (split) tables, see [`examples/example.py`](./examples/example.py).

## Workflow

`Taulu` orchestrates these components:

| Class             | Role                                                               |
| ----------------- | ------------------------------------------------------------------ |
| `TemplateMatcher` | Locate the header in the image (ORB / SIFT / AKAZE)                |
| `TableTemplate`   | Header annotation: column rules + expected cell sizes              |
| `TableDetector`   | Find rule intersections (binarization → morphology → cross-kernel) |
| `SegmentedTable`  | Output grid: cell lookups, cropping, persistence                   |

## Annotating the header

`taulu annotate table.png -o header.png` (or `Taulu.annotate(...)`) opens the annotator in your browser. In a Jupyter notebook, `Taulu.annotate(...)` shows it as a widget.

1. **Crop**: drag a rectangle around the header, then press Enter.
2. **Lines**: Taulu suggests the rules it finds (dashed). Press `A` to accept all of them, click one to accept it, drag to draw a missing line, select a line and press Delete to remove it. You need every vertical rule that continues into the table body, plus the top and bottom rule of the header. The panel warns about missing or doubtful lines.
3. **Save**: writes `header.png` and `header.json`.

For a two-page table, give two outputs (`-o header_left.png -o header_right.png`, or a `Split` in Python) to annotate both headers in one session. Running the annotator again on the same output opens the saved annotation.

![Header annotator](./data/annotator.jpg)

## Tuning the parameters

`taulu tune page_01.png page_02.png -t header.png` (or `Taulu.tune(images, template_path=...)`) opens the tuner. Start from an existing config with `-c config.toml`. In a notebook, `Taulu.tune(...)` shows it as a widget.

- **Images**: pass a few typical pages, or drop them on the page. **Single** shows one image; **Grid 3×3** shows up to nine, to check that the parameters work for all of them.
- **Parameters**: the top of the panel has the parameters that matter most (intersection detection, rows, grid, speed); the rest is under **More parameters**. Each slider re-segments the visible images when you release it, and old grids stay dimmed until the new ones arrive. Hover a parameter name to see when to raise or lower it, and use ↺ to go back to the loaded value. For two-page tables, **L/R** gives a parameter a value per side.
- **Tune intersection detection first**: switch the grid off and look at the **Binary** layer (the rules should be white, continuous lines; it shows the image after gap filling) and the **Intersections** layer (a dot where two rules cross, and little else). These depend on `binarization_sensitivity`, `line_gap_fill`, `line_thickness` and `intersection_kernel_size`.
- **Row heights**: *fixed* uses `row_height_factor` times the header height; *auto* measures every row from the rules.
- **Smoothing** is one slider from 0 (off) to 1 (straight rows and columns). It sets `smooth`, `smooth_strength` and `smooth_iterations`.
- **Save** writes the config as TOML to `-o` (default `taulu.toml`), with only the values that differ from the defaults. **TOML** shows it. **Done** ends the session.

Header alignment is cached per image, so a parameter change only re-runs the detection. For large images the tuner starts with a lower `detection_scale` (long side about 2000 px), which makes detection many times faster (e.g. 5 s to 0.5 s for a 6585 px scan); raise it if corners get imprecise. A lower `matching_scale` makes the alignment faster, but in the tuner a change re-aligns every image once.

## Parameters

Most-tuned `Taulu(...)` parameters:

| Parameter                                    | Purpose                                                                                    |
| -------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `template_path`                              | Header image (`.png` + `.json` annotation). Pass `Split(...)` for two-page tables.         |
| `intersection_kernel_size`, `line_thickness` | Shape the cross-kernel to match real corner geometry after morphology.                     |
| `line_gap_fill`                              | Dilation size — bridges broken rules. Affects optimal `line_thickness`.                    |
| `search_radius`                              | Search window around predicted corner. Larger = more warp tolerance, more false positives. |
| `binarization_sensitivity`                   | Sauvola threshold. Higher = more aggressive noise removal.                                 |
| `row_height_factor`                          | Row height as fraction of header height. Float or list.                                    |
| `auto_row_heights`                           | Detect per-row heights from cross-correlation peaks.                                       |

Cross-kernel shape vs. search region:

<p align="center">
  <img src="./data/kernel.svg" alt="kernel diagram" width="200"/>
  &nbsp;&nbsp;&nbsp;
  <img src="./data/search.svg" alt="search region" width="200"/>
</p>

> [!TIP]
> Run with `debug_view=True` to see binarization, morphology, and search regions live — easiest way to tune.

Full parameter docs: [`Taulu` reference](https://ghentcdh.github.io/taulu/taulu.html#Taulu).

## `SegmentedTable` methods

| Method                      | Purpose                                          |
| --------------------------- | ------------------------------------------------ |
| `save` / `from_saved`       | Persist grid to/from JSON                        |
| `cell((x, y))`              | Pixel → `(row, col)`                             |
| `cell_polygon((r, c))`      | Cell → 4-corner polygon                          |
| `region(start, end)`        | Bounding polygon over a cell range               |
| `crop_cell` / `crop_region` | Perspective-correct crop                         |
| `highlight_all_cells`       | Render all cell outlines                         |
| `show_cells`                | Interactive click-to-inspect (OpenCV / notebook) |

## Configuration via TOML

```toml
"$schema" = "./taulu-config.schema.json"
template_path = "header.png"
binarization_sensitivity = 0.05
intersection_kernel_size = 41

[search_radius]                   # per-side override (split tables)
left = 60
right = 80
```

```python
from taulu import Taulu, TauluConfig
taulu = Taulu.from_config(TauluConfig.from_toml("config.toml"))
```

Generate the schema for editor autocomplete:

```bash
uv run -m taulu.schema > taulu-config.schema.json
```

## Citation

```bibtex
@software{taulu,
  author  = {Peeters, Miel and {GhentCDH}},
  title   = {taulu: segmentation of tables from images},
  url     = {https://github.com/ghentcdh/taulu},
  version = {3.0.0},
  year    = {2026}
}
```

See [`CITATION.cff`](./CITATION.cff).

---

<div align="center">

Development by <a href="https://www.ghentcdh.ugent.be/">Ghent Centre for Digital Humanities — Ghent University</a>.<br>
Funded by the <a href="https://www.ghentcdh.ugent.be/projects">GhentCDH research projects</a>, within the <a href="https://clariahvl.hypotheses.org/">CLARIAH-VL</a> consortium.

<br>
<img width="400" alt="clariah VL logo" src="https://github.com/user-attachments/assets/d5b614b5-2521-4ce4-a08f-0a8a5b684649"/>
<br>
<img src="https://www.ghentcdh.ugent.be/ghentcdh_logo_blue_text_transparent_bg_landscape.svg" alt="GhentCDH Logo" width="400">
</div>
