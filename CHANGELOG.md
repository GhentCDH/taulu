## [unreleased]

### 💥 Breaking Changes

#### New header annotator

`Taulu.annotate` now opens a web annotator: in the browser from a script or
with `taulu annotate`, and as an anywidget widget in a notebook (install
`taulu[notebook]`). It suggests the header rules, warns about missing or
doubtful lines, and annotates both headers of a split table in one session
(pass a `Split` of output paths).

The OpenCV window and the matplotlib notebook annotator are removed:

| Removed                                   | Use instead                                    |
| ----------------------------------------- | ---------------------------------------------- |
| `TableTemplate.annotate_image(img, crop)` | `Taulu.annotate(img, "header.png")`            |
| `TableTemplate.annotate_image_notebook`   | `Taulu.annotate(...)` in a notebook (widget)   |
| `AnnotationSession` (`.result`, `.save`)  | the widget's `.done` / `.result`; Save writes the files |
| `backend="gui"`                           | `backend="browser"` (`"gui"` still works)      |

The file format is the same (`header.png` + `header.json`). New annotations
also store `"source": {"image", "crop"}`, so they can be opened again for
editing; older files load as before.

#### `detection_scale` now scales the whole detection

`detection_scale` used to shrink the image only for growing the grid, after
binarization and intersection matching ran at full size, so it saved little
time. Now those steps run on the scaled image too, and the pixel sizes
(`line_thickness`, `line_gap_fill`, `intersection_kernel_size`, the Sauvola
window, `search_radius`, row heights) are scaled along; you still give them
in full-size pixels. On large scans this is many times faster. Configs that
already set `detection_scale` below 1 give slightly different grids.
`TableDetector.stages()` and `apply()` return images at detection scale.

#### Quadratic smoothing removed

`smooth_degree` is removed from `Taulu`, `TauluConfig` and
`TableDetector.find_table_points`; smoothing always fits straight lines.
Degree 2 crashed in the main grower anyway. Config files that still set
`smooth_degree` load as before (the key is ignored).

### 🚀 Features

- **Parameter tuner**: `taulu tune` / `Taulu.tune` opens a web UI (browser or
  notebook widget) with sliders for the detection parameters and a live
  segmentation preview of one image or a 3×3 grid. It shows the binary and
  intersection images, supports per-side values for split tables, and saves
  the result as TOML.
- `TauluConfig.to_toml()` writes a config that `from_toml` reads back.
- `Taulu.align()` and `segment_table(alignment=...)` reuse the header
  alignment of an image across segmentations.
- `TableDetector.stages()` returns the intermediate images of the detector.

## [3.0.0] - 2026-03-25

### 💥 Breaking Changes

Classes and constructor/config parameters were renamed to be more intuitive.
Update any existing code and TOML config files. A migration tool ships in
this release; see the migration guide below.

#### Class renames

| Old              | New               |
| ---------------- | ----------------- |
| `GridDetector`   | `TableDetector`   |
| `TableGrid`      | `SegmentedTable`  |
| `HeaderAligner`  | `TemplateMatcher` |
| `HeaderTemplate` | `TableTemplate`   |
| `MatchMethod`    | `FeatureDetector` |

The corresponding modules were renamed too: `header_aligner` →
`template_matcher`, `header_template` → `table_template`.

#### Parameter renames

Applies to `Taulu(...)`, `TauluConfig`, and TOML config files.

| Old                    | New                        |
| ---------------------- | -------------------------- |
| `header_image_path`    | `template_path`            |
| `header_anno_path`     | `annotation_path`          |
| `cell_height_factor`   | `row_height_factor`        |
| `sauvola_k`            | `binarization_sensitivity` |
| `search_region`        | `search_radius`            |
| `distance_penalty`     | `position_weight`          |
| `cross_width`          | `line_thickness`           |
| `morph_size`           | `line_gap_fill`            |
| `kernel_size`          | `intersection_kernel_size` |
| `processing_scale`     | `detection_scale`          |
| `skip_astar_threshold` | `pathfinding_threshold`    |
| `grow_threshold`       | `detection_threshold`      |
| `look_distance`        | `extrapolation_distance`   |
| `smooth_grid`          | `smooth`                   |
| `cuts`                 | `growing_resets`           |
| `cut_fraction`         | `reset_fraction`           |
| `match_method`         | `feature_detector`         |
| `alignment_scale`      | `matching_scale`           |

### 📖 Migration Guide

**1. Update imports.** Replace old class names with new ones.

```python
# before
from taulu import GridDetector, TableGrid, HeaderAligner, HeaderTemplate, MatchMethod

# after
from taulu import TableDetector, SegmentedTable, TemplateMatcher, TableTemplate, FeatureDetector
```

**2. Update `Taulu(...)` keyword arguments.** Apply the parameter rename
table above. Example:

```python
# before
taulu = Taulu(
    header_image_path="header.png",
    sauvola_k=0.04,
    search_region=60,
    cross_width=10,
    kernel_size=41,
    grow_threshold=0.3,
    smooth_grid=True,
    match_method="akaze",
)

# after
taulu = Taulu(
    template_path="header.png",
    binarization_sensitivity=0.04,
    search_radius=60,
    line_thickness=10,
    intersection_kernel_size=41,
    detection_threshold=0.3,
    smooth=True,
    feature_detector="akaze",
)
```

**3. Migrate TOML config files** with the bundled tool. Both top-level
keys and `[split]` section headers are renamed.

```bash
# preview to stdout
uv run -m taulu.migrate config.toml

# rewrite in place (creates config.toml.bak)
uv run -m taulu.migrate config.toml --inplace
```

For split configs, section headers are also rewritten (e.g. `[search_region]`
→ `[search_radius]`).

**4. Regenerate the JSON schema** if you reference it from your TOML files:

```bash
uv run -m taulu.schema > taulu-config.schema.json
```

### 🚀 Features

- Config as a pydantic model
- Automatic row height detection with cross correlation peak detection

### 🚜 Refactor

- Rename classes and parameters to be more intuitive

### ⚙️ Miscellaneous Tasks

- Add `taulu.migrate` CLI for upgrading TOML configs
- Update README and demo notebook to new names

## [2.5.0] - 2026-03-23

### 🚀 Features

- WIP notebook compatible debug viewer
- Demo notebook

### 🐛 Bug Fixes

- Remove absolute machine-specific paths
- Show annotation widget after cropping in notebooks
- Notebook Google Colab
- Type hinting issues

### 📚 Documentation

- Update documentation for v2.5.0

### 🔨 Build

- Pillow >=12.1.1 to fix security issue (CVE-2026-25990)
- Tornado transient dep >=6.5.5 for security (CVE-2026-31958)
- Update rerun version for lz4_flex security issue
- Fonttools>=4.60.2 for CVE-2026-31958
- Add CI for ruff and ty checking

### ⚙️ Miscellaneous Tasks

- Add CODEOWNERS
- Add prek.toml for pre-commit checks

## [2.4.0] - 2026-03-12

### 🚀 Features

- TauluConfig; data class that can be loaded from TOML, with TOML schema
- Default 'akaze' matcher (faster!)
- TableIndexer.highlight_all_cells accepts paths too

### 🐛 Bug Fixes

- DeepConvNet.load type hint

## [2.3.1] - 2026-03-11

### 🚀 Features

- Right_offset is a property of TableGrid
- Add sift matcher and fix ty warnings
- Fix some ty warnings & errors
- Cell cropping with individual margins
- Reduce unnecessary logs
- Disable cutting by default
- Add parallelogram-based grid extrapolation
- Add rerun debug visualization for parallelogram extrapolation
- Enumerate all L-shapes in parallelogram extrapolation
- Prefer regression over parallelogram, use parallelogram as fallback
- Iterative grid smoothing with configurable strength and passes
- Expose smooth_grid parameters from Taulu class
- Change grid smoothing defaults
- Wip notebook annotation
- Ipynb
- First working implementation of notebook functionality
- Prep for notebook view of clickable cell viewer
- Add AKAZE matcher for header alignment
- Add alignment_scale parameter for independent header alignment downscaling

### 🐛 Bug Fixes

- Use correct slope count in region_aware_fit running average
- Align gaussian weights to approx point near image edges
- Preserve seed row corners during cut phase
- Prevent self-inclusion in neighbour lookups via saturating_sub
- Use || instead of && for insufficient-points early return
- Guard against zero derivative in Newton's method
- Use total_cmp for EdgeCandidate ordering and reject NaN
- Prevent usize underflow in find_best_corner_match_flat for out-of-bounds points
- Reject parallelogram predictions outside image bounds
- X-y reversed
- Ty warnings and errors
- Remove wrong assertion

### 📚 Documentation

- Update Taulu documentation
- Add documentation for TableGrid methods and Rust code

### ⚡ Performance

- Shell-based iteration and sqrt weighting for parallelogram extrapolation

## [2.2.0] - 2026-01-15

### 🚀 Features

- Write hashmap and binaryheap benchmarks
- Use binaryheap based edge_queue
- Update Taulu class typing
- Deduplicate code by extracting newton's method into function
- Allow skipping astar (17x speedup)
- Pop_max_if for edge_queue
- Cutting the grid a couple of times
- Separate log functions to their own impl
- Implement grid cutting for less greedy results
- Update python-side to reflect new cutting mechanism

### 🐛 Bug Fixes

- Make example up to date
- Update Taulu class typing

### 📚 Documentation

- Update Rust documentation

### ⚙️ Miscellaneous Tasks

- Increase minimum python version
- Version bump

## [2.1.0] - 2026-01-12

### 🚀 Features

- Use full top row of template as initiation, not just top left!

### 🔨 Build

- Future-proof action (maturin upload is deprecated)
- Generate release notes

### ⚙️ Miscellaneous Tasks

- Version update

## [2.0.7] - 2026-01-12

### 🐛 Bug Fixes

- Allow joining two tables with different row counts

### 📚 Documentation

- Standardize credits section

### 🔨 Build

- Enable build cache for version pushes
- Use macos15, dont use macos13 in build action
- Don't use macos15

### ⚙️ Miscellaneous Tasks

- Update documentation
- Update docs workflow
- Add LICENSE
- Version update

## [2.0.6] - 2025-11-17

### 🐛 Bug Fixes

- Don't modify search region each time...

## [2.0.5] - 2025-11-17

### 🚀 Features

- _(torch)_ Randomly distributed negative line points
- _(torch)_ Density based point sampling

### ⚙️ Miscellaneous Tasks

- Version updates

## [2.0.4] - 2025-11-14

### 🚀 Features

- Grid smoothing is optional

## [2.0.3] - 2025-11-13

### 🚀 Features

- Version bump

## [2.0.2] - 2025-11-13

### 🐛 Bug Fixes

- Daulu model convolutions use padding

## [2.0.1] - 2025-11-13

### 🚀 Features

- Improve table growing speed 5%
- Remove unnecessary method
- Limit python version for build times
- Remove debug logging from torch/run.py

## [2.0.0] - 2025-10-17

### 🚀 Features

- Allow passing externally filtered image
- Gpu enabled DeepConvNet for kernel filtering
- Export gpu functionality when feature is enabled
- Apply kernel can take opencv image
- Convert heatmap to integer array
- Better gpu feature export
- Rename gpu opt dependency to torch

### 🐛 Bug Fixes

- Pillow import as PIL
- Actually export gpu modules when available
- Allow loading gpu model on cpu and vice versa
- Log.debug instead of printing kernel tile progress

### 📚 Documentation

- Update documentation link
- Add python docstrings for torch feature
- New html docs

### ⚙️ Miscellaneous Tasks

- Format + version update

## [1.2.0] - 2025-10-13

### 🚀 Features

- Allow splitted parameters in Taulu init

### 📚 Documentation

- Update documentation

### ⚙️ Miscellaneous Tasks

- Version v1.2.0

## [1.1.0] - 2025-09-29

### 🚀 Features

- Add rerun dependency for visualization
- Threshold before template matching by default
- Less aggressive astar cost function
- Check signals periodically
- Better rerun paths and fixed radii
- Rerun should connect to external grpc instance
- Extrapolation with local tabular direction

### 🐛 Bug Fixes

- Saturating sub for adding Step to Coord
- Allow for grow_threshold to be zero

### 🚜 Refactor

- Tiny change

### 🔨 Build

- Rerun as optional debug dependency through debug-tools feature
- Uv.lock update

### ⚙️ Miscellaneous Tasks

- Docs pages workflow
- Version v1.1.0

## [1.0.1] - 2025-09-23

### 🐛 Bug Fixes

- Documentation output in docs/
- Smoothing shouldn't introduce None's

### 📚 Documentation

- Favicon

### ⚙️ Miscellaneous Tasks

- Update README

## [1.0.0] - 2025-09-22

### 🚀 Features

- Implement all directions for astar
- Table annealing post processing step
- Initial implementation
- Clean up TableGrower implementation
- _(table_grower)_ Internalize loop in rust for performance
- _(table_grower)_ Parallellize
- If visual, show grown points
- Regression based table completion
- Take informed step guesses based on neighbours
- Split up table_grower module and cleanup some
- Grid smoothing based on local regression

### 🐛 Bug Fixes

- _(aligner)_ Correctly rescale homography
- Fix clippy warnings

### 📚 Documentation

- Pdoc documentation generation

### ⚙️ Miscellaneous Tasks

- Version 1.0.0

## [0.8.2] - 2025-09-12

### 🐛 Bug Fixes

- Don't show images when A\* fails

## [0.8.1] - 2025-09-12

### 🚀 Features

- Implement Taulu class with high level functionality

### 🐛 Bug Fixes

- Dont save header with annotation lines

### ⚙️ Miscellaneous Tasks

- Update README and example.py
- Documentation of Taulu class
- Version 0.8.1

## [0.8.0] - 2025-09-10

### 🚀 Features

- Remove unnecessary rust function & python binding
- Add logging decorator and test config
- Refactor grid point detector
- Add logging to aligner and template
- Use A\* for growing column lines too

### ⚙️ Miscellaneous Tasks

- Add gif of segmentation
- Update README

## [0.7.5] - 2025-06-04

### 🚀 Features

- Utility functions for table indexer class

## [0.7.4] - 2025-05-28

### 🚀 Features

- Allow perpendicular movement in astar

### 🔨 Build

- Automatic release on github

## [0.7.3] - 2025-05-28

### 🚀 Features

- Template.cell_heights() for variable cell heights

### ⚙️ Miscellaneous Tasks

- Update README
- Update README
- Update README
- Add CITATION.cff file

## [0.7.2] - 2025-05-26

### 🚀 Features

- Allow variable row heights

## [0.7.1] - 2025-05-26

### 🚀 Features

- Draw astar paths on visual=True

## [0.7.0] - 2025-05-26

### 🚀 Features

- Implement astar based grid detection
- Implement astar as a rust python extension module
- Use \_core extension module in grid
- Tests only run if files exist
- Add simple benchmark for profiling rust
- Improve build actions

### 🐛 Bug Fixes

- Benchmark calls existing function
- Remove perf_counters from grid.py and fix profile-astar script

### 🔨 Build

- Remove old workflow
- Generate import lib for windows dist

### ⚙️ Miscellaneous Tasks

- Version 0.7.0

## [0.6.9] - 2025-05-21

### 🚀 Features

- GridDetector distance_penalty parameter

### ⚙️ Miscellaneous Tasks

- Version v0.6.9

## [0.6.8] - 2025-05-21

### 🚀 Features

- Sauvola thresholding for header alignment

### ⚙️ Miscellaneous Tasks

- Version v0.6.8

## [0.6.7] - 2025-05-16

### 🚀 Features

- Better tree search

### ⚙️ Miscellaneous Tasks

- Version v0.6.7

## [0.6.6] - 2025-05-13

### 🐛 Bug Fixes

- Out of bounds find_nearest call

### ⚙️ Miscellaneous Tasks

- Version v0.6.6

## [0.6.5] - 2025-05-13

### 🐛 Bug Fixes

- Tree growing algorithm out of bounds error
- Remove 'WHAT' print

### ⚙️ Miscellaneous Tasks

- Version v0.6.5

## [0.6.4] - 2025-05-08

### 🚀 Features

- Tree based search algorithm

### 🐛 Bug Fixes

- Set guassian penalty to default
- Spelling
- Remove print tree statement

### ⚙️ Miscellaneous Tasks

- V0.6.4
- Documentation fixes
- Version v0.6.4

## [0.6.3] - 2025-04-30

### ⚙️ Miscellaneous Tasks

- Add publish step to action

## [0.6.2] - 2025-04-30

### 🐛 Bug Fixes

- _(tablegrid)_ Get actual points from saved json

### ⚙️ Miscellaneous Tasks

- Version v0.6.2

## [0.6.1] - 2025-04-29

### 🚀 Features

- Allow removing annotated lines
- Header cropping based on annotation
- TableGrid save and from_saved methods

### 🐛 Bug Fixes

- Crop first, then annotate

### ⚙️ Miscellaneous Tasks

- Version v0.6.1

## [0.6.0] - 2025-04-24

### 🚀 Features

- More general region cropping

## [0.5.0] - 2025-04-22

### 🚀 Features

- Repr implementation for Split
- Join two tablecrosses & rename to grid

### ⚙️ Miscellaneous Tasks

- Version v0.5.0

## [0.4.0] - 2025-04-18

### 🚀 Features

- Add_top_row function

### ⚙️ Miscellaneous Tasks

- Version 0.4.0

## [0.3.0] - 2025-04-18

### 🐛 Bug Fixes

- Remove exit(1) from region test

### 🔨 Build

- Only on v\* tags

### ⚙️ Miscellaneous Tasks

- Version 0.3.0

## [0.2.0] - 2025-04-16

### 🚀 Features

- Improve the PageCropper class for production
- Update HeaderAligner for production
- More generic typing hints for aligner
- Update HeaderTemplate for production
- Changes :)
- Document CornerFilter for production
- Update CornerFilter for production
- Change magic number
- More forgiving typing
- Use opencv matchTemplate function for finding table corners
- Add parameter for table cell height
- Rename tabular to taulu
- Add crop_cell functionality
- Add gaussian weighting for nearest point selection
- Remove unnecessary print statement
- Update corner filter test
- Update examples/run.bash
- Add window option for img_util.show
- Add type annotation for crop_split
- Export Split and implement call indirection on it
- Add window arguments for external control

### 🐛 Bug Fixes

- _(cornerfiler)_ Fix offset & out of bounds error
- Examples is not a workspace member
- Text_presence score update for sauvola

### 🎨 Styling

- Format code with black

### 🧪 Testing

- Add example image for tests
- Add tests and a 'visual' mark for interaction
- Add tests for HeaderAligner
- Update tests
- Add dummy header template file
- Add test for CornerFilter
- Visualize detected table points

### ⚙️ Miscellaneous Tasks

- Add justfile for convenience
- Justfile paramters for testing
- Add README
- Update README
- Update README
- Update README
- _(README)_ Add kernel visualization
- Update README
- Update README
- Update README
- Update README
- Update README
- Update README
- Update README
- Add example images
- README: move examples up
- Update README diagram
- Version 0.2.0
