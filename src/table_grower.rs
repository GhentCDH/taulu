use std::convert::Into;
use std::ops::{Index, Neg};

use numpy::PyReadonlyArray2;
use pathfinding::prelude::astar;
use pyo3::PyResult;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::edge_queue::EdgeQueue;
#[cfg(feature = "debug-tools")]
use crate::geom_util::evaluate_polynomial;
use crate::geom_util::{
    find_line_intersection, gaussian_1d, normalize, region_aware_fit,
};
use crate::traits::Xy;
use crate::point::{DIAGONAL_STEP_COST, STRAIGHT_STEP_COST};
use crate::{Coord, Image, Point, Step};

#[cfg(feature = "debug-tools")]
const RERUN_EXPECT: &str = "Should be able to log values to rerun server";

/// A table grid builder that grows from a seed point by detecting corner intersections.
///
/// This class implements an iterative algorithm that:
/// 1. Starts from a known corner point (typically from header alignment)
/// 2. Searches for adjacent corners using template matching on cross-correlation
/// 3. Grows the grid both horizontally and vertically
/// 4. Extrapolates missing corners using polynomial regression when detection fails
///
/// The algorithm adapts its confidence threshold dynamically to handle varying
/// image quality across the document.
///
/// # Algorithm Details
///
/// The growing process uses:
/// - **Cross-correlation scores** to identify high-confidence corners
/// - **Weighted search regions** with Gaussian falloff for robustness
/// - **Polynomial regression** (linear or quadratic) for extrapolation
/// - **Region-aware fitting** that considers neighboring rows/columns for consistency
///
/// # Parameters
///
/// * `table_image` - Grayscale image of the table (used for pathfinding)
/// * `cross_correlation` - Preprocessed image with high values at corner intersections
/// * `column_widths` - Expected widths of each column from the header template
/// * `row_heights` - Expected heights of rows (extends last value if needed)
/// * `start_point` - Initial corner point (x, y) to begin growing from
/// * `search_region` - Size of the square region to search for next corner (pixels)
/// * `distance_penalty` - Weight factor [0, 1] penalizing corners far from expected position
/// * `look_distance` - Number of adjacent rows/columns to consider for extrapolation
/// * `grow_threshold` - Minimum confidence [0, 1] to accept a detected corner
/// * `min_row_count` - Minimum rows required before considering table complete
#[pyclass]
#[derive(Debug)]
pub struct TableGrower {
    /// The points in the grid, indexed by (row, col)
    pub corners: Vec<Vec<Option<Point>>>,
    /// The number of columns in the grid, being columns of the table + 1
    #[pyo3(get)]
    pub columns: usize,
    /// Edge of the table grid, where new points can be grown from
    pub edge: EdgeQueue,
    /// The size of the search region to use when finding the best corner match
    pub search_region: usize,
    /// The distance penalty to use when finding the best corner match
    pub distance_penalty: f64,
    /// Cached flattened gaussian weights for the current `search_region` / `distance_penalty`.
    /// Stored row-major as a single `Vec<f32>` of length `search_region * search_region`.
    pub cached_weights: Vec<f32>,
    /// Region size corresponding to `cached_weights`
    pub cached_weights_region: usize,
    /// Distance penalty corresponding to `cached_weights`
    pub cached_weights_distance_penalty: f64,
    pub column_widths: Vec<i32>,
    pub row_heights: Vec<i32>,
    pub look_distance: usize,
    pub grow_threshold: f64,
    /// Minimum confidence [0, 1] to skip A* pathfinding and use direct corner matching.
    /// When the cross-correlation at the estimated position exceeds this threshold,
    /// A* is skipped for performance. Set to 1.0 to always use A*.
    pub skip_astar_threshold: f64,
    pub min_row_count: usize,
    /// Amount of cuts to perform
    pub cuts: usize,
    /// Fraction of the corners to remove during a cut
    pub cut_fraction: f64,
    /// Image dimensions (width, height) for bounds checking extrapolated points
    pub image_width: i32,
    pub image_height: i32,
    #[cfg(feature = "debug-tools")]
    rec: rerun::RecordingStream,
}

#[cfg(feature = "debug-tools")]
fn start_rerun() -> rerun::RecordingStream {
    rerun::RecordingStreamBuilder::new("taulu")
        .connect_grpc()
        .expect("rerun recorder should spawn")
}

// Debug visualization methods
#[cfg(feature = "debug-tools")]
impl TableGrower {
    fn log_images(&self, table_image: &Image, cross_correlation: &Image) {
        self.rec
            .log(
                "table_image",
                &rerun::Image::from_color_model_and_tensor(
                    rerun::ColorModel::L,
                    table_image.to_owned(),
                )
                .expect("should be able to create rerun image"),
            )
            .expect(RERUN_EXPECT);
        self.rec
            .log(
                "cross_correlation",
                &rerun::Image::from_color_model_and_tensor(
                    rerun::ColorModel::L,
                    cross_correlation.to_owned(),
                )
                .expect("should be able to create rerun image"),
            )
            .expect(RERUN_EXPECT);
    }

    fn log_corners(&self) {
        let points: Vec<(f32, f32)> = self
            .corners
            .iter()
            .flatten()
            .filter_map(|c| c.as_ref())
            .map(|p| (p.x() as f32, p.y() as f32))
            .collect();

        if points.is_empty() {
            return;
        }

        self.rec
            .log(
                "state/corners",
                &rerun::Points2D::new(points)
                    .with_colors([rerun::Color::from_rgb(0, 255, 0)])
                    .with_radii([4.0]),
            )
            .expect(RERUN_EXPECT);
    }

    fn log_edge(&self) {
        let points: Vec<(f32, f32)> = self
            .edge
            .iter()
            .map(|(_, p, _)| (p.x() as f32, p.y() as f32))
            .collect();

        if points.is_empty() {
            return;
        }

        let colors: Vec<rerun::Color> = self
            .edge
            .iter()
            .map(|(_, _, conf)| {
                let intensity = (conf * 255.0) as u8;
                rerun::Color::from_rgb(255, intensity, 0)
            })
            .collect();

        self.rec
            .log(
                "state/edge",
                &rerun::Points2D::new(points)
                    .with_colors(colors)
                    .with_radii([3.0]),
            )
            .expect(RERUN_EXPECT);
    }

    fn log_state(&self) {
        self.log_corners();
        self.log_edge();
    }

    fn log_astar_goals(&self, goals: &[Point], label: &str) {
        let points: Vec<(f32, f32)> = goals.iter().map(|p| (p.x() as f32, p.y() as f32)).collect();

        self.rec
            .log(
                format!("astar/goals/{label}"),
                &rerun::LineStrips2D::new([points])
                    .with_colors([rerun::Color::from_rgb(255, 255, 255)])
                    .with_radii([1.0]),
            )
            .expect(RERUN_EXPECT);
    }

    fn log_astar_path(&self, path: &[(i32, i32)], label: &str) {
        let points: Vec<(f32, f32)> = path.iter().map(|(x, y)| (*x as f32, *y as f32)).collect();

        self.rec
            .log(
                format!("astar/paths/{label}"),
                &rerun::LineStrips2D::new([points])
                    .with_colors([rerun::Color::from_rgb(0, 255, 0)])
                    .with_radii([1.0]),
            )
            .expect(RERUN_EXPECT);
    }

    fn log_regression_region_horizontal(&self, y: usize, xs: &[f32], ys: &[f32]) {
        let points: Vec<(f32, f32)> = xs.iter().zip(ys.iter()).map(|(x, y)| (*x, *y)).collect();

        self.rec
            .log(
                format!("regression/region_horizontal/{y}"),
                &rerun::Points2D::new(points)
                    .with_colors([rerun::Color::from_rgb(255, 255, 0)])
                    .with_radii([2.0]),
            )
            .expect(RERUN_EXPECT);
    }

    fn log_regression_region_vertical(&self, x: usize, xs: &[f32], ys: &[f32]) {
        let points: Vec<(f32, f32)> = xs.iter().zip(ys.iter()).map(|(x, y)| (*x, *y)).collect();

        self.rec
            .log(
                format!("regression/region_vertical/{x}"),
                &rerun::Points2D::new(points)
                    .with_colors([rerun::Color::from_rgb(0, 255, 255)])
                    .with_radii([2.0]),
            )
            .expect(RERUN_EXPECT);
    }

    /// Log an L-shaped triplet used for parallelogram extrapolation.
    /// Draws lines from the diagonal point to each arm, showing the L-shape.
    fn log_parallelogram_l_shape(
        &self,
        h_pt: Point,
        v_pt: Point,
        d_pt: Point,
        prediction: (i32, i32),
        index: usize,
    ) {
        let h = (h_pt.x() as f32, h_pt.y() as f32);
        let v = (v_pt.x() as f32, v_pt.y() as f32);
        let d = (d_pt.x() as f32, d_pt.y() as f32);
        let p = (prediction.0 as f32, prediction.1 as f32);

        // Draw L-shape: diag -> h_arm and diag -> v_arm
        self.rec
            .log(
                format!("parallelogram/l_shape/{index}"),
                &rerun::LineStrips2D::new([vec![h, d, v]])
                    .with_colors([rerun::Color::from_rgb(255, 165, 0)])
                    .with_radii([1.5]),
            )
            .expect(RERUN_EXPECT);

        // Draw the three source points
        self.rec
            .log(
                format!("parallelogram/sources/{index}"),
                &rerun::Points2D::new([h, v, d])
                    .with_colors([rerun::Color::from_rgb(255, 165, 0)])
                    .with_radii([3.0]),
            )
            .expect(RERUN_EXPECT);

        // Draw individual prediction
        self.rec
            .log(
                format!("parallelogram/predictions/{index}"),
                &rerun::Points2D::new([p])
                    .with_colors([rerun::Color::from_rgb(255, 200, 0)])
                    .with_radii([3.0]),
            )
            .expect(RERUN_EXPECT);
    }

    /// Log the final averaged parallelogram extrapolation result.
    fn log_parallelogram_result(&self, result: Point) {
        let p = (result.x() as f32, result.y() as f32);

        self.rec
            .log(
                "parallelogram/result",
                &rerun::Points2D::new([p])
                    .with_colors([rerun::Color::from_rgb(0, 255, 255)])
                    .with_radii([5.0]),
            )
            .expect(RERUN_EXPECT);
    }

    fn log_regression_lines(
        &self,
        h_coeffs: &[f32],
        v_coeffs: &[f32],
        h_points: &[Point],
        v_points: &[Point],
    ) {
        if let (Some(h_first), Some(h_last)) = (h_points.first(), h_points.last()) {
            let h_start = (
                h_first.x() as f32,
                evaluate_polynomial(h_coeffs, h_first.x() as f32),
            );
            let h_end = (
                h_last.x() as f32,
                evaluate_polynomial(h_coeffs, h_last.x() as f32),
            );

            self.rec
                .log(
                    "regression/horizontal",
                    &rerun::LineStrips2D::new([[h_start, h_end]])
                        .with_colors([rerun::Color::from_rgb(255, 0, 255)])
                        .with_radii([2.0]),
                )
                .expect(RERUN_EXPECT);
        }

        if let (Some(v_first), Some(v_last)) = (v_points.first(), v_points.last()) {
            let v_start = (
                evaluate_polynomial(v_coeffs, v_first.y() as f32),
                v_first.y() as f32,
            );
            let v_end = (
                evaluate_polynomial(v_coeffs, v_last.y() as f32),
                v_last.y() as f32,
            );

            self.rec
                .log(
                    "regression/vertical",
                    &rerun::LineStrips2D::new([[v_start, v_end]])
                        .with_colors([rerun::Color::from_rgb(255, 0, 255)])
                        .with_radii([2.0]),
                )
                .expect(RERUN_EXPECT);
        }
    }
}

#[pymethods]
impl TableGrower {
    #[new]
    #[pyo3(signature = (
        cross_correlation,
        column_widths,
        row_heights,
        top_row,
        search_region,
        distance_penalty = 0.5,
        look_distance = 3,
        grow_threshold = 0.5,
        skip_astar_threshold = 0.7,
        min_row_count = 5,
        cuts = 5,
        cut_fraction = 0.6
    ))]
    /// Notice that the `start_point` is given as (x, y), both being integers
    #[allow(clippy::too_many_arguments)]
    fn new(
        cross_correlation: PyReadonlyArray2<'_, u8>,
        column_widths: Vec<i32>,
        row_heights: Vec<i32>,
        top_row: Vec<Option<Point>>,
        search_region: usize,
        distance_penalty: f64,
        look_distance: usize,
        grow_threshold: f64,
        skip_astar_threshold: f64,
        min_row_count: usize,
        cuts: usize,
        cut_fraction: f64,
    ) -> Self {
        let corners = Vec::new();

        // Precompute flattened gaussian weights for this TableGrower instance.
        // Flatten into a single Vec<f32> in row-major order.
        let cached_weights = {
            let weights_2d = create_gaussian_weights(search_region, distance_penalty);
            let mut flat = Vec::with_capacity(search_region * search_region);
            for row in weights_2d {
                flat.extend(row);
            }
            flat
        };

        let mut table_grower = Self {
            edge: EdgeQueue::new(),
            corners,
            columns: column_widths.len() + 1,
            column_widths,
            row_heights,
            search_region,
            distance_penalty,
            cached_weights,
            cached_weights_region: search_region,
            cached_weights_distance_penalty: distance_penalty,
            look_distance,
            grow_threshold,
            skip_astar_threshold,
            min_row_count,
            cuts,
            cut_fraction,
            image_width: cross_correlation.as_array().ncols() as i32,
            image_height: cross_correlation.as_array().nrows() as i32,
            #[cfg(feature = "debug-tools")]
            rec: start_rerun(),
        };

        for (x, point) in top_row
            .into_iter()
            .enumerate()
            .filter_map(|(i, p)| p.map(|p| (i, p)))
        {
            let Some((point, confidence)) = find_best_corner_match_flat(
                &cross_correlation.as_array(),
                point,
                table_grower.search_region,
                &table_grower.cached_weights,
            ) else {
                continue;
            };

            table_grower.update_edge(Coord::new(x, 0), point, confidence);
        }

        table_grower
    }

    fn get_corner(&self, coord: Coord) -> Option<Point> {
        if coord.y() >= self.corners.len() || coord.x() >= self.corners[coord.y()].len() {
            return None;
        }

        self.corners[coord.y()][coord.x()]
    }

    fn all_rows_complete(&self) -> bool {
        self.corners
            .iter()
            .all(|row| row.len() == self.columns && row.iter().all(std::option::Option::is_some))
    }

    fn get_all_corners(&self) -> Vec<Vec<Option<Point>>> {
        self.corners.clone()
    }

    fn get_edge_points(&self) -> Vec<(Point, f64)> {
        self.edge
            .iter()
            .map(|(_, point, conf)| (point, conf))
            .collect()
    }

    /// Grow a single point by selecting the best candidate on the edge
    ///
    /// Update the edge according to which points this new point can reach
    fn grow_point(
        &mut self,
        table_image: PyReadonlyArray2<'_, u8>,
        cross_correlation: PyReadonlyArray2<'_, u8>,
    ) -> Option<f64> {
        Some(
            self.grow_point_internal(
                &table_image.as_array(),
                &cross_correlation.as_array(),
                self.grow_threshold,
            )?
            .1,
        )
    }

    /// Grow points using estimated step and cross correlation optimization
    /// until no more points can be grown that exceed the ``grow_threshold`` parameter
    fn grow_points(
        &mut self,
        table_image: PyReadonlyArray2<'_, u8>,
        cross_correlation: PyReadonlyArray2<'_, u8>,
    ) -> PyResult<()> {
        loop {
            if self
                .grow_point_internal(
                    &table_image.as_array(),
                    &cross_correlation.as_array(),
                    self.grow_threshold,
                )
                .is_none()
            {
                break Ok(());
            }
        }
    }

    /// Extrapolate the next best corner point based on their close neigbbours
    /// Returns None when no corner was added
    pub fn extrapolate_one(
        &mut self,
        table_image: PyReadonlyArray2<'_, u8>,
        cross_correlation: PyReadonlyArray2<'_, u8>,
    ) -> Option<Point> {
        let (selected_location, point) = self.extrapolate_one_internal()?;
        self.add_corner(
            &table_image.as_array(),
            &cross_correlation.as_array(),
            point,
            selected_location,
        );

        Some(point)
    }

    /// Returns true when no rows in the table contains a None value
    /// and the table has at least ``min_row_count`` rows.
    fn is_table_complete(&self) -> bool {
        self.all_rows_complete() && self.corners.len() >= self.min_row_count
    }

    /// Update the ``grow_threshold`` parameter
    ///
    /// # Notes
    /// should be in [0, 1]
    fn set_threshold(&mut self, value: f64) {
        self.grow_threshold = value;
    }

    /// Grow a full table given the current state of the ``TableGrower``.
    ///
    /// Runs without the GIL, so other Python threads (e.g. a web UI serving
    /// requests, or segmentations of other images) keep running.
    fn grow_table(
        &mut self,
        table_image: PyReadonlyArray2<'_, u8>,
        cross_correlation: PyReadonlyArray2<'_, u8>,
        py: Python,
    ) -> PyResult<()> {
        let table = table_image.as_array();
        let cross = cross_correlation.as_array();
        py.detach(|| self.grow_table_without_gil(&table, &cross))
    }

    /// Iteratively smooth the grid by blending each point toward its
    /// regression-predicted position.
    ///
    /// Each iteration recomputes predictions from the *current* (already partially
    /// smoothed) grid, so corrections propagate across the grid over multiple
    /// passes — similar to Laplacian smoothing on a mesh.
    ///
    /// - `strength`: blend factor per iteration (0.0 = no change, 1.0 = snap to prediction)
    /// - `iterations`: number of smoothing passes
    #[pyo3(signature = (strength = 0.5, iterations = 1))]
    fn smooth_grid(&mut self, strength: f32, iterations: usize) {
        let strength = strength.clamp(0.0, 1.0);

        for _ in 0..iterations {
            let mut new_corners = Vec::with_capacity(self.corners.len());

            for (y, row) in self.corners.iter().enumerate() {
                let mut new_row = Vec::with_capacity(row.len());
                for (x, cell) in row.iter().enumerate() {
                    if let Some(current) = cell
                        && let Some(extrapolated) = self.extrapolate_coord(Coord::new(x, y))
                    {
                        let smoothed = current * (1.0 - strength) + extrapolated * strength;
                        new_row.push(Some(smoothed));
                    } else if cell.is_some() {
                        new_row.push(*cell);
                    } else {
                        new_row.push(None);
                    }
                }
                new_corners.push(new_row);
            }

            self.corners = new_corners;
        }
    }
}

/// Check for Ctrl+C from code that runs without the GIL.
fn check_signals() -> PyResult<()> {
    Python::attach(|py| py.check_signals())
}

impl TableGrower {
    fn grow_table_without_gil(&mut self, table: &Image, cross: &Image) -> PyResult<()> {
        let mut threshold = self.grow_threshold;

        assert!(threshold <= 1.0, "threshold should be <= 1.0");
        assert!(threshold >= 0.0, "threshold should be >= 0.0");

        let original_threshold = threshold;

        #[cfg(feature = "debug-tools")]
        self.log_images(table, cross);

        // First grow all points with the initial threshold
        while self.grow_point_internal(table, cross, threshold).is_some() {
            #[cfg(feature = "debug-tools")]
            self.log_state();
            check_signals()?;
        }

        let mut loops_without_change = 0;
        let mut cuts = 0;

        // if the table hasn't been completed this way, extrapolate corners
        while !self.is_table_complete() || cuts < self.cuts {
            loops_without_change += 1;

            if loops_without_change > 50 {
                break;
            }

            if cuts < self.cuts
                && !self.is_empty()
                && self.len() >= self.min_row_count * self.columns
            {
                self.cut();
                cuts += 1;
            }

            check_signals()?;

            if let Some((coord, point)) = self.extrapolate_one_internal() {
                self.add_corner(table, cross, point, coord);

                #[cfg(feature = "debug-tools")]
                self.log_state();

                loops_without_change = 0;
                let mut grown = false;

                while self.grow_point_internal(table, cross, threshold).is_some() {
                    #[cfg(feature = "debug-tools")]
                    self.log_state();

                    grown = true;
                    // increase the threshold
                    threshold = (0.1 + 0.9 * threshold).min(original_threshold);
                }

                if !grown {
                    threshold *= 0.9;
                }
            } else {
                // couldn't extrapolate a corner, grow a new corner with a lowered threshold
                threshold *= 0.9;

                if self.grow_point_internal(table, cross, threshold).is_some() {
                    #[cfg(feature = "debug-tools")]
                    self.log_state();

                    loops_without_change = 0;
                }
            }
        }

        Ok(())
    }

    /// Grow a grid of points starting from start and growing according to the given
    /// column widths and row heights. The `table_image` is used to guide the growth
    /// using the `cross_correlation` image to find the best positions for the grid points.
    fn grow_point_internal(
        &mut self,
        table_image: &Image,
        cross_correlation: &Image,
        threshold: f64,
    ) -> Option<(Point, f64)> {
        // Pop the highest confidence edge if it meets the threshold
        let (coord, corner, confidence) = self.edge.pop_max_if(threshold)?;

        let _ = self.add_corner(table_image, cross_correlation, corner, coord);

        Some((corner, confidence))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.corners
            .iter()
            .map(|row| row.iter().filter(|c| c.is_some()).count())
            .sum()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn some_coords(&self) -> Vec<Coord> {
        self.corners
            .iter()
            .enumerate()
            .flat_map(|(y, row)| {
                row.iter()
                    .enumerate()
                    .filter(|&(_, c)| c.is_some())
                    .map(move |(x, _)| Coord::new(x, y))
            })
            .collect()
    }

    /// Cut a fraction of the corners randomly, preserving the first (seed) row
    fn cut(&mut self) {
        let some_coords: Vec<Coord> = self
            .some_coords()
            .into_iter()
            .filter(|c| c.y() > 0)
            .collect();
        if some_coords.is_empty() {
            return;
        }
        let amount_to_cut = (some_coords.len() as f64 * self.cut_fraction) as usize;
        let idxs = rand::seq::index::sample(&mut rand::rng(), some_coords.len(), amount_to_cut);
        for i in idxs {
            let coord = some_coords[i];
            self.corners[coord.y()][coord.x()] = None;
        }
    }

    fn add_corner(
        &mut self,
        table_image: &Image,
        cross_correlation: &Image,
        corner_point: Point,
        coord: Coord,
    ) -> bool {
        assert!(coord.x() < self.columns);

        while self.corners.len() <= coord.y() {
            self.corners.push(vec![None; self.columns]);
        }
        let row = &mut self.corners[coord.y()];

        row[coord.x()] = Some(corner_point);

        // Update edge: Remove current point from edge
        self.edge.remove(&coord);

        let directions = [
            (
                Step::Right,
                coord + Step::Right,
                (coord + Step::Right).x() < self.columns,
            ),
            (Step::Down, coord + Step::Down, true),
            (Step::Left, coord + Step::Left, coord.x() > 0),
            (Step::Up, coord + Step::Up, coord.y() > 0),
        ];

        let step_results: Vec<Option<(Coord, Point, f32)>> = directions
            .par_iter()
            .map(|(step, new_coord, condition)| {
                if *condition && self[*new_coord].is_none() {
                    if let Some((corner, confidence)) =
                        self.step_from_coord(table_image, cross_correlation, coord, *step)
                    {
                        Some((*new_coord, corner, confidence as f32))
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();

        let mut edge_added = false;

        for (new_coord, corner, confidence) in step_results.iter().flatten().copied() {
            self.update_edge(new_coord, corner, f64::from(confidence));
            edge_added = true;
        }

        edge_added
    }

    /// Find the step size to take as an estimation based on the column width and row height of the
    /// table header
    fn header_based_step_from_coord(&self, coord: Coord, step: Step) -> Option<Point> {
        match step {
            Step::Right => {
                if coord.x() + 1 >= self.columns {
                    return None;
                }
                Some(Point(self.column_widths[coord.x()], 0))
            }
            Step::Left => {
                if coord.x() == 0 {
                    return None;
                }
                Some(Point(-self.column_widths[coord.x() - 1], 0))
            }
            Step::Down => {
                // extend row heights with last value if necessary
                let h = if coord.y() >= self.row_heights.len() {
                    *self
                        .row_heights
                        .last()
                        .expect("There should be at least one row already at this point")
                } else {
                    self.row_heights[coord.y()]
                };
                Some(Point(0, h))
            }
            Step::Up => {
                if coord.y() == 0 {
                    return None;
                }

                // extend row heights with last value if necessary
                let h = if coord.y() > self.row_heights.len() {
                    *self
                        .row_heights
                        .last()
                        .expect("There should be at least one row already at this point")
                } else {
                    self.row_heights[coord.y() - 1]
                };

                Some(Point(0, -h))
            }
        }
    }

    /// Find the best corner match when taking a step in given direction from the given coord
    fn step_from_coord(
        &self,
        table_image: &Image,
        cross_correlation: &Image,
        coord: Coord,
        step: Step,
    ) -> Option<(Point, f64)> {
        // construct the goals based on the step direction,
        // known column widths and row heights, and existing points
        let current_point = TableGrower::get_corner(self, coord)?;

        let image_size = table_image.shape();
        let height = image_size[0];
        let width = image_size[1];

        let estimated_new_point = self.approximate_best_step(coord, step)? + current_point;

        // Try direct corner match first - skip A* if confidence is high enough
        if let Some((point, confidence)) = find_best_corner_match_flat(
            cross_correlation,
            estimated_new_point,
            self.search_region,
            &self.cached_weights,
        )
        .filter(|(_, conf)| *conf >= self.skip_astar_threshold)
        {
            return Some((point, confidence));
        }

        let goal = GoalLine::new(
            step,
            estimated_new_point,
            self.search_region as i32,
            width as i32,
            height as i32,
        )?;
        let direction = step.into();

        #[cfg(feature = "debug-tools")]
        self.log_astar_goals(&goal.points(), &format!("{}_{}", coord.x(), coord.y()));

        let path: Vec<(i32, i32)> = astar::<crate::Point, u32, _, _, _, _>(
            &current_point,
            |p| {
                let mut next = p.successors(&direction, table_image).unwrap_or_default();
                // points that can no longer reach the goal line are dead ends
                next.retain(|(n, _)| goal.reachable(*n));
                next
            },
            |p| goal.heuristic(*p),
            |p| goal.contains(*p),
        )
        .map(|r| r.0.into_iter().map(Into::into).collect())?;

        #[cfg(feature = "debug-tools")]
        self.log_astar_path(&path, &format!("{}_{}", coord.x(), coord.y()));

        let approx = {
            let last = path.last().expect("path should have at least one entry");
            Point(last.0, last.1)
        };

        // Use the cached flattened weights precomputed in the TableGrower instance.
        find_best_corner_match_flat(
            cross_correlation,
            approx,
            self.search_region,
            &self.cached_weights,
        )
    }

    /// Update the edge with a new corner point and its confidence for the given coord
    fn update_edge(&mut self, coord: Coord, corner: Point, confidence: f64) {
        self.edge.insert(coord, corner, confidence);
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.columns
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.corners.len()
    }

    /// Returns the next-best empty corner to be used for extrapolation
    #[must_use]
    pub fn extendable_corner_and_neighbours(&self) -> Option<(Coord, Vec<Point>, Vec<Point>)> {
        self.corners
            .par_iter()
            .enumerate()
            .map(|(y, row)| {
                // TODO: try optimizing by only outputting number of neighbours here and
                // recalculate later
                (
                    y,
                    row.iter()
                        .enumerate()
                        .filter(|(_x, cell)| cell.is_none())
                        .map(|(x, _cell)| {
                            (
                                x,
                                self.neighbour_points_x(Coord::new(x, y)),
                                self.neighbour_points_y(Coord::new(x, y)),
                            )
                        })
                        .max_by_key(|(_x, x_nbs, y_nbs)| x_nbs.len().min(y_nbs.len())),
                )
            })
            .filter_map(|(y, opt_max)| opt_max.map(|(x, x_nbs, y_nbs)| (x, y, x_nbs, y_nbs)))
            .max_by_key(|(_y, _x, x_nbs, y_nbs)| x_nbs.len().min(y_nbs.len()))
            .and_then(|(x, y, x_nbs, y_nbs)| {
                if x_nbs.len().min(y_nbs.len()) > 0 {
                    Some((Coord::new(x, y), x_nbs, y_nbs))
                } else {
                    None
                }
            })
    }

    #[inline]
    #[must_use]
    pub fn in_bounds(&self, loc: Coord) -> bool {
        loc.x() < self.width() && loc.y() < self.height()
    }

    #[must_use]
    pub fn neighbour_points_x(&self, loc: Coord) -> Vec<Point> {
        let mut points: Vec<Point> = Vec::new();
        for dx in 1..=self.look_distance {
            let right = Coord::new(loc.x() + dx, loc.y());
            if self.in_bounds(right)
                && self.corners[right.y()][right.x()].is_some()
                && let Some(point) = self[right]
            {
                points.push(point);
            }

            if let Some(left_x) = loc.x().checked_sub(dx) {
                let left = Coord::new(left_x, loc.y());
                if self.in_bounds(left) && self.corners[left.y()][left.x()].is_some() {
                    if let Some(last) = points.last()
                        && let Some(left) = self[left]
                        && *last == left
                    {
                        continue;
                    }
                    if let Some(point) = self[left] {
                        points.push(point);
                    }
                }
            }
        }
        points
    }

    #[must_use]
    pub fn neighbour_points_y(&self, loc: Coord) -> Vec<Point> {
        let mut points = Vec::new();
        for dy in 1..=self.look_distance {
            let down = Coord::new(loc.x(), loc.y() + dy);
            if self.in_bounds(down)
                && self.corners[down.y()][down.x()].is_some()
                && let Some(point) = self[down]
            {
                points.push(point);
            }

            if let Some(up_y) = loc.y().checked_sub(dy) {
                let up = Coord::new(loc.x(), up_y);
                if self.in_bounds(up) && self.corners[up.y()][up.x()].is_some() {
                    if let Some(last) = points.last()
                        && let Some(up) = self[up]
                        && *last == up
                    {
                        continue;
                    }
                    if let Some(point) = self[up] {
                        points.push(point);
                    }
                }
            }
        }
        points
    }

    /// Predict a missing grid point using the parallelogram rule.
    ///
    /// Enumerates valid L-shaped triplets around `coord` in expanding Manhattan
    /// distance shells (2, 3, … up to `2 * look_distance`). Each valid triplet
    /// produces a prediction weighted by `1/sqrt(manhattan_distance)`, giving
    /// distant points meaningful influence while still favouring closer ones.
    ///
    /// Returns `None` when no complete L-shape exists.
    fn parallelogram_extrapolate(&self, coord: Coord) -> Option<Point> {
        let mut sum_x: f32 = 0.0;
        let mut sum_y: f32 = 0.0;
        let mut total_weight: f32 = 0.0;

        #[cfg(feature = "debug-tools")]
        let mut l_shape_index: usize = 0;

        let cx = coord.x() as isize;
        let cy = coord.y() as isize;
        let ld = self.look_distance as isize;
        let max_manhattan = 2 * ld;

        // Iterate by expanding Manhattan distance shells for locality
        for m in 2..=max_manhattan {
            // Enumerate all (h_dx, v_dy) with |h_dx| + |v_dy| == m,
            // h_dx != 0, v_dy != 0, and both within [-ld, ld].
            for abs_h in 1..m.min(ld + 1) {
                let abs_v = m - abs_h;
                if abs_v < 1 || abs_v > ld {
                    continue;
                }
                // Four sign combinations: (±abs_h, ±abs_v)
                for &h_dx in &[abs_h, -abs_h] {
                    let hx = cx + h_dx;
                    let Ok(hx_u) = usize::try_from(hx) else {
                        continue;
                    };
                    let h_coord = Coord::new(hx_u, coord.y());
                    if !self.in_bounds(h_coord) {
                        continue;
                    }
                    let Some(h_pt) = self[h_coord] else {
                        continue;
                    };

                    for &v_dy in &[abs_v, -abs_v] {
                        let vy = cy + v_dy;
                        let diag_x = cx + h_dx;
                        let diag_y = cy + v_dy;

                        let Ok(vy_u) = usize::try_from(vy) else {
                            continue;
                        };
                        let Ok(dx_u) = usize::try_from(diag_x) else {
                            continue;
                        };
                        let Ok(dy_u) = usize::try_from(diag_y) else {
                            continue;
                        };

                        let v_coord = Coord::new(coord.x(), vy_u);
                        let d_coord = Coord::new(dx_u, dy_u);

                        if !self.in_bounds(v_coord) || !self.in_bounds(d_coord) {
                            continue;
                        }

                        let (Some(v_pt), Some(d_pt)) = (self[v_coord], self[d_coord]) else {
                            continue;
                        };

                        // P(x,y) = P(h) + P(v) - P(diag)
                        let pred_x = h_pt.x() + v_pt.x() - d_pt.x();
                        let pred_y = h_pt.y() + v_pt.y() - d_pt.y();

                        #[cfg(feature = "debug-tools")]
                        {
                            self.log_parallelogram_l_shape(
                                h_pt,
                                v_pt,
                                d_pt,
                                (pred_x, pred_y),
                                l_shape_index,
                            );
                            l_shape_index += 1;
                        }

                        // Weight by inverse square root of Manhattan distance:
                        // gentler than 1/m, giving distant L-shapes more influence
                        let weight = 1.0 / (m as f32).sqrt();
                        sum_x += pred_x as f32 * weight;
                        sum_y += pred_y as f32 * weight;
                        total_weight += weight;
                    }
                }
            }
        }

        if total_weight == 0.0 {
            return None;
        }

        let result = Point(
            (sum_x / total_weight).round() as i32,
            (sum_y / total_weight).round() as i32,
        );

        // Reject predictions outside the image
        if !result.within((0, 0, self.image_width, self.image_height)) {
            return None;
        }

        #[cfg(feature = "debug-tools")]
        self.log_parallelogram_result(result);

        Some(result)
    }

    /// Count how many L-shaped triplets are available for parallelogram extrapolation.
    fn parallelogram_l_shape_count(&self, coord: Coord) -> usize {
        let cx = coord.x() as isize;
        let cy = coord.y() as isize;
        let ld = self.look_distance as isize;
        let max_manhattan = 2 * ld;
        let mut count = 0;

        for m in 2..=max_manhattan {
            for abs_h in 1..m.min(ld + 1) {
                let abs_v = m - abs_h;
                if abs_v < 1 || abs_v > ld {
                    continue;
                }
                for &h_dx in &[abs_h, -abs_h] {
                    let Ok(hx_u) = usize::try_from(cx + h_dx) else {
                        continue;
                    };
                    let h_coord = Coord::new(hx_u, coord.y());
                    if !self.in_bounds(h_coord) || self[h_coord].is_none() {
                        continue;
                    }
                    for &v_dy in &[abs_v, -abs_v] {
                        let Ok(vy_u) = usize::try_from(cy + v_dy) else {
                            continue;
                        };
                        let Ok(dx_u) = usize::try_from(cx + h_dx) else {
                            continue;
                        };
                        let Ok(dy_u) = usize::try_from(cy + v_dy) else {
                            continue;
                        };

                        let v_coord = Coord::new(coord.x(), vy_u);
                        let d_coord = Coord::new(dx_u, dy_u);

                        if self.in_bounds(v_coord)
                            && self.in_bounds(d_coord)
                            && self[v_coord].is_some()
                            && self[d_coord].is_some()
                        {
                            count += 1;
                        }
                    }
                }
            }
        }

        count
    }

    fn extrapolate_coord(&self, coord: Coord) -> Option<Point> {
        // Prefer regression-based extrapolation when enough neighbours exist
        let neighbours_x = self.neighbour_points_x(coord);
        let neighbours_y = self.neighbour_points_y(coord);

        if neighbours_y.len() > 1 && neighbours_x.len() > 1 {
            let region = self.get_region(coord);
            if let Some(point) =
                self.intersect_regressions_region_aware(&neighbours_x, &neighbours_y, &region)
            {
                return Some(point);
            }
        }

        // Fall back to parallelogram extrapolation when regression can't produce a result
        self.parallelogram_extrapolate(coord)
    }

    fn extrapolate_one_internal(&self) -> Option<(Coord, Point)> {
        // Find the best empty cell to fill: prefer cells with more regression
        // neighbours, fall back to L-shape count for parallelogram extrapolation
        let best = self
            .corners
            .par_iter()
            .enumerate()
            .flat_map_iter(|(y, row)| {
                row.iter()
                    .enumerate()
                    .filter(|(_, cell)| cell.is_none())
                    .map(move |(x, _)| Coord::new(x, y))
            })
            .map(|coord| {
                let nb_count = self
                    .neighbour_points_x(coord)
                    .len()
                    .min(self.neighbour_points_y(coord).len());
                let l_count = if nb_count < 2 {
                    // Only compute L-shapes if regression can't work
                    self.parallelogram_l_shape_count(coord)
                } else {
                    0
                };
                (coord, nb_count, l_count)
            })
            .max_by_key(|&(_, nb_count, l_count)| {
                // Prioritise regression neighbour count, then L-shape count as fallback
                (nb_count, l_count)
            })
            .filter(|&(_, nb_count, l_count)| nb_count > 0 || l_count > 0)?;

        let coord = best.0;
        self.extrapolate_coord(coord).map(|point| (coord, point))
    }

    /// Get a square region of size `look_distance` * 2 around the given coordinate
    fn get_region(&self, coord: Coord) -> Vec<Vec<Option<Point>>> {
        let mut region = vec![vec![None; self.look_distance * 2 + 1]; self.look_distance * 2 + 1];

        for (dy, row) in region.iter_mut().enumerate() {
            for (dx, cell) in row.iter_mut().enumerate() {
                let Ok(x) =
                    usize::try_from(coord.x() as isize + dx as isize - self.look_distance as isize)
                else {
                    continue;
                };
                let Ok(y) =
                    usize::try_from(coord.y() as isize + dy as isize - self.look_distance as isize)
                else {
                    continue;
                };

                let nb_coord = Coord::new(x, y);
                if self.in_bounds(nb_coord) {
                    *cell = self[nb_coord];
                }
            }
        }

        region
    }

    /// Approximates the best step size to take from `current` in `step` direction
    /// this approximation is based on the steps that have been taken before, by neighbouring
    /// points
    fn approximate_best_step(&self, current: Coord, step: Step) -> Option<Point> {
        let mut gaussian_weights = gaussian_1d(self.look_distance * 2, None);
        let similar_steps = self.similar_neighbouring_steps(current, step);

        let mut count = 0;
        for (i, step) in similar_steps.iter().enumerate() {
            if step.is_none() {
                gaussian_weights[i] = 0.0;
            } else {
                count += 1;
            }
        }

        normalize(&mut gaussian_weights);

        let result = similar_steps
            .iter()
            .zip(gaussian_weights.iter())
            .filter_map(|(step, weight)| step.map(|s| s * *weight))
            .fold(Point(0, 0), |acc, val| acc + val);

        if count <= 3 {
            let header_step = self.header_based_step_from_coord(current, step)?;
            Some(
                header_step * (1.0 / (1.0 + count as f32))
                    + result * (count as f32 / (1.0 + count as f32)),
            )
        } else {
            Some(result)
        }
    }

    /// Finds the step sizes that relevant neighbours took in the same direction
    /// to reach another corner point.
    ///
    /// The result is a vector of length `look_distance * 2`.
    /// For neighbours which don't exist or haven't taken the relevant step yet,
    /// use the default guestimated value
    fn similar_neighbouring_steps(&self, current: Coord, step: Step) -> Vec<Option<Point>> {
        let mut steps = vec![None; self.look_distance * 2];

        let neighbours_one = (1..=self.look_distance).map(|offset| {
            current
                .take_amount_of_steps(offset, step.rotate_ninety())
                .filter(|&c| self.in_bounds(c))
        });
        let neighbours_two = (1..=self.look_distance).map(|offset| {
            current
                .take_amount_of_steps(offset, step.rotate_ninety().neg())
                .filter(|&c| self.in_bounds(c))
        });

        // get the step size they took in the step direction
        neighbours_one
            .chain(neighbours_two)
            .enumerate()
            .filter(|(_i, nb)| nb.is_some())
            .for_each(|(i, nb)| {
                let nb = nb.expect("filter");
                if let Some(current_point) = self[nb]
                    && let Some(step_coord) = nb.take_amount_of_steps(1, step)
                    && let Some(next_point) = self[step_coord]
                {
                    steps[i] = Some(&next_point - &current_point);
                }
            });

        steps
    }

    /// Given a set of horizontal and vertical points, fit a line to each set
    /// (helped by the surrounding region) and find their intersection point.
    fn intersect_regressions_region_aware(
        &self,
        horizontal_points: &[Point],
        vertical_points: &[Point],
        region: &[Vec<Option<Point>>],
    ) -> Option<Point> {
        if horizontal_points.len() < 2 || vertical_points.len() < 2 {
            return None;
        }

        let horizontal_xs = horizontal_points
            .iter()
            .map(|p| p.x() as f32)
            .collect::<Vec<_>>();
        let horizontal_ys = horizontal_points
            .iter()
            .map(|p| p.y() as f32)
            .collect::<Vec<_>>();
        let vertical_xs = vertical_points
            .iter()
            .map(|p| p.x() as f32)
            .collect::<Vec<_>>();
        let vertical_ys = vertical_points
            .iter()
            .map(|p| p.y() as f32)
            .collect::<Vec<_>>();

        let mut region_horizontal_xs = Vec::new();
        let mut region_horizontal_ys = Vec::new();

        for (y, row) in region.iter().enumerate() {
            let mut row_xs = Vec::new();
            let mut row_ys = Vec::new();
            for cell in row.iter() {
                // don't do the current row
                if y == region.len() / 2 {
                    continue;
                }
                if let Some(p) = cell {
                    row_xs.push(p.x() as f32);
                    row_ys.push(p.y() as f32);
                }
            }
            if row_xs.len() >= 2 && row_ys.len() >= 2 {
                #[cfg(feature = "debug-tools")]
                self.log_regression_region_horizontal(y, &row_xs, &row_ys);

                region_horizontal_xs.push(row_xs);
                region_horizontal_ys.push(row_ys);
            }
        }

        let mut region_vertical_xs = Vec::new();
        let mut region_vertical_ys = Vec::new();

        for x in 0..region[0].len() {
            let mut column_xs = Vec::new();
            let mut column_ys = Vec::new();

            for y in 0..region.len() {
                // don't do the current column
                if x == region.len() / 2 {
                    continue;
                }

                if let Some(p) = region[y][x] {
                    column_xs.push(p.x() as f32);
                    column_ys.push(p.y() as f32);
                }
            }

            if column_xs.len() >= 2 && column_ys.len() >= 2 {
                #[cfg(feature = "debug-tools")]
                self.log_regression_region_vertical(x, &column_xs, &column_ys);

                region_vertical_xs.push(column_xs);
                region_vertical_ys.push(column_ys);
            }
        }

        let lambda = 0.2;
        let horizontal_coeffs = region_aware_fit(
            &horizontal_xs,
            &horizontal_ys,
            &region_horizontal_xs,
            &region_horizontal_ys,
            lambda,
        )
        .ok()?;

        let vertical_coeffs = region_aware_fit(
            &vertical_ys,
            &vertical_xs,
            &region_vertical_ys,
            &region_vertical_xs,
            lambda,
        )
        .ok()?;

        #[cfg(feature = "debug-tools")]
        self.log_regression_lines(
            &horizontal_coeffs,
            &vertical_coeffs,
            horizontal_points,
            vertical_points,
        );

        let (x, y) = find_line_intersection(&horizontal_coeffs, &vertical_coeffs)?;

        Some(Point(x.round() as i32, y.round() as i32))
    }
}

impl Index<Coord> for TableGrower {
    type Output = Option<Point>;

    fn index(&self, index: Coord) -> &Self::Output {
        if index.y() >= self.corners.len() || index.x() >= self.corners[index.y()].len() {
            return &None;
        }

        &self.corners[index.y()][index.x()]
    }
}

fn create_gaussian_weights(region_size: usize, distance_penalty: f64) -> Vec<Vec<f32>> {
    // If no distance penalty, return uniform weights
    if distance_penalty == 0.0 {
        return vec![vec![1.0; region_size]; region_size];
    }

    // Create normalized coordinate system from -1 to 1
    let mut weights = vec![vec![0.0; region_size]; region_size];

    // Calculate sigma based on distance_penalty
    let sigma = if distance_penalty >= 0.999 {
        0.1 // Small sigma for very sharp peak
    } else {
        (-1.0 / (2.0 * (1.0 - distance_penalty).ln())).sqrt()
    };

    (0..region_size).for_each(|i| {
        #[allow(clippy::needless_range_loop)]
        for j in 0..region_size {
            // Map indices to [-1, 1] range
            let y = -1.0 + 2.0 * (i as f64) / (region_size - 1) as f64;
            let x = -1.0 + 2.0 * (j as f64) / (region_size - 1) as f64;

            let dist_squared = x * x + y * y;
            weights[i][j] = (-dist_squared / (2.0 * sigma * sigma)).exp() as f32;
        }
    });

    weights
}


fn find_best_corner_match_flat(
    cross_correlation: &Image,
    approx: Point,
    search_region: usize,
    weights_flat: &[f32], // row-major flattened weights of length search_region*search_region
) -> Option<(Point, f64)> {
    // Fast path: empty image
    if cross_correlation.is_empty() {
        return None;
    }

    let (height, width) = cross_correlation.dim();
    let x = approx.x();
    let y = approx.y();
    let half = (search_region as i32) / 2;

    // Ideal (unclamped) start of the search window in image coordinates
    let ideal_start_x = x - half;
    let ideal_start_y = y - half;

    // Clamp to image bounds
    let crop_x = (ideal_start_x.max(0) as usize).min(width);
    let crop_y = (ideal_start_y.max(0) as usize).min(height);

    // Weight grid offset: how many weight rows/cols to skip because the
    // crop start was clamped to the image boundary
    let offset_x = (crop_x as i32 - ideal_start_x) as usize;
    let offset_y = (crop_y as i32 - ideal_start_y) as usize;

    // Crop size: limited by image bounds AND remaining weight grid space
    let crop_width = width
        .saturating_sub(crop_x)
        .min(search_region.saturating_sub(offset_x));
    let crop_height = height
        .saturating_sub(crop_y)
        .min(search_region.saturating_sub(offset_y));

    if crop_width == 0 || crop_height == 0 {
        return Some((approx, 0.0));
    }

    // Iterate the crop directly over the backing image and compute weighted values on the fly.
    let mut best_value = 0.0f32;
    let mut best_x = 0usize;
    let mut best_y = 0usize;

    for i in 0..crop_height {
        let global_y = crop_y + i;
        let wi = offset_y + i;
        for j in 0..crop_width {
            let global_x = crop_x + j;
            let wj = offset_x + j;
            // Index into flattened weights
            let weight = weights_flat[wi * search_region + wj];
            let val = f32::from(cross_correlation[[global_y, global_x]]) * weight;
            if val > best_value {
                best_value = val;
                best_x = j;
                best_y = i;
            }
        }
    }

    // Map local best back to global coordinates
    let result_x = crop_x + best_x;
    let result_y = crop_y + best_y;

    let best_value_normalized = best_value / 255.0_f32;

    Some((
        Point(result_x as i32, result_y as i32),
        f64::from(best_value_normalized),
    ))
}

/// The goals of an A* search in the grower: the points on a line across the
/// step direction, at the expected position of the next corner.
///
/// The grower searches with strict moves, so every step advances exactly one
/// pixel toward this line. That gives an exact lower bound on the remaining
/// cost and lets the search drop points that can no longer reach the line.
struct GoalLine {
    step: Step,
    /// x of the line for a left/right step, y for an up/down step
    target: i32,
    /// inclusive range of the goals across the step direction
    low: i32,
    high: i32,
}

impl GoalLine {
    /// The goals within `radius` of `estimate`, inside a `width` x `height`
    /// image; `None` if no goal lies inside the image.
    fn new(step: Step, estimate: Point, radius: i32, width: i32, height: i32) -> Option<Self> {
        let (target, across, main_len, across_len) = match step {
            Step::Right | Step::Left => (estimate.x(), estimate.y(), width, height),
            Step::Down | Step::Up => (estimate.y(), estimate.x(), height, width),
        };
        let low = (across - radius).max(0);
        let high = (across + radius - 1).min(across_len - 1);
        ((0..main_len).contains(&target) && low <= high).then_some(Self {
            step,
            target,
            low,
            high,
        })
    }

    /// (steps left to the line, position across the step direction)
    fn split(&self, p: Point) -> (i32, i32) {
        match self.step {
            Step::Right => (self.target - p.x(), p.y()),
            Step::Left => (p.x() - self.target, p.y()),
            Step::Down => (self.target - p.y(), p.x()),
            Step::Up => (p.y() - self.target, p.x()),
        }
    }

    /// How far `across` lies outside the goal range.
    fn outside(&self, across: i32) -> i32 {
        (self.low - across).max(across - self.high).max(0)
    }

    fn contains(&self, p: Point) -> bool {
        let (left, across) = self.split(p);
        left == 0 && self.outside(across) == 0
    }

    /// Whether the line can still be reached: each step moves at most one
    /// pixel across, so the range must be within the steps left.
    fn reachable(&self, p: Point) -> bool {
        let (left, across) = self.split(p);
        left >= 0 && self.outside(across) <= left
    }

    /// Lower bound on the cost to the line: every step costs at least a
    /// straight step, and getting back into range takes diagonal steps.
    fn heuristic(&self, p: Point) -> u32 {
        let (left, across) = self.split(p);
        left.max(0).unsigned_abs() * STRAIGHT_STEP_COST
            + self.outside(across).unsigned_abs() * (DIAGONAL_STEP_COST - STRAIGHT_STEP_COST)
    }

    #[cfg(feature = "debug-tools")]
    fn points(&self) -> Vec<Point> {
        (self.low..=self.high)
            .map(|across| match self.step {
                Step::Right | Step::Left => Point(self.target, across),
                Step::Down | Step::Up => Point(across, self.target),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A* cost from `start` to the goal line, the old way (list of goals,
    /// plain distance heuristic, no pruning) and the new way (`GoalLine`).
    fn goal_search_costs(img: &Image, start: Point, step: Step, estimate: Point) -> (u32, u32) {
        let (h, w) = (img.shape()[0] as i32, img.shape()[1] as i32);
        let radius = 6;
        let direction: crate::Direction = step.into();

        let across = match step {
            Step::Right | Step::Left => Point(0, 1),
            Step::Down | Step::Up => Point(1, 0),
        };
        let goals: Vec<Point> = (-radius..radius)
            .map(|i| estimate + Point(across.0 * i, across.1 * i))
            .filter(|p| p.within((0, 0, w, h)))
            .collect();
        let old = astar(
            &start,
            |p| p.successors(&direction, img).unwrap_or_default(),
            |p| p.min_distance(&goals),
            |p| p.at_goal(&goals),
        )
        .expect("old search finds a path")
        .1;

        let goal = GoalLine::new(step, estimate, radius, w, h).expect("goal inside the image");
        let new = astar(
            &start,
            |p| {
                let mut next = p.successors(&direction, img).unwrap_or_default();
                next.retain(|(n, _)| goal.reachable(*n));
                next
            },
            |p| goal.heuristic(*p),
            |p| goal.contains(*p),
        )
        .expect("new search finds a path")
        .1;
        (old, new)
    }

    #[test]
    fn goal_line_search_finds_the_same_cost_as_the_old_search() {
        // a deterministic noisy image, so the paths have to bend
        let img = numpy::ndarray::Array2::from_shape_fn((60, 60), |(y, x)| {
            ((x * 73 + y * 151 + x * y * 7) % 256) as u8
        });
        let view = img.view();
        let center = Point(30, 30);
        for (step, estimate) in [
            (Step::Right, Point(52, 36)),
            (Step::Left, Point(8, 25)),
            (Step::Down, Point(35, 52)),
            (Step::Up, Point(26, 7)),
        ] {
            let (old, new) = goal_search_costs(&view, center, step, estimate);
            assert_eq!(old, new, "different cost for {step:?}");
        }
    }

    #[test]
    fn goal_line_bounds() {
        let goal = GoalLine::new(Step::Right, Point(20, 10), 3, 100, 100).expect("inside");
        assert!(goal.contains(Point(20, 7)) && goal.contains(Point(20, 12)));
        assert!(!goal.contains(Point(20, 13)) && !goal.contains(Point(19, 10)));
        // 5 steps left, 4 rows out of range: still reachable with diagonals
        assert!(goal.reachable(Point(15, 16)));
        assert!(!goal.reachable(Point(15, 18)));
        assert!(!goal.reachable(Point(21, 10)));
        assert_eq!(
            goal.heuristic(Point(15, 16)),
            5 * STRAIGHT_STEP_COST + 4 * (DIAGONAL_STEP_COST - STRAIGHT_STEP_COST)
        );
        assert!(GoalLine::new(Step::Right, Point(200, 10), 3, 100, 100).is_none());
    }

    fn create_test_table_grower() -> TableGrower {
        let mut corners = vec![vec![None; 4]; 3];

        // x . x .
        // x . . .
        // x . . .

        // Add some points to create a pattern
        corners[0][0] = Some(Point(10, 10));
        corners[0][2] = Some(Point(30, 12));
        corners[1][0] = Some(Point(8, 25));
        corners[2][0] = Some(Point(6, 40));

        TableGrower {
            corners,
            columns: 4,
            edge: EdgeQueue::new(),
            search_region: 10,
            distance_penalty: 0.5,
            // Cached flattened weights: 10x10 region with uniform weight for tests.
            cached_weights: vec![1.0f32; 100],
            cached_weights_region: 10,
            cached_weights_distance_penalty: 0.5,
            column_widths: vec![4; 3],
            row_heights: vec![4; 2],
            look_distance: 3,
            grow_threshold: 1.0,
            skip_astar_threshold: 0.7,
            min_row_count: 2,
            cuts: 0,
            cut_fraction: 0.1,
            image_width: 1000,
            image_height: 1000,
            #[cfg(feature = "debug-tools")]
            rec: start_rerun(),
        }
    }

    fn create_empty_table_grower() -> TableGrower {
        let corners = vec![vec![None; 4]; 3];

        TableGrower {
            corners,
            columns: 4,
            edge: EdgeQueue::new(),
            search_region: 10,
            distance_penalty: 0.5,
            // Cached flattened weights: 10x10 region with uniform weight for tests.
            cached_weights: vec![1.0f32; 100],
            cached_weights_region: 10,
            cached_weights_distance_penalty: 0.5,
            column_widths: vec![4; 3],
            row_heights: vec![4; 2],
            look_distance: 3,
            grow_threshold: 1.0,
            skip_astar_threshold: 0.7,
            min_row_count: 2,
            cuts: 0,
            cut_fraction: 0.1,
            image_width: 1000,
            image_height: 1000,
            #[cfg(feature = "debug-tools")]
            rec: start_rerun(),
        }
    }

    #[test]
    fn test_table_completer_creation() {
        let grower = create_test_table_grower();

        assert_eq!(grower.width(), 4);
        assert_eq!(grower.height(), 3);
        assert_eq!(grower.corners.len(), 3);
        assert_eq!(grower.corners[0].len(), 4);
    }

    #[test]
    fn test_in_bounds() {
        let grower = create_test_table_grower();

        assert!(grower.in_bounds(Coord::new(0, 0)));
        assert!(grower.in_bounds(Coord::new(3, 2)));
        assert!(!grower.in_bounds(Coord::new(4, 0)));
        assert!(!grower.in_bounds(Coord::new(0, 3)));
        assert!(!grower.in_bounds(Coord::new(4, 3)));
    }

    #[test]
    fn test_neighbour_points_x() {
        let grower = create_test_table_grower();

        let neighbors = grower.neighbour_points_x(Coord::new(1, 0));

        // Should find the point at (0,0) and (2,0)
        assert!(!neighbors.is_empty());
        assert!(neighbors.contains(&Point(10, 10)));
        assert!(neighbors.contains(&Point(30, 12)));
    }

    #[test]
    fn test_neighbour_points_y() {
        let grower = create_test_table_grower();

        let neighbors = grower.neighbour_points_y(Coord::new(0, 1));

        // Should find points at (0,0) and (0,2)
        assert!(!neighbors.is_empty());
    }

    #[test]
    fn test_add_missing_corners_integration() {
        let grower = create_test_table_grower();
        let result = grower.extrapolate_one_internal();

        // The parallelogram approach can extrapolate (x=2, y=2) using the
        // L-shape at dist=2: h=(0,2), v=(2,0), diag=(0,0)
        // P = P(6,40) + P(30,12) - P(10,10) = P(26, 42)
        let (coord, point) = result.expect("parallelogram should find a valid extrapolation");
        assert_eq!(coord, Coord::new(2, 2));
        assert_eq!(point, Point(26, 42));
    }

    #[test]
    fn test_table_completer_with_no_existing_corners() {
        let grower = create_empty_table_grower();
        let result = grower.extrapolate_one_internal();
        // Should return None since there are no existing corners to extrapolate from
        assert!(result.is_none());
    }

    #[test]
    fn test_table_completer_bounds_checking() {
        let grower = create_test_table_grower();

        // Test various boundary conditions
        assert!(grower.in_bounds(Coord::new(0, 0)));
        assert!(grower.in_bounds(Coord::new(3, 2))); // width-1, height-1
        assert!(!grower.in_bounds(Coord::new(4, 0))); // width
        assert!(!grower.in_bounds(Coord::new(0, 3))); // height
    }

    #[test]
    fn test_parallelogram_extrapolate_single_l_shape() {
        // 3x3 grid with 3 corners forming one L-shape for (1,1)
        //  x . .
        //  . ? .
        //  . . .
        // plus (1,0) and (0,1) to form the L at dist=1 for (1,1)
        let mut corners = vec![vec![None; 3]; 3];
        corners[0][0] = Some(Point(10, 10)); // (0,0) = diagonal
        corners[0][1] = Some(Point(30, 12)); // (1,0) = horizontal arm
        corners[1][0] = Some(Point(8, 30)); // (0,1) = vertical arm

        let grower = TableGrower {
            corners,
            columns: 3,
            edge: EdgeQueue::new(),
            search_region: 10,
            distance_penalty: 0.5,
            cached_weights: vec![1.0f32; 100],
            cached_weights_region: 10,
            cached_weights_distance_penalty: 0.5,
            column_widths: vec![4; 2],
            row_heights: vec![4; 2],
            look_distance: 3,
            grow_threshold: 1.0,
            skip_astar_threshold: 0.7,
            min_row_count: 2,
            cuts: 0,
            cut_fraction: 0.1,
            image_width: 1000,
            image_height: 1000,
            #[cfg(feature = "debug-tools")]
            rec: start_rerun(),
        };

        // (1,1) should be predicted as P(1,0) + P(0,1) - P(0,0) = (30,12) + (8,30) - (10,10) = (28, 32)
        let result = grower.parallelogram_extrapolate(Coord::new(1, 1));
        assert_eq!(result, Some(Point(28, 32)));
    }

    #[test]
    fn test_parallelogram_extrapolate_multiple_l_shapes() {
        // 3x3 grid with all cells filled except center — a slightly warped grid
        //  x x x
        //  x ? x
        //  x x x
        let mut corners = vec![vec![None; 3]; 3];
        corners[0][0] = Some(Point(10, 10));
        corners[0][1] = Some(Point(30, 11));
        corners[0][2] = Some(Point(50, 12));
        corners[1][0] = Some(Point(9, 30));
        // corners[1][1] = missing — the target
        corners[1][2] = Some(Point(49, 32));
        corners[2][0] = Some(Point(8, 50));
        corners[2][1] = Some(Point(28, 51));
        corners[2][2] = Some(Point(48, 52));

        let grower = TableGrower {
            corners,
            columns: 3,
            edge: EdgeQueue::new(),
            search_region: 10,
            distance_penalty: 0.5,
            cached_weights: vec![1.0f32; 100],
            cached_weights_region: 10,
            cached_weights_distance_penalty: 0.5,
            column_widths: vec![4; 2],
            row_heights: vec![4; 2],
            look_distance: 3,
            grow_threshold: 1.0,
            skip_astar_threshold: 0.7,
            min_row_count: 2,
            cuts: 0,
            cut_fraction: 0.1,
            image_width: 1000,
            image_height: 1000,
            #[cfg(feature = "debug-tools")]
            rec: start_rerun(),
        };

        // All 4 L-shapes at dist=1 predict (29, 31):
        //   P(0,1)+P(1,0)-P(0,0) = (9,30)+(30,11)-(10,10) = (29,31)
        //   P(2,1)+P(1,0)-P(2,0) = (49,32)+(30,11)-(50,12) = (29,31)
        //   P(0,1)+P(1,2)-P(0,2) = (9,30)+(28,51)-(8,50) = (29,31)
        //   P(2,1)+P(1,2)-P(2,2) = (49,32)+(28,51)-(48,52) = (29,31)
        let result = grower.parallelogram_extrapolate(Coord::new(1, 1));
        assert_eq!(result, Some(Point(29, 31)));
    }

    #[test]
    fn test_parallelogram_extrapolate_no_l_shapes() {
        // Only diagonal corners filled — no L-shape arms exist
        //  x . x
        //  . ? .
        //  x . x
        let mut corners = vec![vec![None; 3]; 3];
        corners[0][0] = Some(Point(10, 10));
        corners[0][2] = Some(Point(50, 12));
        corners[2][0] = Some(Point(8, 50));
        corners[2][2] = Some(Point(48, 52));

        let grower = TableGrower {
            corners,
            columns: 3,
            edge: EdgeQueue::new(),
            search_region: 10,
            distance_penalty: 0.5,
            cached_weights: vec![1.0f32; 100],
            cached_weights_region: 10,
            cached_weights_distance_penalty: 0.5,
            column_widths: vec![4; 2],
            row_heights: vec![4; 2],
            look_distance: 3,
            grow_threshold: 1.0,
            skip_astar_threshold: 0.7,
            min_row_count: 2,
            cuts: 0,
            cut_fraction: 0.1,
            image_width: 1000,
            image_height: 1000,
            #[cfg(feature = "debug-tools")]
            rec: start_rerun(),
        };

        // No L-shapes available for (1,1) — arms at (0,1),(2,1),(1,0),(1,2) are all empty
        let result = grower.parallelogram_extrapolate(Coord::new(1, 1));
        assert!(result.is_none());
    }
}
