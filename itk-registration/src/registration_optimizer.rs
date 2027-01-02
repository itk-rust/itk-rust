//! Optimizers, after ITK's `Optimizersv4`.
//!
//! An optimizer minimizes an [`Objective`]: either a metric and a transform
//! ([`MetricObjective`]) or any function ([`FunctionObjective`]). As in ITK's
//! v4 framework, an objective reports the **direction of descent** (the negated
//! gradient), and optimizers add a positive multiple of it.
//!
//! [`GradientDescentOptimizer`], [`RegularStepGradientDescentOptimizer`], and
//! [`ExhaustiveOptimizer`] follow ITK's iterations step for step. The others
//! implement the published algorithm; their iterates differ from ITK's, which
//! wraps other libraries, but they seek the same minima.

use itk_core::registration_transform::ParametricTransform;
use itk_core::{Error, Geometry, MAX_DIM, Point, Result};

use crate::registration_metric::ImageToImageMetric;

/// A function of parameters to be minimized.
pub trait Objective {
    /// The current parameters.
    fn position(&self) -> Vec<f64>;

    /// Moves to new parameters.
    ///
    /// # Errors
    ///
    /// If the parameters are not usable.
    fn set_position(&mut self, position: &[f64]) -> Result<()>;

    /// The value and the direction of descent at the current parameters.
    ///
    /// # Errors
    ///
    /// If the function cannot be evaluated there.
    fn evaluate(&mut self) -> Result<(f64, Vec<f64>)>;

    /// The value at the current parameters.
    ///
    /// # Errors
    ///
    /// As [`Objective::evaluate`].
    fn value(&mut self) -> Result<f64> {
        Ok(self.evaluate()?.0)
    }

    /// Moves by `factor * step`.
    ///
    /// # Errors
    ///
    /// As [`Objective::set_position`].
    fn advance(&mut self, step: &[f64], factor: f64) -> Result<()> {
        let mut p = self.position();
        for (p, s) in p.iter_mut().zip(step) {
            *p += factor * s;
        }
        self.set_position(&p)
    }

    /// How much each parameter should be damped, if the objective can tell;
    /// ITK's `EstimateScales`.
    ///
    /// # Errors
    ///
    /// If the estimate cannot be made.
    fn estimate_scales(&mut self) -> Result<Option<Vec<f64>>> {
        Ok(None)
    }

    /// How far a step of the parameters moves, if the objective can tell;
    /// ITK's `EstimateStepScale`.
    ///
    /// # Errors
    ///
    /// If the estimate cannot be made.
    fn estimate_step_scale(&mut self, _step: &[f64]) -> Result<Option<f64>> {
        Ok(None)
    }

    /// The largest step to take when estimating the learning rate.
    fn maximum_step_size(&self) -> f64 {
        1.0
    }
}

/// Any function, given with its gradient.
pub struct FunctionObjective<F: FnMut(&[f64]) -> (f64, Vec<f64>)> {
    position: Vec<f64>,
    function: F,
}

impl<F: FnMut(&[f64]) -> (f64, Vec<f64>)> FunctionObjective<F> {
    /// `function` returns the value and the **gradient** at a point.
    pub fn new(start: &[f64], function: F) -> Self {
        Self {
            position: start.to_vec(),
            function,
        }
    }
}

impl<F: FnMut(&[f64]) -> (f64, Vec<f64>)> Objective for FunctionObjective<F> {
    fn position(&self) -> Vec<f64> {
        self.position.clone()
    }

    fn set_position(&mut self, position: &[f64]) -> Result<()> {
        if position.len() != self.position.len() {
            return Err(Error::invalid("wrong number of parameters"));
        }
        self.position.copy_from_slice(position);
        Ok(())
    }

    fn evaluate(&mut self) -> Result<(f64, Vec<f64>)> {
        let (value, gradient) = (self.function)(&self.position);
        if gradient.len() != self.position.len() {
            return Err(Error::invalid("the gradient has the wrong length"));
        }
        if !value.is_finite() || !gradient.iter().all(|v| v.is_finite()) {
            return Err(Error::invalid("the function is not finite"));
        }
        Ok((value, gradient.iter().map(|g| -g).collect()))
    }
}

/// How parameter scales and step sizes are measured, as ITK's
/// `RegistrationParameterScalesEstimator` subclasses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScalesEstimator {
    /// `RegistrationParameterScalesFromPhysicalShift`: millimetres a parameter
    /// moves the corners of the virtual domain.
    #[default]
    PhysicalShift,
    /// `RegistrationParameterScalesFromIndexShift`: the same in pixels of the
    /// moving image.
    IndexShift,
    /// `RegistrationParameterScalesFromJacobian`: the mean squared length of
    /// the Jacobian columns.
    Jacobian,
}

/// ITK's `SmallParameterVariation`.
const SMALL: f64 = 0.01;

/// A metric as a function of its moving transform's parameters.
pub struct MetricObjective<'a> {
    metric: &'a ImageToImageMetric,
    transform: &'a mut dyn ParametricTransform,
    estimator: ScalesEstimator,
    moving_geometry: Option<Geometry>,
}

impl<'a> MetricObjective<'a> {
    /// The objective; `transform` is changed by the optimizer.
    pub fn new(
        metric: &'a ImageToImageMetric,
        transform: &'a mut dyn ParametricTransform,
        estimator: ScalesEstimator,
    ) -> Self {
        Self {
            metric,
            transform,
            estimator,
            moving_geometry: None,
        }
    }

    /// The points shifts are measured at: the corners of the virtual domain,
    /// or for transforms with many parameters a regular subset of its pixels.
    /// ITK samples those at random instead.
    fn sample_points(&self) -> Vec<Point> {
        let g = self.metric.virtual_domain();
        let ndim = g.ndim();
        if self.transform.as_affine().is_some() {
            return (0..1usize << ndim)
                .map(|k| {
                    let mut index = [0.0; MAX_DIM];
                    for (a, i) in index.iter_mut().enumerate().take(ndim) {
                        if k >> a & 1 == 1 {
                            *i = (g.size()[a] - 1) as f64;
                        }
                    }
                    g.index_to_point(&index)
                })
                .collect();
        }
        let stride = g.len().div_ceil(2000);
        (0..g.len())
            .step_by(stride)
            .map(|k| g.point_of(k))
            .collect()
    }

    /// The largest shift a change of the parameters makes, measured as the
    /// estimator does.
    fn shifts(&mut self, points: &[Point], delta: &[f64]) -> Result<f64> {
        let before: Vec<Point> = points
            .iter()
            .map(|p| self.transform.transform_point(p))
            .collect();
        let saved = self.transform.parameters();
        self.transform.update_parameters(delta, 1.0)?;
        let mut largest = 0.0f64;
        for (p, old) in points.iter().zip(before) {
            let mut new = self.transform.transform_point(p);
            let mut old = old;
            if let (ScalesEstimator::IndexShift, Some(g)) = (self.estimator, &self.moving_geometry)
            {
                new = g.point_to_index(&new);
                old = g.point_to_index(&old);
            }
            let square: f64 = (0..self.transform.ndim())
                .map(|a| (new[a] - old[a]).powi(2))
                .sum();
            largest = largest.max(square.sqrt());
        }
        self.transform.set_parameters(&saved)?;
        Ok(largest)
    }

    /// Measures index shifts in the pixels of this grid.
    pub fn set_moving_geometry(&mut self, geometry: Geometry) {
        self.moving_geometry = Some(geometry);
    }

    fn column_lengths(&self, points: &[Point], step: Option<&[f64]>) -> Vec<f64> {
        let n = self.transform.number_of_parameters();
        let ndim = self.transform.ndim();
        let mut out = vec![0.0; if step.is_some() { 1 } else { n }];
        let mut column = Vec::new();
        for p in points {
            self.transform.jacobian(p, &mut column);
            match step {
                Some(step) => {
                    let mut sum = [0.0; MAX_DIM];
                    for (j, v) in &column {
                        for a in 0..ndim {
                            sum[a] += v[a] * step[*j];
                        }
                    }
                    out[0] += sum.iter().map(|v| v * v).sum::<f64>().sqrt();
                }
                None => {
                    for (j, v) in &column {
                        out[*j] += v.iter().map(|v| v * v).sum::<f64>();
                    }
                }
            }
        }
        for v in &mut out {
            *v /= points.len() as f64;
        }
        out
    }
}

impl Objective for MetricObjective<'_> {
    fn position(&self) -> Vec<f64> {
        self.transform.parameters()
    }

    fn set_position(&mut self, position: &[f64]) -> Result<()> {
        self.transform.set_parameters(position)
    }

    fn evaluate(&mut self) -> Result<(f64, Vec<f64>)> {
        let result = self.metric.value_and_derivative(self.transform)?;
        Ok((result.value, result.derivative))
    }

    fn value(&mut self) -> Result<f64> {
        self.metric.value(self.transform)
    }

    fn advance(&mut self, step: &[f64], factor: f64) -> Result<()> {
        self.transform.update_parameters(step, factor)
    }

    fn estimate_scales(&mut self) -> Result<Option<Vec<f64>>> {
        let n = self.transform.number_of_parameters();
        // A displacement field's parameters are all alike.
        if self.transform.has_local_support() {
            return Ok(Some(vec![1.0; n]));
        }
        let points = self.sample_points();
        if self.estimator == ScalesEstimator::Jacobian {
            return Ok(Some(
                self.column_lengths(&points, None)
                    .into_iter()
                    .map(|v| if v > f64::EPSILON { v } else { 1.0 })
                    .collect(),
            ));
        }
        if n > 4096 {
            return Err(Error::unsupported(
                "estimating the scales of this many parameters; set them instead",
            ));
        }
        let mut shifts = vec![0.0; n];
        let mut delta = vec![0.0; n];
        for (i, shift) in shifts.iter_mut().enumerate() {
            delta[i] = SMALL;
            *shift = self.shifts(&points, &delta)?;
            delta[i] = 0.0;
        }
        let smallest = shifts
            .iter()
            .copied()
            .filter(|&s| s > f64::EPSILON)
            .fold(f64::INFINITY, f64::min);
        if !smallest.is_finite() {
            return Ok(Some(vec![1.0; n]));
        }
        Ok(Some(
            shifts
                .into_iter()
                .map(|s| if s > f64::EPSILON { s } else { smallest })
                .map(|s| (s / SMALL).powi(2))
                .collect(),
        ))
    }

    fn estimate_step_scale(&mut self, step: &[f64]) -> Result<Option<f64>> {
        let largest = step.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if largest.is_nan() || largest <= f64::EPSILON {
            return Ok(Some(0.0));
        }
        if self.transform.has_local_support() {
            // The longest displacement in the step.
            let n = self.transform.ndim();
            let longest = step
                .chunks(n)
                .map(|v| v.iter().map(|v| v * v).sum::<f64>())
                .fold(0.0, f64::max);
            return Ok(Some(longest.sqrt()));
        }
        let points = self.sample_points();
        if self.estimator == ScalesEstimator::Jacobian {
            return Ok(Some(self.column_lengths(&points, Some(step))[0]));
        }
        // Measure a small step and scale up, so that rotations stay linear.
        let factor = SMALL / largest;
        let small: Vec<f64> = step.iter().map(|v| v * factor).collect();
        Ok(Some(self.shifts(&points, &small)? / factor))
    }

    /// The smallest spacing of the virtual domain.
    fn maximum_step_size(&self) -> f64 {
        self.metric
            .virtual_domain()
            .spacing()
            .iter()
            .copied()
            .fold(f64::MAX, f64::min)
    }
}

/// Why an optimizer stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopCondition {
    /// The number of iterations was reached.
    MaximumNumberOfIterations,
    /// The value stopped changing.
    Converged,
    /// The step fell below the minimum.
    StepTooSmall,
    /// The gradient fell below its tolerance.
    GradientMagnitudeTolerance,
    /// Every position was visited.
    Exhausted,
}

/// Where an optimizer ended.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizationResult {
    /// The parameters left in the objective.
    pub position: Vec<f64>,
    /// The value last computed; like ITK's `GetValue`, for the gradient
    /// optimizers this is the value before the final step.
    pub value: f64,
    /// Steps taken.
    pub iterations: usize,
    /// Why it stopped.
    pub stop: StopCondition,
}

/// ITK's `WindowConvergenceMonitoringFunction`: the slope of a line fitted to
/// the last values, each divided by the sum of all values seen.
struct Convergence {
    window: usize,
    values: std::collections::VecDeque<f64>,
    total: f64,
}

impl Convergence {
    fn new(window: usize) -> Self {
        Self {
            window,
            values: std::collections::VecDeque::new(),
            total: 0.0,
        }
    }

    /// Adds a value and returns the convergence value once the window is full.
    fn add(&mut self, value: f64) -> Option<f64> {
        self.total += value.abs();
        self.values.push_back(value);
        if self.values.len() > self.window {
            self.values.pop_front();
        }
        if self.window < 2 || self.values.len() < self.window || self.total == 0.0 {
            return None;
        }
        // The two control points of a one-span linear B-spline approximation
        // (Lee, Wolberg and Shin), with the last sample just inside the span.
        let (mut n0, mut d0, mut n1, mut d1) = (0.0, 0.0, 0.0, 0.0);
        for (i, v) in self.values.iter().enumerate() {
            let t = (i as f64 / (self.window - 1) as f64).min(1.0 - 1e-4);
            let (w0, w1) = (1.0 - t, t);
            let s = w0 * w0 + w1 * w1;
            let e = v / self.total;
            n0 += w0 * w0 * (w0 * e / s);
            d0 += w0 * w0;
            n1 += w1 * w1 * (w1 * e / s);
            d1 += w1 * w1;
        }
        Some(n0 / d0 - n1 / d1)
    }
}

/// A line search along the direction of descent at each iteration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineSearch {
    /// The smallest learning rate tried, as a multiple of the current one.
    pub lower_limit: f64,
    /// The largest, as a multiple of the current one.
    pub upper_limit: f64,
    /// When the bracket is this small, stop.
    pub epsilon: f64,
    /// The deepest the search goes.
    pub maximum_iterations: usize,
    /// Combine directions as Polak and Ribiere do, which makes this
    /// `ConjugateGradientLineSearchOptimizerv4`.
    pub conjugate: bool,
}

impl Default for LineSearch {
    /// ITK's defaults.
    fn default() -> Self {
        Self {
            lower_limit: 0.0,
            upper_limit: 5.0,
            epsilon: 0.01,
            maximum_iterations: 20,
            conjugate: false,
        }
    }
}

/// ITK's `GradientDescentOptimizerv4`, and with a [`LineSearch`] its
/// `GradientDescentLineSearchOptimizerv4` and
/// `ConjugateGradientLineSearchOptimizerv4`.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientDescentOptimizer {
    /// Multiplies the scaled direction. Replaced when estimated.
    pub learning_rate: f64,
    /// The most steps.
    pub number_of_iterations: usize,
    /// Stop when the convergence value falls to this.
    pub minimum_convergence_value: f64,
    /// How many values the convergence value looks at.
    pub convergence_window_size: usize,
    /// Divides the direction; estimated by the objective when `None`.
    pub scales: Option<Vec<f64>>,
    /// Set the learning rate at the first step so that it moves the largest
    /// step, as ITK's `DoEstimateLearningRateOnce`. Needs an objective that
    /// estimates step scales.
    pub estimate_learning_rate_once: bool,
    /// The same at every step.
    pub estimate_learning_rate_at_each_iteration: bool,
    /// The largest step when estimating; the objective's choice when zero.
    pub maximum_step_size: f64,
    /// Search along each direction.
    pub line_search: Option<LineSearch>,
}

impl Default for GradientDescentOptimizer {
    /// ITK's defaults.
    fn default() -> Self {
        Self {
            learning_rate: 1.0,
            number_of_iterations: 100,
            minimum_convergence_value: 1e-8,
            convergence_window_size: 50,
            scales: None,
            estimate_learning_rate_once: true,
            estimate_learning_rate_at_each_iteration: false,
            maximum_step_size: 0.0,
            line_search: None,
        }
    }
}

fn resolve_scales(given: Option<&Vec<f64>>, objective: &mut dyn Objective) -> Result<Vec<f64>> {
    let n = objective.position().len();
    let scales = match given {
        Some(s) => s.clone(),
        None => objective.estimate_scales()?.unwrap_or_else(|| vec![1.0; n]),
    };
    if scales.len() != n || !scales.iter().all(|s| s.is_finite() && *s > 0.0) {
        return Err(Error::invalid(
            "scales must be positive, one for each parameter",
        ));
    }
    Ok(scales)
}

impl GradientDescentOptimizer {
    /// Minimizes the objective.
    ///
    /// # Errors
    ///
    /// If the objective cannot be evaluated or the settings are unusable.
    pub fn optimize(&self, objective: &mut dyn Objective) -> Result<OptimizationResult> {
        let scales = resolve_scales(self.scales.as_ref(), objective)?;
        let maximum = if self.maximum_step_size > 0.0 {
            self.maximum_step_size
        } else {
            objective.maximum_step_size()
        };
        let mut monitor = Convergence::new(self.convergence_window_size);
        let mut learning_rate = self.learning_rate;
        let mut estimated = false;
        let mut previous: Option<(Vec<f64>, Vec<f64>)> = None;
        let mut value = f64::INFINITY;
        let mut iterations = 0;
        let stop = loop {
            if iterations >= self.number_of_iterations {
                break StopCondition::MaximumNumberOfIterations;
            }
            let (v, mut direction) = objective.evaluate()?;
            value = v;
            if monitor
                .add(value)
                .is_some_and(|c| c <= self.minimum_convergence_value)
            {
                break StopCondition::Converged;
            }
            for (d, s) in direction.iter_mut().zip(&scales) {
                *d /= s;
            }
            if self.line_search.is_some_and(|l| l.conjugate) {
                let conjugate = match &previous {
                    Some((last, combined)) => {
                        let denominator: f64 = last.iter().map(|v| v * v).sum();
                        let mut gamma = direction
                            .iter()
                            .zip(last)
                            .map(|(g, l)| (g - l) * g)
                            .sum::<f64>()
                            / denominator;
                        if !(0.0..=5.0).contains(&gamma) {
                            gamma = 0.0;
                        }
                        direction
                            .iter()
                            .zip(combined)
                            .map(|(g, c)| g + gamma * c)
                            .collect()
                    }
                    None => direction.clone(),
                };
                previous = Some((direction.clone(), conjugate.clone()));
                direction = conjugate;
            }
            if (self.estimate_learning_rate_at_each_iteration
                || (self.estimate_learning_rate_once && !estimated))
                && let Some(scale) = objective.estimate_step_scale(&direction)?
            {
                learning_rate = if scale <= f64::EPSILON {
                    1.0
                } else {
                    maximum / scale
                };
                estimated = true;
            }
            if let Some(search) = self.line_search {
                learning_rate = golden_section(objective, &direction, learning_rate, search)?;
            }
            objective.advance(&direction, learning_rate)?;
            iterations += 1;
        };
        Ok(OptimizationResult {
            position: objective.position(),
            value,
            iterations,
            stop,
        })
    }
}

/// The learning rate near `rate` that gives the lowest value along
/// `direction`, by golden section search. The objective is left where it was.
fn golden_section(
    objective: &mut dyn Objective,
    direction: &[f64],
    rate: f64,
    search: LineSearch,
) -> Result<f64> {
    let start = objective.position();
    let mut at = |x: f64| -> Result<f64> {
        objective.set_position(&start)?;
        objective.advance(direction, x)?;
        objective.value()
    };
    // ITK writes the golden ratio to seven figures, which shows in the result.
    #[allow(clippy::approx_constant, reason = "ITK's seven figures")]
    let resphi = 2.0 - 1.618_034;
    let (mut a, mut b, mut c) = (rate * search.lower_limit, rate, rate * search.upper_limit);
    let mut value_b = None;
    let mut result = None;
    for _ in 0..search.maximum_iterations {
        let x = if c - b > b - a {
            b + resphi * (c - b)
        } else {
            b - resphi * (b - a)
        };
        if (c - a).abs() < search.epsilon * (b.abs() + x.abs()) {
            result = Some((c + a) / 2.0);
            break;
        }
        let value_x = at(x)?;
        let current = match value_b {
            Some(v) => v,
            None => at(b)?,
        };
        if value_x < current {
            if c - b > b - a {
                a = b;
            } else {
                c = b;
            }
            b = x;
            value_b = Some(value_x);
        } else {
            if c - b > b - a {
                c = x;
            } else {
                a = x;
            }
            value_b = Some(current);
        }
    }
    let result = result.unwrap_or((c + a) / 2.0);
    objective.set_position(&start)?;
    Ok(result)
}

/// ITK's `RegularStepGradientDescentOptimizerv4`: steps of a set length along
/// the scaled direction, shortened whenever the direction turns back.
#[derive(Clone, Debug, PartialEq)]
pub struct RegularStepGradientDescentOptimizer {
    /// The first step length.
    pub learning_rate: f64,
    /// Stop when the step falls below this.
    pub minimum_step_length: f64,
    /// Multiplies the step each time the direction turns back.
    pub relaxation_factor: f64,
    /// Stop when the scaled direction is shorter than this.
    pub gradient_magnitude_tolerance: f64,
    /// The most steps.
    pub number_of_iterations: usize,
    /// Stop when the convergence value falls to this.
    pub minimum_convergence_value: f64,
    /// How many values the convergence value looks at.
    pub convergence_window_size: usize,
    /// Divides the direction; estimated by the objective when `None`.
    pub scales: Option<Vec<f64>>,
}

impl Default for RegularStepGradientDescentOptimizer {
    /// ITK's defaults.
    fn default() -> Self {
        Self {
            learning_rate: 1.0,
            minimum_step_length: 1e-4,
            relaxation_factor: 0.5,
            gradient_magnitude_tolerance: 1e-4,
            number_of_iterations: 100,
            minimum_convergence_value: 1e-8,
            convergence_window_size: 50,
            scales: None,
        }
    }
}

impl RegularStepGradientDescentOptimizer {
    /// Minimizes the objective.
    ///
    /// # Errors
    ///
    /// If the objective cannot be evaluated or the settings are unusable.
    pub fn optimize(&self, objective: &mut dyn Objective) -> Result<OptimizationResult> {
        if !(0.0..1.0).contains(&self.relaxation_factor) {
            return Err(Error::invalid("relaxation factor must be 0 up to 1"));
        }
        let scales = resolve_scales(self.scales.as_ref(), objective)?;
        let mut monitor = Convergence::new(self.convergence_window_size);
        let mut previous = vec![0.0; scales.len()];
        let mut relaxation = 1.0;
        let mut value = f64::INFINITY;
        let mut iterations = 0;
        let stop = loop {
            if iterations >= self.number_of_iterations {
                break StopCondition::MaximumNumberOfIterations;
            }
            let (v, mut direction) = objective.evaluate()?;
            value = v;
            if monitor
                .add(value)
                .is_some_and(|c| c <= self.minimum_convergence_value)
            {
                break StopCondition::Converged;
            }
            for (d, s) in direction.iter_mut().zip(&scales) {
                *d /= s;
            }
            let magnitude = direction.iter().map(|d| d * d).sum::<f64>().sqrt();
            // ITK counts the step it stops in, although nothing moves.
            if magnitude < self.gradient_magnitude_tolerance || magnitude == 0.0 {
                iterations += 1;
                break StopCondition::GradientMagnitudeTolerance;
            }
            // ITK 5.4 divides by the scales once more inside this product, and
            // so when it shortens the step depends on that; follow it.
            let turn: f64 = direction
                .iter()
                .zip(&previous)
                .zip(&scales)
                .map(|((a, b), s)| a * b / (s * s))
                .sum();
            if turn < 0.0 {
                relaxation *= self.relaxation_factor;
            }
            let step = relaxation * self.learning_rate;
            if step < self.minimum_step_length {
                iterations += 1;
                break StopCondition::StepTooSmall;
            }
            objective.advance(&direction, step / magnitude)?;
            previous = direction;
            iterations += 1;
        };
        Ok(OptimizationResult {
            position: objective.position(),
            value,
            iterations,
            stop,
        })
    }
}

/// ITK's `ExhaustiveOptimizerv4`: the value at every point of a grid centred on
/// the start. The objective is left at the best point; ITK leaves its
/// transform wherever the walk ended and reports the best position apart.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExhaustiveOptimizer {
    /// Steps to each side along every parameter.
    pub number_of_steps: Vec<usize>,
    /// The step, multiplied by each parameter's scale.
    pub step_length: f64,
    /// Per parameter multipliers of the step; ones when empty.
    pub scales: Vec<f64>,
}

/// What an exhaustive search saw.
#[derive(Clone, Debug, PartialEq)]
pub struct ExhaustiveResult {
    /// The smallest value.
    pub minimum: f64,
    /// Where it was first seen.
    pub minimum_position: Vec<f64>,
    /// The largest value.
    pub maximum: f64,
    /// Where it was first seen.
    pub maximum_position: Vec<f64>,
    /// Every value, the first parameter varying fastest.
    pub values: Vec<f64>,
}

impl ExhaustiveOptimizer {
    /// The most positions visited.
    const LIMIT: usize = 1 << 24;

    /// Visits the grid.
    ///
    /// # Errors
    ///
    /// If the settings do not match the parameters, there are more than 2^24
    /// positions, or the objective cannot be evaluated.
    pub fn optimize(&self, objective: &mut dyn Objective) -> Result<ExhaustiveResult> {
        let start = objective.position();
        let n = start.len();
        if self.number_of_steps.len() != n || !(self.scales.is_empty() || self.scales.len() == n) {
            return Err(Error::invalid(
                "the number of steps and scales must match the parameters",
            ));
        }
        let total = self
            .number_of_steps
            .iter()
            .try_fold(1usize, |t, &s| {
                s.checked_mul(2)
                    .and_then(|w| w.checked_add(1))
                    .and_then(|w| t.checked_mul(w))
            })
            .filter(|&t| t <= Self::LIMIT)
            .ok_or_else(|| Error::invalid("the search grid is too large"))?;
        let mut result = ExhaustiveResult {
            minimum: f64::INFINITY,
            minimum_position: start.clone(),
            maximum: f64::NEG_INFINITY,
            maximum_position: start.clone(),
            values: Vec::with_capacity(total),
        };
        let mut position = start.clone();
        for k in 0..total {
            let mut rest = k;
            for (i, p) in position.iter_mut().enumerate() {
                let width = 2 * self.number_of_steps[i] + 1;
                let offset = (rest % width) as f64 - self.number_of_steps[i] as f64;
                rest /= width;
                let scale = self.scales.get(i).copied().unwrap_or(1.0);
                *p = start[i] + offset * self.step_length * scale;
            }
            objective.set_position(&position)?;
            let value = objective.value()?;
            result.values.push(value);
            if value < result.minimum {
                result.minimum = value;
                result.minimum_position.clone_from(&position);
            }
            if value > result.maximum {
                result.maximum = value;
                result.maximum_position.clone_from(&position);
            }
        }
        objective.set_position(&result.minimum_position)?;
        Ok(result)
    }
}
