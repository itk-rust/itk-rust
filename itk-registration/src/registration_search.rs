//! Optimizers that implement published algorithms rather than ITK's iterates:
//! downhill simplex, limited-memory BFGS, Powell's method, and a (1+1)
//! evolution strategy.

use itk_core::{Error, Result};

use crate::registration_optimizer::{Objective, OptimizationResult, StopCondition};

/// The most parameters for the searches that hold a matrix of their square.
const DENSE_LIMIT: usize = 4096;

fn value_at(objective: &mut dyn Objective, position: &[f64]) -> Result<f64> {
    objective.set_position(position)?;
    objective.value()
}

/// ITK's `AmoebaOptimizerv4`: the downhill simplex of Nelder and Mead, which
/// needs no derivative.
#[derive(Clone, Debug, PartialEq)]
pub struct AmoebaOptimizer {
    /// The edge of the first simplex along each parameter; when empty, ITK's
    /// automatic choice of 5% of each parameter, or 0.00025 for a zero one.
    pub initial_simplex_delta: Vec<f64>,
    /// The simplex is small enough when no corner differs from the best by
    /// more than this in any parameter.
    pub parameters_convergence_tolerance: f64,
    /// And no value differs from the best by more than this.
    pub function_convergence_tolerance: f64,
    /// The most evaluations.
    pub number_of_iterations: usize,
}

impl Default for AmoebaOptimizer {
    /// ITK's defaults.
    fn default() -> Self {
        Self {
            initial_simplex_delta: Vec::new(),
            parameters_convergence_tolerance: 1e-8,
            function_convergence_tolerance: 1e-4,
            number_of_iterations: 500,
        }
    }
}

impl AmoebaOptimizer {
    /// Minimizes the objective.
    ///
    /// # Errors
    ///
    /// If the objective cannot be evaluated at the start or the settings do
    /// not match it.
    pub fn optimize(&self, objective: &mut dyn Objective) -> Result<OptimizationResult> {
        let start = objective.position();
        let n = start.len();
        if n > DENSE_LIMIT {
            return Err(Error::unsupported("too many parameters for a simplex"));
        }
        if n == 0
            || !(self.initial_simplex_delta.is_empty() || self.initial_simplex_delta.len() == n)
        {
            return Err(Error::invalid("the simplex does not match the parameters"));
        }
        let mut evaluations = 1usize;
        let first = value_at(objective, &start)?;
        // A trial point where the function cannot be evaluated is a bad one.
        let mut at = |p: &[f64]| {
            evaluations += 1;
            value_at(objective, p).unwrap_or(f64::INFINITY)
        };
        let mut simplex = vec![(first, start.clone())];
        for i in 0..n {
            let delta = match self.initial_simplex_delta.get(i) {
                Some(&d) => d,
                None if start[i] != 0.0 => 0.05 * start[i],
                None => 0.00025,
            };
            let mut p = start.clone();
            p[i] += delta;
            simplex.push((at(&p), p));
        }
        let mut count = simplex.len();
        let stop = loop {
            simplex.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (best, worst) = (simplex[0].0, simplex[n].0);
            let spread = simplex[1..]
                .iter()
                .flat_map(|(_, p)| p.iter().zip(&simplex[0].1).map(|(a, b)| (a - b).abs()))
                .fold(0.0, f64::max);
            if spread <= self.parameters_convergence_tolerance
                && worst - best <= self.function_convergence_tolerance
            {
                break StopCondition::Converged;
            }
            if count >= self.number_of_iterations {
                break StopCondition::MaximumNumberOfIterations;
            }
            let centroid: Vec<f64> = (0..n)
                .map(|i| simplex[..n].iter().map(|(_, p)| p[i]).sum::<f64>() / n as f64)
                .collect();
            let along = |t: f64, from: &[f64]| -> Vec<f64> {
                centroid
                    .iter()
                    .zip(from)
                    .map(|(c, w)| c + t * (w - c))
                    .collect()
            };
            let reflected = along(-1.0, &simplex[n].1);
            let reflected_value = at(&reflected);
            count += 1;
            if reflected_value < best {
                let expanded = along(-2.0, &simplex[n].1);
                let expanded_value = at(&expanded);
                count += 1;
                simplex[n] = if expanded_value < reflected_value {
                    (expanded_value, expanded)
                } else {
                    (reflected_value, reflected)
                };
            } else if reflected_value < simplex[n - 1].0 {
                simplex[n] = (reflected_value, reflected);
            } else {
                let outside = reflected_value < worst;
                let contracted = along(if outside { -0.5 } else { 0.5 }, &simplex[n].1);
                let contracted_value = at(&contracted);
                count += 1;
                if contracted_value < worst.min(reflected_value) {
                    simplex[n] = (contracted_value, contracted);
                } else {
                    let origin = simplex[0].1.clone();
                    for (value, p) in &mut simplex[1..] {
                        for (v, o) in p.iter_mut().zip(&origin) {
                            *v = o + 0.5 * (*v - o);
                        }
                        *value = at(p);
                        count += 1;
                    }
                }
            }
        };
        simplex.sort_by(|a, b| a.0.total_cmp(&b.0));
        objective.set_position(&simplex[0].1)?;
        Ok(OptimizationResult {
            position: simplex[0].1.clone(),
            value: simplex[0].0,
            iterations: evaluations,
            stop,
        })
    }
}

/// Limited-memory BFGS with a backtracking line search, for the problems of
/// ITK's `LBFGSOptimizerv4` and `LBFGS2Optimizerv4`. There are no bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct LbfgsOptimizer {
    /// The most steps.
    pub number_of_iterations: usize,
    /// Stop when the scaled gradient is shorter than this times the larger of
    /// one and the scaled position.
    pub gradient_convergence_tolerance: f64,
    /// Past steps remembered.
    pub memory: usize,
    /// Per parameter: a change of one in parameter `i` counts as a distance of
    /// `sqrt(scales[i])`. Estimated by the objective when `None`.
    pub scales: Option<Vec<f64>>,
}

impl Default for LbfgsOptimizer {
    fn default() -> Self {
        Self {
            number_of_iterations: 200,
            gradient_convergence_tolerance: 1e-8,
            memory: 8,
            scales: None,
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

impl LbfgsOptimizer {
    /// Minimizes the objective.
    ///
    /// # Errors
    ///
    /// If the objective cannot be evaluated at the start or the settings do
    /// not match it.
    pub fn optimize(&self, objective: &mut dyn Objective) -> Result<OptimizationResult> {
        let start = objective.position();
        let n = start.len();
        let scales = match &self.scales {
            Some(s) => s.clone(),
            None => objective.estimate_scales()?.unwrap_or_else(|| vec![1.0; n]),
        };
        if scales.len() != n || !scales.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(Error::invalid(
                "scales must be positive, one for each parameter",
            ));
        }
        // Work in variables u = position * unit, where distances are alike.
        let unit: Vec<f64> = scales.iter().map(|s| s.sqrt()).collect();
        let mut x: Vec<f64> = start.iter().zip(&unit).map(|(p, u)| p * u).collect();
        let mut evaluate = |x: &[f64]| -> Result<(f64, Vec<f64>)> {
            let p: Vec<f64> = x.iter().zip(&unit).map(|(x, u)| x / u).collect();
            objective.set_position(&p)?;
            let (value, direction) = objective.evaluate()?;
            // The gradient with respect to u.
            Ok((
                value,
                direction.iter().zip(&unit).map(|(d, u)| -d / u).collect(),
            ))
        };
        let (mut value, mut gradient) = evaluate(&x)?;
        let mut history: std::collections::VecDeque<(Vec<f64>, Vec<f64>, f64)> =
            std::collections::VecDeque::new();
        let mut iterations = 0;
        let stop = loop {
            let size = dot(&gradient, &gradient).sqrt();
            if size <= self.gradient_convergence_tolerance * dot(&x, &x).sqrt().max(1.0) {
                break StopCondition::GradientMagnitudeTolerance;
            }
            if iterations >= self.number_of_iterations {
                break StopCondition::MaximumNumberOfIterations;
            }
            // The two-loop recursion for the quasi-Newton direction.
            let mut q = gradient.clone();
            let mut alphas = Vec::with_capacity(history.len());
            for (s, y, rho) in history.iter().rev() {
                let alpha = rho * dot(s, &q);
                for (q, y) in q.iter_mut().zip(y) {
                    *q -= alpha * y;
                }
                alphas.push(alpha);
            }
            let first = match history.back() {
                Some((s, y, _)) => dot(s, y) / dot(y, y),
                // The first step moves one unit.
                None => 1.0 / size,
            };
            for q in &mut q {
                *q *= first;
            }
            for ((s, y, rho), alpha) in history.iter().zip(alphas.into_iter().rev()) {
                let beta = rho * dot(y, &q);
                for (q, s) in q.iter_mut().zip(s) {
                    *q += (alpha - beta) * s;
                }
            }
            let mut direction: Vec<f64> = q.iter().map(|q| -q).collect();
            let mut slope = dot(&direction, &gradient);
            if slope.is_nan() || slope >= 0.0 {
                history.clear();
                direction = gradient.iter().map(|g| -g / size).collect();
                slope = -size;
            }
            // Bisect until the value falls enough and the slope has eased.
            let (mut low, mut high, mut step) = (0.0, f64::INFINITY, 1.0);
            let mut accepted = None;
            for _ in 0..40 {
                let trial: Vec<f64> = x
                    .iter()
                    .zip(&direction)
                    .map(|(x, d)| x + step * d)
                    .collect();
                match evaluate(&trial) {
                    Ok((v, g)) if v <= value + 1e-4 * step * slope => {
                        let turned = dot(&g, &direction);
                        accepted = Some((trial, v, g));
                        if turned >= 0.9 * slope {
                            break;
                        }
                        low = step;
                    }
                    _ => high = step,
                }
                step = if high.is_finite() {
                    (low + high) / 2.0
                } else {
                    2.0 * step
                };
            }
            let Some((next, next_value, next_gradient)) = accepted else {
                break StopCondition::StepTooSmall;
            };
            let s: Vec<f64> = next.iter().zip(&x).map(|(a, b)| a - b).collect();
            let y: Vec<f64> = next_gradient
                .iter()
                .zip(&gradient)
                .map(|(a, b)| a - b)
                .collect();
            let curvature = dot(&s, &y);
            if curvature > 1e-12 * dot(&y, &y) {
                history.push_back((s, y, 1.0 / curvature));
                if history.len() > self.memory.max(1) {
                    history.pop_front();
                }
            }
            x = next;
            value = next_value;
            gradient = next_gradient;
            iterations += 1;
        };
        let position: Vec<f64> = x.iter().zip(&unit).map(|(x, u)| x / u).collect();
        objective.set_position(&position)?;
        Ok(OptimizationResult {
            position,
            value,
            iterations,
            stop,
        })
    }
}

/// ITK's `PowellOptimizerv4`: line minimizations along a set of directions
/// that is revised after each round, without derivatives. The iterates and the
/// default settings are not ITK's.
#[derive(Clone, Debug, PartialEq)]
pub struct PowellOptimizer {
    /// The first step of a line search.
    pub step_length: f64,
    /// A line search stops when its bracket is this small.
    pub step_tolerance: f64,
    /// Stop when a round improves the value by less than this.
    pub value_tolerance: f64,
    /// The most rounds.
    pub number_of_iterations: usize,
    /// The most steps of one line search.
    pub maximum_line_iterations: usize,
    /// Per parameter multipliers of the step; ones when empty.
    pub scales: Vec<f64>,
}

impl Default for PowellOptimizer {
    fn default() -> Self {
        Self {
            step_length: 1.0,
            step_tolerance: 1e-5,
            value_tolerance: 1e-8,
            number_of_iterations: 100,
            maximum_line_iterations: 100,
            scales: Vec::new(),
        }
    }
}

#[allow(clippy::approx_constant, reason = "the standard library's is newer")]
const GOLDEN: f64 = 1.618_033_988_749_895;

impl PowellOptimizer {
    /// The distance along a direction with the least value, and that value.
    fn line(
        &self,
        objective: &mut dyn Objective,
        from: &[f64],
        direction: &[f64],
        value: f64,
    ) -> (f64, f64) {
        let mut at = |t: f64| {
            let p: Vec<f64> = from.iter().zip(direction).map(|(p, d)| p + t * d).collect();
            value_at(objective, &p).unwrap_or(f64::INFINITY)
        };
        // Bracket a minimum, downhill from the start.
        let (mut a, mut b) = (0.0, self.step_length);
        let (mut fa, mut fb) = (value, at(b));
        if fb > fa {
            (a, b) = (b, a);
            (fa, fb) = (fb, fa);
        }
        let mut c = b + GOLDEN * (b - a);
        let mut fc = at(c);
        for _ in 0..self.maximum_line_iterations {
            if fc >= fb {
                break;
            }
            (a, b) = (b, c);
            (fa, fb) = (fb, fc);
            c = b + GOLDEN * (b - a);
            fc = at(c);
        }
        let _ = fa;
        // Golden section within it.
        for _ in 0..self.maximum_line_iterations {
            if (c - a).abs() <= self.step_tolerance * self.step_length.abs() {
                break;
            }
            let right = (c - b).abs() > (b - a).abs();
            let x = if right {
                b + (2.0 - GOLDEN) * (c - b)
            } else {
                b - (2.0 - GOLDEN) * (b - a)
            };
            let fx = at(x);
            if fx < fb {
                if right {
                    a = b;
                } else {
                    c = b;
                }
                b = x;
                fb = fx;
            } else if right {
                c = x;
            } else {
                a = x;
            }
        }
        (b, fb)
    }

    /// Minimizes the objective.
    ///
    /// # Errors
    ///
    /// If the objective cannot be evaluated at the start or the settings do
    /// not match it.
    pub fn optimize(&self, objective: &mut dyn Objective) -> Result<OptimizationResult> {
        let mut position = objective.position();
        let n = position.len();
        if n > DENSE_LIMIT {
            return Err(Error::unsupported(
                "too many parameters for Powell's method",
            ));
        }
        if !(self.scales.is_empty() || self.scales.len() == n) {
            return Err(Error::invalid("the scales do not match the parameters"));
        }
        let mut directions: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut d = vec![0.0; n];
                d[i] = self.scales.get(i).copied().unwrap_or(1.0);
                d
            })
            .collect();
        let mut value = value_at(objective, &position)?;
        let mut iterations = 0;
        let stop = loop {
            if iterations >= self.number_of_iterations {
                break StopCondition::MaximumNumberOfIterations;
            }
            iterations += 1;
            let (origin, before) = (position.clone(), value);
            let (mut largest, mut drop) = (0, 0.0);
            for (k, direction) in directions.iter().enumerate() {
                let old = value;
                let (t, v) = self.line(objective, &position, direction, value);
                if v < value {
                    for (p, d) in position.iter_mut().zip(direction) {
                        *p += t * d;
                    }
                    value = v;
                }
                if old - value > drop {
                    (largest, drop) = (k, old - value);
                }
            }
            if before - value <= self.value_tolerance {
                break StopCondition::Converged;
            }
            // Try the direction of the whole round.
            let round: Vec<f64> = position.iter().zip(&origin).map(|(a, b)| a - b).collect();
            let length = dot(&round, &round).sqrt();
            if length > 0.0 {
                let round: Vec<f64> = round.iter().map(|v| v / length).collect();
                let (t, v) = self.line(objective, &position, &round, value);
                if v < value {
                    for (p, d) in position.iter_mut().zip(&round) {
                        *p += t * d;
                    }
                    value = v;
                    directions[largest] = round;
                }
            }
        };
        objective.set_position(&position)?;
        Ok(OptimizationResult {
            position,
            value,
            iterations,
            stop,
        })
    }
}

/// ITK's `OnePlusOneEvolutionaryOptimizerv4` (Styner and Gerig): a random
/// normal step is kept when it improves, and the search widens after a success
/// and narrows after a failure. The random numbers differ from ITK's.
#[derive(Clone, Debug, PartialEq)]
pub struct OnePlusOneEvolutionaryOptimizer {
    /// The first standard deviation of a step.
    pub initial_radius: f64,
    /// Widens the search after a success.
    pub growth_factor: f64,
    /// Narrows it after a failure.
    pub shrink_factor: f64,
    /// Stop when the search is this narrow.
    pub epsilon: f64,
    /// The most trials.
    pub number_of_iterations: usize,
    /// Per parameter multipliers of the step; ones when empty.
    pub scales: Vec<f64>,
    /// Equal seeds give equal searches.
    pub seed: u64,
}

impl Default for OnePlusOneEvolutionaryOptimizer {
    fn default() -> Self {
        Self {
            initial_radius: 1.01,
            growth_factor: 1.05,
            shrink_factor: 1.05f64.powf(-0.25),
            epsilon: 1.5e-4,
            number_of_iterations: 100,
            scales: Vec::new(),
            seed: 1,
        }
    }
}

/// SplitMix64.
pub(crate) fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Uniform in (0, 1).
pub(crate) fn uniform(state: &mut u64) -> f64 {
    ((random(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(state: &mut u64) -> f64 {
    let (a, b) = (uniform(state), uniform(state));
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

impl OnePlusOneEvolutionaryOptimizer {
    /// Minimizes the objective.
    ///
    /// # Errors
    ///
    /// If the objective cannot be evaluated at the start or the settings do
    /// not match it.
    pub fn optimize(&self, objective: &mut dyn Objective) -> Result<OptimizationResult> {
        let mut position = objective.position();
        let n = position.len();
        if n > DENSE_LIMIT {
            return Err(Error::unsupported("too many parameters for this search"));
        }
        if n == 0 || !(self.scales.is_empty() || self.scales.len() == n) {
            return Err(Error::invalid("the scales do not match the parameters"));
        }
        if !(self.initial_radius > 0.0 && self.growth_factor > 0.0 && self.shrink_factor > 0.0) {
            return Err(Error::invalid("radius and factors must be positive"));
        }
        // The search matrix A: a step is A times a standard normal vector.
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = self.initial_radius * self.scales.get(i).copied().unwrap_or(1.0);
        }
        let mut state = self.seed;
        let mut value = value_at(objective, &position)?;
        let mut iterations = 0;
        let stop = loop {
            if iterations >= self.number_of_iterations {
                break StopCondition::MaximumNumberOfIterations;
            }
            let frobenius = a.iter().map(|v| v * v).sum::<f64>().sqrt();
            if frobenius <= self.epsilon {
                break StopCondition::StepTooSmall;
            }
            iterations += 1;
            let z: Vec<f64> = (0..n).map(|_| normal(&mut state)).collect();
            let step: Vec<f64> = a.chunks(n).map(|row| dot(row, &z)).collect();
            let trial: Vec<f64> = position.iter().zip(&step).map(|(p, s)| p + s).collect();
            let trial_value = value_at(objective, &trial).unwrap_or(f64::INFINITY);
            let factor = if trial_value < value {
                position = trial;
                value = trial_value;
                self.growth_factor
            } else {
                self.shrink_factor
            };
            // Stretch the search along the step just tried.
            let length = dot(&z, &z);
            if length > 0.0 {
                for (row, s) in a.chunks_mut(n).zip(&step) {
                    for (v, z) in row.iter_mut().zip(&z) {
                        *v += (factor - 1.0) * s * z / length;
                    }
                }
            }
        };
        objective.set_position(&position)?;
        Ok(OptimizationResult {
            position,
            value,
            iterations,
            stop,
        })
    }
}
