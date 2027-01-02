//! Intensity-based registration of two images of the same dimension.
//!
//! This is a compact form of ITK's registration framework: a linear transform,
//! a similarity metric, regular-step gradient descent, and a multi-resolution
//! pyramid. The result maps points of the fixed image to the moving image, so
//! it can be passed straight to `itk_filter::resample`.
//!
//! [`ImageRegistrationMethod`] is the fuller form, following ITK's v4
//! framework: Mattes mutual information and other metrics, any
//! [`ParametricTransform`](itk_core::registration_transform::ParametricTransform),
//! and a choice of optimizers.
//!
//! ```no_run
//! # fn load() -> itk_core::Image<f32> { unimplemented!() }
//! let (fixed, moving) = (load(), load());
//! let result = itk_registration::register(&fixed, &moving, &Default::default())?;
//! println!("{:?}", result.transform.parameters());
//! # Ok::<(), itk_core::Error>(())
//! ```

mod registration_method;
mod registration_metric;
mod registration_optimizer;
mod registration_search;
mod registration_smoothing;

pub use registration_method::{
    ImageRegistrationMethod, Optimizer, RegistrationSummary, ResolutionLevel, Sampling,
    shrink_geometry,
};
pub use registration_metric::{ImageToImageMetric, MetricKind, MetricValue};
pub use registration_optimizer::{
    ExhaustiveOptimizer, ExhaustiveResult, FunctionObjective, GradientDescentOptimizer, LineSearch,
    MetricObjective, Objective, OptimizationResult, RegularStepGradientDescentOptimizer,
    ScalesEstimator, StopCondition,
};
pub use registration_search::{
    AmoebaOptimizer, LbfgsOptimizer, OnePlusOneEvolutionaryOptimizer, PowellOptimizer,
};

use itk_core::interpolate::{Interpolation, sample};
use itk_core::transform::{Affine, Transform, TransformKind};
use itk_core::{Error, Image, MAX_DIM, Pixel, Point, Result};

/// How similarity is measured. Lower is better.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Metric {
    /// Mean squared intensity difference. For images of one modality with the
    /// same intensity scale.
    #[default]
    MeanSquares,
    /// Negated normalized correlation. Tolerates a linear change of intensity.
    Correlation,
}

/// One level of the resolution pyramid.
#[derive(Clone, Copy, Debug)]
pub struct Level {
    /// Downsampling factor along every axis.
    pub shrink: usize,
    /// Gaussian smoothing before downsampling, in voxels of the input.
    pub sigma: f64,
}

/// Registration settings.
#[derive(Clone, Debug)]
pub struct Options {
    /// The family of transform.
    pub transform: TransformKind,
    /// The similarity metric.
    pub metric: Metric,
    /// Coarse to fine.
    pub levels: Vec<Level>,
    /// The most iterations per level.
    pub iterations: usize,
    /// The optimizer stops when its step, in millimetres, falls below this.
    pub minimum_step: f64,
    /// Start by aligning the two image centres.
    pub initialize_centers: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            transform: TransformKind::Rigid,
            metric: Metric::MeanSquares,
            levels: vec![
                Level {
                    shrink: 4,
                    sigma: 2.0,
                },
                Level {
                    shrink: 2,
                    sigma: 1.0,
                },
                Level {
                    shrink: 1,
                    sigma: 0.0,
                },
            ],
            iterations: 200,
            minimum_step: 1e-3,
            initialize_centers: false,
        }
    }
}

/// The outcome of [`register`].
#[derive(Clone, Debug)]
pub struct Registration {
    /// The optimized transform with its parameters.
    pub transform: Transform,
    /// The same transform as a map from fixed points to moving points.
    pub affine: Affine,
    /// The metric at the finest level.
    pub metric: f64,
    /// Iterations summed over the levels.
    pub iterations: usize,
}

struct Pyramid {
    fixed: Image<f32>,
    moving: Image<f32>,
    gradient: Vec<Image<f32>>,
}

fn reduce(image: &Image<f32>, level: Level) -> Result<Image<f32>> {
    let g = image.geometry();
    let spacing = g.spacing().iter().fold(f64::MAX, |a, &b| a.min(b));
    let smooth = itk_filter::gaussian(image, level.sigma * spacing)?;
    // Keep at least a few samples along thin axes.
    let factors: Vec<usize> = g
        .size()
        .iter()
        .map(|&n| level.shrink.max(1).min((n / 8).max(1)))
        .collect();
    itk_filter::bin_shrink(&smooth, &factors)
}

/// A transform's change per unit of each parameter, as affine maps.
fn jacobian(transform: &Transform) -> Result<Vec<Affine>> {
    const H: f64 = 1e-6;
    let base = transform.parameters().to_vec();
    (0..base.len())
        .map(|j| {
            let at = |delta: f64| -> Result<Affine> {
                let mut p = base.clone();
                p[j] += delta;
                let mut t = transform.clone();
                t.set_parameters(&p)?;
                t.to_affine()
            };
            let (mut high, low) = (at(H)?, at(-H)?);
            for r in 0..MAX_DIM {
                for c in 0..MAX_DIM {
                    high.matrix[r][c] = (high.matrix[r][c] - low.matrix[r][c]) / (2.0 * H);
                }
                high.offset[r] = (high.offset[r] - low.offset[r]) / (2.0 * H);
            }
            Ok(high)
        })
        .collect()
}

/// The root mean square distance each parameter moves the fixed image's corners.
fn scales(fixed: &Image<f32>, derivatives: &[Affine]) -> Vec<f64> {
    let g = fixed.geometry();
    let ndim = g.ndim();
    let corners: Vec<Point> = (0..1usize << ndim)
        .map(|k| {
            let mut index = [0.0; MAX_DIM];
            for (a, i) in index.iter_mut().enumerate().take(ndim) {
                *i = if k >> a & 1 == 1 {
                    (g.size()[a] - 1) as f64
                } else {
                    0.0
                };
            }
            g.index_to_point(&index)
        })
        .collect();
    derivatives
        .iter()
        .map(|d| {
            let total: f64 = corners
                .iter()
                .map(|c| d.apply(c).iter().map(|v| v * v).sum::<f64>())
                .sum();
            let rms = (total / corners.len() as f64).sqrt();
            if rms > 1e-9 { rms } else { 1.0 }
        })
        .collect()
}

/// The metric and its derivative with respect to each parameter.
fn evaluate(data: &Pyramid, transform: &Transform, metric: Metric) -> Result<(f64, Vec<f64>)> {
    let map = transform.to_affine()?;
    let derivatives = jacobian(transform)?;
    let n = derivatives.len();
    let fixed = &data.fixed;
    let geometry = fixed.geometry();
    let ndim = geometry.ndim();

    let mut count = 0usize;
    // Sums of f, m, f², m², fm, and (m - f)².
    let mut sums = [0.0f64; 6];
    // Σ d, Σ f·d, and Σ m·d, where d is the derivative of m.
    let mut dm = vec![0.0; n];
    let mut dfm = vec![0.0; n];
    let mut dmm = vec![0.0; n];
    let mut d = vec![0.0; n];
    for offset in 0..geometry.len() {
        let x = geometry.point_of(offset);
        let y = map.apply(&x);
        let index = data.moving.geometry().point_to_index(&y);
        let Some(m) = sample(&data.moving, &index, Interpolation::Linear) else {
            continue;
        };
        let mut gradient = [0.0; MAX_DIM];
        for (a, g) in gradient.iter_mut().enumerate().take(ndim) {
            *g = sample(&data.gradient[a], &index, Interpolation::Linear).unwrap_or(0.0);
        }
        for (slot, derivative) in d.iter_mut().zip(&derivatives) {
            let shift = derivative.apply(&x);
            *slot = gradient.iter().zip(shift).map(|(g, s)| g * s).sum();
        }
        let f = f64::from(fixed.data()[offset]);
        count += 1;
        for (s, v) in sums
            .iter_mut()
            .zip([f, m, f * f, m * m, f * m, (m - f) * (m - f)])
        {
            *s += v;
        }
        for j in 0..n {
            dm[j] += d[j];
            dfm[j] += f * d[j];
            dmm[j] += m * d[j];
        }
    }
    if count < (geometry.len() / 10).max(1) {
        return Err(Error::invalid(
            "the images do not overlap enough; try initializing by centres",
        ));
    }
    // A single NaN would otherwise stop the optimizer where it started, and
    // pass the starting transform off as the answer.
    if !sums
        .iter()
        .chain(&dm)
        .chain(&dfm)
        .chain(&dmm)
        .all(|v| v.is_finite())
    {
        return Err(Error::invalid(
            "similarity is not a finite number: do the images hold NaN or infinite values?",
        ));
    }
    let total = count as f64;
    let [sf, sm, sff, smm, sfm, squares] = sums;
    Ok(match metric {
        Metric::MeanSquares => {
            let derivative = (0..n).map(|j| 2.0 * (dmm[j] - dfm[j]) / total).collect();
            (squares / total, derivative)
        }
        Metric::Correlation => {
            let vff = sff - sf * sf / total;
            let vmm = smm - sm * sm / total;
            let vfm = sfm - sf * sm / total;
            let norm = (vff * vmm).sqrt();
            if norm.is_nan() || norm <= 0.0 {
                return Err(Error::invalid(
                    "correlation is undefined for a constant image",
                ));
            }
            let correlation = vfm / norm;
            let derivative = (0..n)
                .map(|j| {
                    let d_fm = dfm[j] - sf / total * dm[j];
                    let d_mm = 2.0 * (dmm[j] - sm / total * dm[j]);
                    -(d_fm / norm - 0.5 * correlation * d_mm / vmm)
                })
                .collect();
            (-correlation, derivative)
        }
    })
}

/// Regular-step gradient descent. Steps are measured in millimetres of motion.
fn optimize(data: &Pyramid, transform: &mut Transform, options: &Options) -> Result<(f64, usize)> {
    let scales = scales(&data.fixed, &jacobian(transform)?);
    let mut step = data
        .fixed
        .geometry()
        .spacing()
        .iter()
        .fold(0.0f64, |a, &b| a.max(b));
    let mut previous: Vec<f64> = vec![0.0; scales.len()];
    let mut best = (f64::INFINITY, transform.parameters().to_vec());
    let mut iterations = 0;
    while iterations < options.iterations && step >= options.minimum_step {
        iterations += 1;
        let (value, derivative) = evaluate(data, transform, options.metric)?;
        if value < best.0 {
            best = (value, transform.parameters().to_vec());
        }
        let gradient: Vec<f64> = derivative.iter().zip(&scales).map(|(g, s)| g / s).collect();
        let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        if norm.is_nan() || norm <= 1e-12 {
            break;
        }
        if gradient
            .iter()
            .zip(&previous)
            .map(|(a, b)| a * b)
            .sum::<f64>()
            < 0.0
        {
            step *= 0.5;
        }
        let next: Vec<f64> = transform
            .parameters()
            .iter()
            .zip(gradient.iter().zip(&scales))
            .map(|(p, (g, s))| p - step * g / norm / s)
            .collect();
        transform.set_parameters(&next)?;
        previous = gradient;
    }
    let (value, _) = evaluate(data, transform, options.metric)?;
    if value > best.0 {
        transform.set_parameters(&best.1)?;
        return Ok((best.0, iterations));
    }
    Ok((value, iterations))
}

/// Finds the transform that best maps `fixed` onto `moving`.
///
/// # Errors
///
/// If the images differ in dimension, are smaller than two pixels, do not
/// overlap, hold values that are not finite where they are compared, or the
/// options are unusable.
pub fn register<T: Pixel, U: Pixel>(
    fixed: &Image<T>,
    moving: &Image<U>,
    options: &Options,
) -> Result<Registration> {
    let ndim = fixed.geometry().ndim();
    if moving.geometry().ndim() != ndim {
        return Err(Error::invalid(
            "fixed and moving images differ in dimension",
        ));
    }
    if options.levels.is_empty() {
        return Err(Error::invalid("at least one pyramid level is needed"));
    }
    let center = fixed.geometry().center();
    let mut transform = Transform::new(options.transform, ndim, center)?;
    if options.initialize_centers {
        let other = moving.geometry().center();
        let mut p = transform.parameters().to_vec();
        let first = transform.translation_offset();
        for a in 0..ndim {
            p[first + a] = other[a] - center[a];
        }
        transform.set_parameters(&p)?;
    }
    let (fixed, moving) = (fixed.cast::<f32>(), moving.cast::<f32>());
    let mut total = 0;
    let mut metric = 0.0;
    for &level in &options.levels {
        let moving = reduce(&moving, level)?;
        let data = Pyramid {
            fixed: reduce(&fixed, level)?,
            gradient: itk_filter::gradient(&moving)?,
            moving,
        };
        let (value, iterations) = optimize(&data, &mut transform, options)?;
        metric = value;
        total += iterations;
    }
    Ok(Registration {
        affine: transform.to_affine()?,
        transform,
        metric,
        iterations: total,
    })
}
