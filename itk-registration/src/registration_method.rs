//! ITK's `ImageRegistrationMethodv4`: a metric, an optimizer, and a
//! multi-resolution schedule.
//!
//! As in ITK, each level smooths both images with a recursive Gaussian and
//! compares them on a shrunken copy of the fixed grid; the images themselves
//! keep their resolution. The optimized transform maps fixed points to moving
//! points. As in ITK, gradient descent takes its largest step from the first
//! level and keeps it for the finer ones.
//!
//! ```no_run
//! use itk_core::registration_transform::{MatrixTransform, MatrixTransformKind};
//! use itk_registration::{ImageRegistrationMethod, MetricKind};
//! # fn load() -> itk_core::Image<f32> { unimplemented!() }
//! let (ct, mr) = (load(), load());
//! let mut transform = MatrixTransform::new(
//!     MatrixTransformKind::Euler3D,
//!     3,
//!     &ct.geometry().center()[..3],
//! )?;
//! let method = ImageRegistrationMethod {
//!     metric: MetricKind::MattesMutualInformation { bins: 50 },
//!     ..Default::default()
//! };
//! let summary = method.execute(&ct, &mr, &mut transform)?;
//! println!("{} after {} steps", summary.value, summary.iterations);
//! # Ok::<(), itk_core::Error>(())
//! ```

use itk_core::registration_transform::ParametricTransform;
use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, PixelType, Point, Result};

use crate::registration_metric::{ImageToImageMetric, MetricKind};
use crate::registration_optimizer::{
    GradientDescentOptimizer, MetricObjective, Objective, OptimizationResult,
    RegularStepGradientDescentOptimizer, ScalesEstimator, StopCondition,
};
use crate::registration_search::{
    AmoebaOptimizer, LbfgsOptimizer, OnePlusOneEvolutionaryOptimizer, PowellOptimizer, uniform,
};
use crate::registration_smoothing::recursive_gaussian;

/// One of the optimizers a registration can use.
#[derive(Clone, Debug, PartialEq)]
pub enum Optimizer {
    /// Gradient descent.
    GradientDescent(GradientDescentOptimizer),
    /// Regular step gradient descent.
    RegularStep(RegularStepGradientDescentOptimizer),
    /// Limited-memory BFGS.
    Lbfgs(LbfgsOptimizer),
    /// Downhill simplex.
    Amoeba(AmoebaOptimizer),
    /// Powell's method.
    Powell(PowellOptimizer),
    /// A (1+1) evolution strategy.
    OnePlusOne(OnePlusOneEvolutionaryOptimizer),
}

impl Default for Optimizer {
    fn default() -> Self {
        Self::GradientDescent(GradientDescentOptimizer::default())
    }
}

impl Optimizer {
    /// Minimizes the objective.
    ///
    /// # Errors
    ///
    /// As the optimizer chosen.
    pub fn optimize(&self, objective: &mut dyn Objective) -> Result<OptimizationResult> {
        match self {
            Self::GradientDescent(o) => o.optimize(objective),
            Self::RegularStep(o) => o.optimize(objective),
            Self::Lbfgs(o) => o.optimize(objective),
            Self::Amoeba(o) => o.optimize(objective),
            Self::Powell(o) => o.optimize(objective),
            Self::OnePlusOne(o) => o.optimize(objective),
        }
    }
}

/// Which virtual points a level compares.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Sampling {
    /// Every pixel of the virtual domain, as ITK's `NONE`.
    #[default]
    All,
    /// Every n-th pixel, n the reciprocal of the fraction. ITK also jitters
    /// each point.
    Regular {
        /// The fraction of pixels, over 0 and at most 1.
        percentage: f64,
    },
    /// Points drawn uniformly over the virtual domain. ITK's draws differ.
    Random {
        /// The number of points as a fraction of the pixels.
        percentage: f64,
        /// Equal seeds give equal points.
        seed: u64,
    },
}

/// One level of the schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolutionLevel {
    /// The virtual domain keeps one pixel in this many along each axis.
    pub shrink_factor: usize,
    /// Gaussian smoothing of both images, in millimetres.
    pub smoothing_sigma: f64,
}

/// A configured registration.
#[derive(Clone, Debug)]
pub struct ImageRegistrationMethod {
    /// The similarity measure.
    pub metric: MetricKind,
    /// The optimizer, restarted at each level.
    pub optimizer: Optimizer,
    /// Coarse to fine.
    pub levels: Vec<ResolutionLevel>,
    /// Which points are compared.
    pub sampling: Sampling,
    /// How scales and step sizes are estimated.
    pub scales_estimator: ScalesEstimator,
    /// Applied after the optimized transform; ITK's
    /// `SetMovingInitialTransform`.
    pub moving_initial_transform: Option<Box<dyn ParametricTransform>>,
    /// Maps virtual points into the fixed image; ITK's
    /// `SetFixedInitialTransform`.
    pub fixed_initial_transform: Option<Box<dyn ParametricTransform>>,
    /// Compare only where not zero, in the fixed image's space.
    pub fixed_mask: Option<Image<u8>>,
    /// Compare only where not zero, in the moving image's space.
    pub moving_mask: Option<Image<u8>>,
    /// Take the moving gradient from recursive Gaussian derivatives, and not
    /// from central differences.
    pub use_moving_image_gradient_filter: bool,
}

impl Default for ImageRegistrationMethod {
    /// ITK's defaults: Mattes mutual information with 20 bins and central
    /// difference gradients, up to 1000 steps of gradient descent with an
    /// estimated learning rate, and three levels shrunk by 2, 1, and 1 and
    /// smoothed by 2, 1, and 0 mm.
    fn default() -> Self {
        let level = |shrink_factor, smoothing_sigma| ResolutionLevel {
            shrink_factor,
            smoothing_sigma,
        };
        Self {
            metric: MetricKind::MattesMutualInformation { bins: 20 },
            optimizer: Optimizer::GradientDescent(GradientDescentOptimizer {
                number_of_iterations: 1000,
                ..GradientDescentOptimizer::default()
            }),
            levels: vec![level(2, 2.0), level(1, 1.0), level(1, 0.0)],
            sampling: Sampling::All,
            scales_estimator: ScalesEstimator::PhysicalShift,
            moving_initial_transform: None,
            fixed_initial_transform: None,
            fixed_mask: None,
            moving_mask: None,
            use_moving_image_gradient_filter: false,
        }
    }
}

/// How a registration ended.
#[derive(Clone, Debug, PartialEq)]
pub struct RegistrationSummary {
    /// The metric last computed at the finest level.
    pub value: f64,
    /// Steps summed over the levels.
    pub iterations: usize,
    /// Why the finest level stopped.
    pub stop: StopCondition,
}

/// The grid of ITK's `ShrinkImageFilter`: fewer, wider pixels about the same
/// centre.
///
/// # Errors
///
/// If the factor is zero.
pub fn shrink_geometry(geometry: &Geometry, factor: usize) -> Result<Geometry> {
    if factor == 0 {
        return Err(Error::invalid("shrink factors must be positive"));
    }
    let ndim = geometry.ndim();
    let size: Vec<usize> = geometry
        .size()
        .iter()
        .map(|&n| (n / factor).max(1))
        .collect();
    let spacing: Vec<f64> = geometry
        .spacing()
        .iter()
        .map(|s| s * factor as f64)
        .collect();
    let mut index = [0.0; MAX_DIM];
    for a in 0..ndim {
        index[a] =
            (geometry.size()[a] as f64 - 1.0) / 2.0 - (size[a] as f64 - 1.0) / 2.0 * factor as f64;
    }
    let origin = geometry.index_to_point(&index);
    Geometry::new(&size)?
        .with_spacing(&spacing)?
        .with_origin(&origin[..ndim])?
        .with_direction(&geometry.direction())
}

/// An image smoothed as a level asks, in the precision ITK would hold it.
fn smoothed<T: Pixel>(image: &Image<T>, sigma: f64) -> Result<Image<f64>> {
    let mut out = image.cast::<f64>();
    if sigma != 0.0 {
        let geometry = out.geometry().clone();
        recursive_gaussian(out.data_mut(), &geometry, sigma, T::TYPE != PixelType::F64)?;
    }
    Ok(out)
}

impl ImageRegistrationMethod {
    fn points(&self, domain: &Geometry, level: usize) -> Result<Option<Vec<Point>>> {
        let percentage = match self.sampling {
            Sampling::All => return Ok(None),
            Sampling::Regular { percentage } | Sampling::Random { percentage, .. } => percentage,
        };
        if !(percentage > 0.0 && percentage <= 1.0) {
            return Err(Error::invalid(
                "the sampling percentage must be over 0 and at most 1",
            ));
        }
        let points = match self.sampling {
            Sampling::Random { seed, .. } => {
                let mut state = seed.wrapping_add(level as u64);
                let count = ((domain.len() as f64 * percentage).ceil() as usize).max(1);
                (0..count)
                    .map(|_| {
                        let mut index = [0.0; MAX_DIM];
                        for (a, i) in index.iter_mut().enumerate().take(domain.ndim()) {
                            *i = uniform(&mut state) * domain.size()[a] as f64 - 0.5;
                        }
                        domain.index_to_point(&index)
                    })
                    .collect()
            }
            _ => {
                let stride = (1.0 / percentage).ceil() as usize;
                (0..domain.len())
                    .step_by(stride.max(1))
                    .map(|k| domain.point_of(k))
                    .collect()
            }
        };
        Ok(Some(points))
    }

    /// The metric one level optimizes.
    ///
    /// # Errors
    ///
    /// If the level or images are unusable.
    pub fn level_metric<T: Pixel, U: Pixel>(
        &self,
        fixed: &Image<T>,
        moving: &Image<U>,
        level: usize,
    ) -> Result<ImageToImageMetric> {
        let settings = *self
            .levels
            .get(level)
            .ok_or_else(|| Error::invalid("no such level"))?;
        let sigma = settings.smoothing_sigma;
        if !(sigma >= 0.0 && sigma.is_finite()) {
            return Err(Error::invalid("smoothing sigmas must be zero or positive"));
        }
        let mut metric = ImageToImageMetric::from_parts(
            self.metric,
            smoothed(fixed, sigma)?,
            smoothed(moving, sigma)?,
            (T::TYPE != PixelType::F64, U::TYPE != PixelType::F64),
        )?;
        let domain = shrink_geometry(fixed.geometry(), settings.shrink_factor)?;
        if let Some(points) = self.points(&domain, level)? {
            metric.set_sample_points(points);
        }
        metric.set_virtual_domain(domain)?;
        if let Some(t) = &self.moving_initial_transform {
            metric.set_moving_initial_transform(t.clone())?;
        }
        if let Some(t) = &self.fixed_initial_transform {
            metric.set_fixed_transform(t.clone())?;
        }
        if let Some(mask) = &self.fixed_mask {
            metric.set_fixed_mask(mask.clone());
        }
        if let Some(mask) = &self.moving_mask {
            metric.set_moving_mask(mask.clone());
        }
        if self.use_moving_image_gradient_filter {
            metric.use_moving_image_gradient_filter()?;
        }
        Ok(metric)
    }

    /// Optimizes `transform`, starting from its current parameters, to map
    /// `fixed` onto `moving`.
    ///
    /// # Errors
    ///
    /// If the images and transform differ in dimension, do not overlap, or the
    /// settings are unusable.
    pub fn execute<T: Pixel, U: Pixel>(
        &self,
        fixed: &Image<T>,
        moving: &Image<U>,
        transform: &mut dyn ParametricTransform,
    ) -> Result<RegistrationSummary> {
        if self.levels.is_empty() {
            return Err(Error::invalid("at least one level is needed"));
        }
        let mut summary = RegistrationSummary {
            value: f64::INFINITY,
            iterations: 0,
            stop: StopCondition::MaximumNumberOfIterations,
        };
        let mut optimizer = self.optimizer.clone();
        for level in 0..self.levels.len() {
            let metric = self.level_metric(fixed, moving, level)?;
            let moving_geometry = moving.geometry().clone();
            let mut objective = MetricObjective::new(&metric, transform, self.scales_estimator);
            objective.set_moving_geometry(moving_geometry);
            // ITK's optimizer takes the largest step from the first level it
            // runs and keeps it for the later ones.
            if let Optimizer::GradientDescent(descent) = &mut optimizer
                && descent.maximum_step_size == 0.0
            {
                descent.maximum_step_size = objective.maximum_step_size();
            }
            let result = optimizer.optimize(&mut objective)?;
            summary.value = result.value;
            summary.iterations += result.iterations;
            summary.stop = result.stop;
        }
        Ok(summary)
    }
}
