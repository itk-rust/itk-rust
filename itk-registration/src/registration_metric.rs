//! ITK's `Metricsv4` image-to-image similarity metrics.
//!
//! A metric compares a fixed and a moving image over a *virtual domain* (the
//! fixed image's grid unless set) as a function of the moving transform, which
//! maps virtual points to moving points. Lower values are better.
//!
//! As in ITK's v4 framework, the derivative returned is the direction of
//! descent: **adding** a positive multiple of it to the parameters improves the
//! match. It is the negated gradient of the value.
//!
//! By default the moving gradient is taken by central differences over one
//! pixel around the mapped point, which is ITK with
//! `UseMovingImageGradientFilterOff`. ITK's own default, a recursive Gaussian
//! derivative, is [`ImageToImageMetric::use_moving_image_gradient_filter`].

// Indices run over several fixed-size arrays at once.
#![allow(clippy::needless_range_loop)]

use itk_core::interpolate::{Interpolation, sample};
use itk_core::registration_transform::ParametricTransform;
use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, PixelType, Point, Result};

use crate::registration_smoothing::recursive_axis;

/// Which similarity to measure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MetricKind {
    /// `MeanSquaresImageToImageMetricv4`.
    MeanSquares,
    /// `CorrelationImageToImageMetricv4`: the negated **squared** normalized
    /// cross correlation.
    Correlation,
    /// `MattesMutualInformationImageToImageMetricv4`, for images of different
    /// modalities such as CT and MR.
    MattesMutualInformation {
        /// Histogram bins along each axis, 5 to 4096. ITK's metric class
        /// starts at 50, the default metric of its registration method at 20.
        bins: usize,
    },
    /// `ANTSNeighborhoodCorrelationImageToImageMetricv4`: the negated mean of
    /// the squared correlation within a box around each point.
    NeighborhoodCorrelation {
        /// The box reaches this many pixels each way, 1 to 16; ITK's default
        /// is 2.
        radius: usize,
    },
}

/// A value and its derivative.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricValue {
    /// The metric.
    pub value: f64,
    /// The direction of descent, one entry per transform parameter.
    pub derivative: Vec<f64>,
    /// How many virtual points mapped inside both images.
    pub valid_points: usize,
}

/// A similarity metric bound to a pair of images.
#[derive(Clone, Debug)]
pub struct ImageToImageMetric {
    kind: MetricKind,
    fixed: Image<f64>,
    moving: Image<f64>,
    /// ITK holds values in the image's pixel type; round interpolations to
    /// single precision unless the images are `f64`.
    single: (bool, bool),
    virtual_domain: Geometry,
    points: Option<Vec<Point>>,
    fixed_transform: Option<Box<dyn ParametricTransform>>,
    moving_initial: Option<Box<dyn ParametricTransform>>,
    fixed_mask: Option<Image<u8>>,
    moving_mask: Option<Image<u8>>,
    gradient: Option<Vec<Image<f64>>>,
}

/// What one virtual point contributes.
#[derive(Clone, Copy, Default)]
struct Sample {
    /// The virtual point.
    x: Point,
    /// The fixed value.
    f: f64,
    /// The moving value.
    m: f64,
    /// The moving gradient with respect to the moving transform's output.
    g: Point,
}

/// Virtual points evaluated at a time.
const BATCH: usize = 1 << 16;

fn masked(mask: Option<&Image<u8>>, point: &Point) -> bool {
    mask.is_none_or(|mask| {
        let index = mask.geometry().point_to_index(point);
        sample(mask, &index, Interpolation::Nearest).is_some_and(|v| v != 0.0)
    })
}

impl ImageToImageMetric {
    /// A metric over the fixed image's grid.
    ///
    /// # Errors
    ///
    /// If the images differ in dimension or hold values that are not finite,
    /// or a setting of the metric is out of range.
    pub fn new<T: Pixel, U: Pixel>(
        kind: MetricKind,
        fixed: &Image<T>,
        moving: &Image<U>,
    ) -> Result<Self> {
        if fixed.geometry().ndim() != moving.geometry().ndim() {
            return Err(Error::invalid(
                "fixed and moving images differ in dimension",
            ));
        }
        match kind {
            MetricKind::MattesMutualInformation { bins } if !(5..=4096).contains(&bins) => {
                return Err(Error::invalid("Mattes needs 5 to 4096 histogram bins"));
            }
            MetricKind::NeighborhoodCorrelation { radius } if !(1..=16).contains(&radius) => {
                return Err(Error::invalid("neighbourhood radius must be 1 to 16"));
            }
            _ => {}
        }
        Self::from_parts(
            kind,
            fixed.cast(),
            moving.cast(),
            (T::TYPE != PixelType::F64, U::TYPE != PixelType::F64),
        )
    }

    /// As [`ImageToImageMetric::new`], saying which images are held in single
    /// precision.
    pub(crate) fn from_parts(
        kind: MetricKind,
        fixed: Image<f64>,
        moving: Image<f64>,
        single: (bool, bool),
    ) -> Result<Self> {
        let finite = |i: &Image<f64>| i.data().iter().all(|v| v.is_finite());
        if !finite(&fixed) || !finite(&moving) {
            return Err(Error::invalid(
                "similarity is not a finite number: the images hold NaN or infinite values",
            ));
        }
        Ok(Self {
            kind,
            virtual_domain: fixed.geometry().clone(),
            single,
            fixed,
            moving,
            points: None,
            fixed_transform: None,
            moving_initial: None,
            fixed_mask: None,
            moving_mask: None,
            gradient: None,
        })
    }

    /// The metric's kind.
    #[must_use]
    pub fn kind(&self) -> MetricKind {
        self.kind
    }

    /// The grid the images are compared on.
    #[must_use]
    pub fn virtual_domain(&self) -> &Geometry {
        &self.virtual_domain
    }

    /// Compares on another grid, as ITK's `SetVirtualDomain`.
    ///
    /// # Errors
    ///
    /// If its dimension differs.
    pub fn set_virtual_domain(&mut self, geometry: Geometry) -> Result<()> {
        if geometry.ndim() != self.fixed.geometry().ndim() {
            return Err(Error::invalid("the virtual domain has the wrong dimension"));
        }
        self.virtual_domain = geometry;
        Ok(())
    }

    /// Compares at these points of virtual space only, as ITK's
    /// `SetVirtualSampledPointSet`. [`ImageToImageMetric::use_all_points`]
    /// returns to the whole grid.
    pub fn set_sample_points(&mut self, points: Vec<Point>) {
        self.points = Some(points);
    }

    /// Compares over the whole virtual domain.
    pub fn use_all_points(&mut self) {
        self.points = None;
    }

    /// Maps virtual points into the fixed image; ITK's `SetFixedTransform`.
    ///
    /// # Errors
    ///
    /// If its dimension differs.
    pub fn set_fixed_transform(&mut self, transform: Box<dyn ParametricTransform>) -> Result<()> {
        self.check_ndim(transform.ndim())?;
        self.fixed_transform = Some(transform);
        Ok(())
    }

    /// A fixed transform applied after the moving transform, as the moving
    /// initial transform of ITK's registration method.
    ///
    /// # Errors
    ///
    /// If its dimension differs.
    pub fn set_moving_initial_transform(
        &mut self,
        transform: Box<dyn ParametricTransform>,
    ) -> Result<()> {
        self.check_ndim(transform.ndim())?;
        self.moving_initial = Some(transform);
        Ok(())
    }

    fn check_ndim(&self, ndim: usize) -> Result<()> {
        if ndim == self.fixed.geometry().ndim() {
            Ok(())
        } else {
            Err(Error::invalid("the transform has the wrong dimension"))
        }
    }

    /// Compares only where `mask` is not zero, looked up at fixed points.
    pub fn set_fixed_mask(&mut self, mask: Image<u8>) {
        self.fixed_mask = Some(mask);
    }

    /// Compares only where `mask` is not zero, looked up at moving points.
    pub fn set_moving_mask(&mut self, mask: Image<u8>) {
        self.moving_mask = Some(mask);
    }

    /// Takes the moving gradient from recursive Gaussian derivatives with
    /// `sigma` the largest moving spacing, as ITK does by default. As in ITK,
    /// the result is normalized across scale: it is `sigma` times the gradient
    /// per millimetre, which scales the metric's derivative.
    ///
    /// # Errors
    ///
    /// If an axis of the moving image has fewer than four pixels.
    pub fn use_moving_image_gradient_filter(&mut self) -> Result<()> {
        let g = self.moving.geometry();
        let ndim = g.ndim();
        let sigma = g.spacing().iter().copied().fold(0.0, f64::max);
        let mut index_gradients = Vec::with_capacity(ndim);
        for along in 0..ndim {
            let mut data = self.moving.data().to_vec();
            // The derivative first, then the smoothing. ITK holds the passes
            // and the gradient in single precision whatever the image's type.
            for axis in std::iter::once(along).chain((0..ndim).filter(|&a| a != along)) {
                recursive_axis(&mut data, g, axis, sigma, axis == along)?;
                // The derivative pass leaves `sigma` times the change per pixel.
                let scale = if axis == along {
                    g.spacing()[along] * sigma
                } else {
                    1.0
                };
                for v in &mut data {
                    *v = f64::from((*v * scale) as f32);
                }
            }
            index_gradients.push(data);
        }
        // ITK normalizes the derivative across scale, so that its gradient is
        // `sigma` times the gradient per millimetre.
        let mut physical = vec![Image::filled(g.clone(), 0.0f64)?; ndim];
        for offset in 0..g.len() {
            let mut local = [0.0; MAX_DIM];
            for a in 0..ndim {
                // Per index step, as `index_gradient_to_physical` takes it.
                local[a] = index_gradients[a][offset];
            }
            let turned = g.index_gradient_to_physical(&local);
            for (a, image) in physical.iter_mut().enumerate() {
                image.data_mut()[offset] = turned[a];
            }
        }
        for image in &mut physical {
            for v in image.data_mut() {
                *v = f64::from(*v as f32);
            }
        }
        self.gradient = Some(physical);
        Ok(())
    }

    fn count(&self) -> usize {
        self.points
            .as_ref()
            .map_or_else(|| self.virtual_domain.len(), Vec::len)
    }

    fn virtual_point(&self, k: usize) -> Point {
        self.points
            .as_ref()
            .map_or_else(|| self.virtual_domain.point_of(k), |p| p[k])
    }

    fn fixed_value(&self, x: &Point) -> Option<f64> {
        let at = self
            .fixed_transform
            .as_ref()
            .map_or(*x, |t| t.transform_point(x));
        if !masked(self.fixed_mask.as_ref(), &at) {
            return None;
        }
        let index = self.fixed.geometry().point_to_index(&at);
        let value = sample(&self.fixed, &index, Interpolation::Linear)?;
        Some(if self.single.0 {
            f64::from(value as f32)
        } else {
            value
        })
    }

    fn moving_at(&self, point: &Point) -> Option<f64> {
        let index = self.moving.geometry().point_to_index(point);
        sample(&self.moving, &index, Interpolation::Linear)
    }

    fn moving_gradient(&self, point: &Point) -> Point {
        let g = self.moving.geometry();
        let mut out = [0.0; MAX_DIM];
        if let Some(images) = &self.gradient {
            let index = g.point_to_index(point);
            for (o, image) in out.iter_mut().zip(images) {
                *o = sample(image, &index, Interpolation::Linear).unwrap_or(0.0);
            }
            return out;
        }
        for (a, o) in out.iter_mut().enumerate().take(g.ndim()) {
            let step = g.spacing()[a];
            let (mut low, mut high) = (*point, *point);
            low[a] -= 0.5 * step;
            high[a] += 0.5 * step;
            if let (Some(l), Some(h)) = (self.moving_at(&low), self.moving_at(&high)) {
                *o = (h - l) / step;
            }
        }
        out
    }

    /// The sample at one virtual point, or `None` if it maps outside.
    fn sample(
        &self,
        k: usize,
        transform: &dyn ParametricTransform,
        gradient: bool,
    ) -> Option<Sample> {
        let x = self.virtual_point(k);
        let f = self.fixed_value(&x)?;
        let mut y = transform.transform_point(&x);
        let inner = y;
        if let Some(initial) = &self.moving_initial {
            y = initial.transform_point(&y);
        }
        if !masked(self.moving_mask.as_ref(), &y) {
            return None;
        }
        let m = self.moving_at(&y)?;
        let m = if self.single.1 {
            f64::from(m as f32)
        } else {
            m
        };
        let mut g = [0.0; MAX_DIM];
        if gradient {
            g = self.moving_gradient(&y);
            if let Some(initial) = &self.moving_initial {
                let j = initial.spatial_jacobian(&inner);
                let n = self.fixed.geometry().ndim();
                g = std::array::from_fn(|c| (0..n).map(|r| g[r] * j[r][c]).sum());
            }
        }
        Some(Sample { x, f, m, g })
    }

    /// Calls `visit` on the samples in order, computing them in parallel.
    fn each_sample(
        &self,
        transform: &dyn ParametricTransform,
        gradient: bool,
        mut visit: impl FnMut(usize, &Sample),
    ) {
        let total = self.count();
        let mut batch = vec![None; total.min(BATCH)];
        for first in (0..total).step_by(BATCH) {
            let len = (total - first).min(BATCH);
            itk_filter::for_each_chunk(&mut batch[..len], |start, chunk| {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = self.sample(first + start + i, transform, gradient);
                }
            });
            for (i, slot) in batch[..len].iter().enumerate() {
                if let Some(s) = slot {
                    visit(first + i, s);
                }
            }
        }
    }

    /// The value for a moving transform.
    ///
    /// # Errors
    ///
    /// If no points map inside both images, or the measure is undefined (a
    /// constant image).
    pub fn value(&self, transform: &dyn ParametricTransform) -> Result<f64> {
        Ok(self.evaluate(transform, false)?.value)
    }

    /// The value and the descent direction for a moving transform.
    ///
    /// For a transform with local support (a displacement field) the
    /// contribution of each point goes to its own pixel without averaging, as
    /// ITK does; correlation and mutual information are refused for one.
    ///
    /// # Errors
    ///
    /// As [`ImageToImageMetric::value`].
    pub fn value_and_derivative(&self, transform: &dyn ParametricTransform) -> Result<MetricValue> {
        self.evaluate(transform, true)
    }

    fn evaluate(
        &self,
        transform: &dyn ParametricTransform,
        derivative: bool,
    ) -> Result<MetricValue> {
        self.check_ndim(transform.ndim())?;
        if transform.has_local_support() && derivative && self.kind != MetricKind::MeanSquares {
            return Err(Error::unsupported(
                "only mean squares has a derivative for a displacement field",
            ));
        }
        let result = match self.kind {
            MetricKind::MeanSquares => self.mean_squares(transform, derivative),
            MetricKind::Correlation => self.correlation(transform, derivative),
            MetricKind::MattesMutualInformation { bins } => {
                self.mattes(transform, derivative, bins)
            }
            MetricKind::NeighborhoodCorrelation { radius } => {
                self.neighborhood(transform, derivative, radius)
            }
        }?;
        if result.value.is_finite() && result.derivative.iter().all(|v| v.is_finite()) {
            Ok(result)
        } else {
            Err(Error::invalid("similarity is not a finite number"))
        }
    }

    fn no_overlap() -> Error {
        Error::invalid("no points map inside both images; try initializing by centres")
    }

    fn mean_squares(
        &self,
        transform: &dyn ParametricTransform,
        derivative: bool,
    ) -> Result<MetricValue> {
        let n = if derivative {
            transform.number_of_parameters()
        } else {
            0
        };
        let local = transform.has_local_support();
        let ndim = self.fixed.geometry().ndim();
        let mut d = vec![0.0; n];
        let mut column = Vec::new();
        let (mut sum, mut count) = (0.0, 0usize);
        let single = self.single.0;
        self.each_sample(transform, derivative, |_, s| {
            // ITK holds the difference in the fixed image's pixel type.
            let difference = s.f - s.m;
            let difference = if single {
                f64::from(difference as f32)
            } else {
                difference
            };
            sum += difference * difference;
            count += 1;
            if derivative {
                transform.jacobian(&s.x, &mut column);
                for (j, v) in &column {
                    let along: f64 = (0..ndim).map(|a| s.g[a] * v[a]).sum();
                    d[*j] += 2.0 * difference * along;
                }
            }
        });
        if count == 0 {
            return Err(Self::no_overlap());
        }
        if !local {
            for v in &mut d {
                *v /= count as f64;
            }
        }
        Ok(MetricValue {
            value: sum / count as f64,
            derivative: d,
            valid_points: count,
        })
    }

    fn correlation(
        &self,
        transform: &dyn ParametricTransform,
        derivative: bool,
    ) -> Result<MetricValue> {
        let (mut sf, mut sm, mut count) = (0.0, 0.0, 0usize);
        self.each_sample(transform, false, |_, s| {
            sf += s.f;
            sm += s.m;
            count += 1;
        });
        if count == 0 {
            return Err(Self::no_overlap());
        }
        let (mean_f, mean_m) = (sf / count as f64, sm / count as f64);
        let n = if derivative {
            transform.number_of_parameters()
        } else {
            0
        };
        let ndim = self.fixed.geometry().ndim();
        let (mut ff, mut mm, mut fm) = (0.0, 0.0, 0.0);
        let (mut dfm, mut dmm) = (vec![0.0; n], vec![0.0; n]);
        let mut column = Vec::new();
        self.each_sample(transform, derivative, |_, s| {
            let (f, m) = (s.f - mean_f, s.m - mean_m);
            ff += f * f;
            mm += m * m;
            fm += f * m;
            if derivative {
                transform.jacobian(&s.x, &mut column);
                for (j, v) in &column {
                    let along: f64 = (0..ndim).map(|a| s.g[a] * v[a]).sum();
                    dfm[*j] += f * along;
                    dmm[*j] += m * along;
                }
            }
        });
        let denominator = ff * mm;
        if denominator.is_nan() || denominator <= 0.0 {
            return Err(Error::invalid(
                "correlation is undefined for a constant image",
            ));
        }
        let d = dfm
            .iter()
            .zip(&dmm)
            .map(|(a, b)| 2.0 * fm * (a * mm - fm * b) / (denominator * mm))
            .collect();
        Ok(MetricValue {
            value: -fm * fm / denominator,
            derivative: d,
            valid_points: count,
        })
    }

    /// The extremes of the fixed values over the virtual domain and of the
    /// moving image.
    fn ranges(&self) -> Result<([f64; 2], [f64; 2])> {
        // Over each whole image within its mask, not only where it is sampled.
        let range = |image: &Image<f64>, mask: Option<&Image<u8>>| {
            let g = image.geometry();
            let mut range = [f64::INFINITY, f64::NEG_INFINITY];
            for (k, &v) in image.data().iter().enumerate() {
                if mask.is_none() || masked(mask, &g.point_of(k)) {
                    range = [range[0].min(v), range[1].max(v)];
                }
            }
            range
        };
        let fixed = range(&self.fixed, self.fixed_mask.as_ref());
        let moving = range(&self.moving, self.moving_mask.as_ref());
        if !(fixed[1] > fixed[0] && moving[1] > moving[0]) {
            return Err(Error::invalid(
                "mutual information is undefined for a constant image",
            ));
        }
        Ok((fixed, moving))
    }

    fn mattes(
        &self,
        transform: &dyn ParametricTransform,
        derivative: bool,
        bins: usize,
    ) -> Result<MetricValue> {
        // Two bins at each end leave room for the cubic window.
        const PADDING: usize = 2;
        let (fixed_range, moving_range) = self.ranges()?;
        let usable = (bins - 2 * PADDING) as f64;
        let fixed_bin = (fixed_range[1] - fixed_range[0]) / usable;
        let moving_bin = (moving_range[1] - moving_range[0]) / usable;
        let fixed_first = fixed_range[0] / fixed_bin - PADDING as f64;
        let moving_first = moving_range[0] / moving_bin - PADDING as f64;
        let clamp = |v: f64| (v.floor().max(0.0) as usize).clamp(PADDING, bins - PADDING - 1);
        // The fixed bin, the first of four moving bins, and the moving position.
        let place = |s: &Sample| {
            if s.m < moving_range[0] || s.m > moving_range[1] {
                return None;
            }
            let term = s.m / moving_bin - moving_first;
            Some((clamp(s.f / fixed_bin - fixed_first), clamp(term) - 1, term))
        };

        let mut joint = vec![0.0; bins * bins];
        let mut count = 0usize;
        self.each_sample(transform, false, |_, s| {
            if let Some((i, first, term)) = place(s) {
                count += 1;
                for k in first..first + 4 {
                    joint[i * bins + k] += cubic(k as f64 - term);
                }
            }
        });
        let total: f64 = joint.iter().sum();
        if count == 0 || total.is_nan() || total <= 0.0 {
            return Err(Self::no_overlap());
        }
        for v in &mut joint {
            *v /= total;
        }
        let fixed_marginal: Vec<f64> = joint.chunks(bins).map(|row| row.iter().sum()).collect();
        let moving_marginal: Vec<f64> = (0..bins)
            .map(|k| joint.iter().skip(k).step_by(bins).sum())
            .collect();
        // Cells this thin are left out, as in ITK.
        const SMALL: f64 = f64::EPSILON;
        let mut value = 0.0;
        // log(p(f, m) / p(m)) for each cell, used by the derivative.
        let mut ratio = vec![0.0; bins * bins];
        for i in 0..bins {
            for k in 0..bins {
                let p = joint[i * bins + k];
                let (pf, pm) = (fixed_marginal[i], moving_marginal[k]);
                if p > SMALL && pm > SMALL {
                    ratio[i * bins + k] = (p / pm).ln();
                    if pf > SMALL {
                        value -= p * (p / (pm * pf)).ln();
                    }
                }
            }
        }

        let n = if derivative {
            transform.number_of_parameters()
        } else {
            0
        };
        let mut d = vec![0.0; n];
        if derivative {
            let ndim = self.fixed.geometry().ndim();
            let scale = 1.0 / (moving_bin * total);
            let mut column = Vec::new();
            self.each_sample(transform, true, |_, s| {
                if let Some((i, first, term)) = place(s) {
                    let slope: f64 = (first..first + 4)
                        .map(|k| cubic_slope(k as f64 - term) * ratio[i * bins + k])
                        .sum();
                    transform.jacobian(&s.x, &mut column);
                    for (j, v) in &column {
                        let along: f64 = (0..ndim).map(|a| s.g[a] * v[a]).sum();
                        d[*j] -= slope * along * scale;
                    }
                }
            });
        }
        Ok(MetricValue {
            value,
            derivative: d,
            valid_points: count,
        })
    }

    fn neighborhood(
        &self,
        transform: &dyn ParametricTransform,
        derivative: bool,
        radius: usize,
    ) -> Result<MetricValue> {
        if self.points.is_some() {
            return Err(Error::unsupported(
                "neighbourhood correlation needs the whole virtual domain",
            ));
        }
        let domain = &self.virtual_domain;
        let ndim = domain.ndim();
        let size = domain.size4();
        let strides = domain.strides();
        let mut samples: Vec<Option<Sample>> = Vec::new();
        samples
            .try_reserve_exact(domain.len())
            .map_err(|_| Error::invalid("cannot allocate the samples"))?;
        samples.resize(domain.len(), None);
        itk_filter::for_each_chunk(&mut samples, |start, chunk| {
            for (i, slot) in chunk.iter_mut().enumerate() {
                *slot = self.sample(start + i, transform, derivative);
            }
        });
        let width = 2 * radius + 1;
        let window = width.pow(ndim as u32);
        let n = if derivative {
            transform.number_of_parameters()
        } else {
            0
        };
        let mut d = vec![0.0; n];
        let mut column = Vec::new();
        let (mut sum, mut count) = (0.0, 0usize);
        let mut near = Vec::new();
        for (offset, centre) in samples.iter().enumerate() {
            let Some(centre) = centre else { continue };
            let index = domain.index_of(offset);
            near.clear();
            'window: for w in 0..window {
                let mut rest = w;
                let mut at = 0;
                for a in 0..MAX_DIM {
                    let mut i = index[a];
                    if a < ndim {
                        let step = rest % width;
                        rest /= width;
                        match (i + step).checked_sub(radius) {
                            Some(v) if v < size[a] => i = v,
                            _ => continue 'window,
                        }
                    }
                    at += i * strides[a];
                }
                if let Some(s) = &samples[at] {
                    near.push((s.f, s.m));
                }
            }
            let k = near.len() as f64;
            let mean_f = near.iter().map(|v| v.0).sum::<f64>() / k;
            let mean_m = near.iter().map(|v| v.1).sum::<f64>() / k;
            // ITK multiplies the values in the images' precision before it
            // sums them, which shows in the eighth digit for float images.
            let product = |a: f64, b: f64, single: bool| {
                if single {
                    f64::from(a as f32 * b as f32)
                } else {
                    a * b
                }
            };
            let (mut f2, mut m2, mut p) = (0.0, 0.0, 0.0);
            for &(f, m) in &near {
                f2 += product(f, f, self.single.0);
                m2 += product(m, m, self.single.1);
                p += product(f, m, self.single.0 && self.single.1);
            }
            let sf: f64 = near.iter().map(|v| v.0).sum();
            let sm: f64 = near.iter().map(|v| v.1).sum();
            let ff = f2 - 2.0 * mean_f * sf + k * mean_f * mean_f;
            let mm = m2 - 2.0 * mean_m * sm + k * mean_m * mean_m;
            let fm = p - mean_m * sf - mean_f * sm + k * mean_f * mean_m;
            count += 1;
            let product = ff * mm;
            if product.is_nan() || product <= 1e-10 {
                continue;
            }
            sum += fm * fm / product;
            if derivative {
                let (f, m) = (centre.f - mean_f, centre.m - mean_m);
                let weight = 2.0 * fm / product * (f - fm / mm * m);
                transform.jacobian(&centre.x, &mut column);
                for (j, v) in &column {
                    let along: f64 = (0..ndim).map(|a| centre.g[a] * v[a]).sum();
                    d[*j] += weight * along;
                }
            }
        }
        if count == 0 {
            return Err(Self::no_overlap());
        }
        for v in &mut d {
            *v /= count as f64;
        }
        Ok(MetricValue {
            value: -sum / count as f64,
            derivative: d,
            valid_points: count,
        })
    }
}

/// The cubic B-spline.
fn cubic(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 {
        (4.0 - 6.0 * a * a + 3.0 * a * a * a) / 6.0
    } else if a < 2.0 {
        (2.0 - a).powi(3) / 6.0
    } else {
        0.0
    }
}

/// The derivative of the cubic B-spline.
fn cubic_slope(x: f64) -> f64 {
    let a = x.abs();
    let slope = if a < 1.0 {
        -2.0 * a + 1.5 * a * a
    } else if a < 2.0 {
        -0.5 * (2.0 - a) * (2.0 - a)
    } else {
        0.0
    };
    slope * x.signum()
}
