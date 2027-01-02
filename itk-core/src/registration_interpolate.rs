//! ITK's interpolators beyond nearest neighbour and linear: B-spline,
//! windowed sinc, Gaussian, and label Gaussian.
//!
//! An [`Interpolator`] is a choice and its settings; [`Interpolator::prepare`]
//! binds it to an image, computing B-spline coefficients when needed. As in
//! ITK, an image extends half a pixel past its outermost pixel centres.
//!
//! ```
//! use itk_core::registration_interpolate::Interpolator;
//! use itk_core::{Geometry, Image};
//!
//! let image = Image::from_fn(Geometry::new(&[8, 8])?, |i| i[0] as f32)?;
//! let cubic = Interpolator::BSpline { order: 3 }.prepare(&image)?;
//! let value = cubic.evaluate(&[3.5, 2.0, 0.0, 0.0]);
//! assert!(value.is_some_and(|v| (v - 3.5).abs() < 0.01));
//! # Ok::<(), itk_core::Error>(())
//! ```

// Indices run over several fixed-size arrays at once.
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use crate::interpolate::{Interpolation, sample};
use crate::{Error, Image, MAX_DIM, Pixel, Point, Result};

/// The window of a windowed sinc, as ITK's `Function::*WindowFunction`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SincWindow {
    /// `cos(πx / 2m)`.
    Cosine,
    /// `0.54 + 0.46 cos(πx / m)`.
    #[default]
    Hamming,
    /// `1 - x² / m²`.
    Welch,
    /// `sinc(x / m)`.
    Lanczos,
}

impl SincWindow {
    fn weight(self, x: f64, radius: f64) -> f64 {
        let a = PI * x / radius;
        match self {
            Self::Cosine => (a / 2.0).cos(),
            Self::Hamming => 0.54 + 0.46 * a.cos(),
            Self::Welch => 1.0 - x * x / (radius * radius),
            Self::Lanczos => sinc(x / radius),
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// How to read a value between pixel centres.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Interpolator {
    /// `NearestNeighborInterpolateImageFunction`.
    NearestNeighbor,
    /// `LinearInterpolateImageFunction`.
    #[default]
    Linear,
    /// `BSplineInterpolateImageFunction`, of order 0 to 5.
    BSpline {
        /// The spline order; ITK's default is 3.
        order: u32,
    },
    /// `WindowedSincInterpolateImageFunction` with its default boundary
    /// condition, which repeats the edge pixel.
    WindowedSinc {
        /// The window.
        window: SincWindow,
        /// The radius in pixels, 1 to 16.
        radius: usize,
    },
    /// `GaussianInterpolateImageFunction`.
    Gaussian {
        /// The standard deviation along every axis, in millimetres.
        sigma: f64,
        /// The cut-off distance in standard deviations.
        alpha: f64,
    },
    /// `LabelImageGaussianInterpolateImageFunction`: the label with the
    /// largest Gaussian weight. Of equal weights, the smallest label wins.
    LabelGaussian {
        /// The standard deviation along every axis, in millimetres.
        sigma: f64,
        /// The cut-off distance in standard deviations.
        alpha: f64,
    },
}

/// An interpolator bound to an image.
pub struct Prepared<'a, T: Pixel> {
    image: &'a Image<T>,
    method: Interpolator,
    /// B-spline coefficients.
    coefficients: Vec<f64>,
}

impl Interpolator {
    /// Binds the interpolator to an image.
    ///
    /// # Errors
    ///
    /// If a setting is out of range, or memory cannot be allocated.
    pub fn prepare<T: Pixel>(self, image: &Image<T>) -> Result<Prepared<'_, T>> {
        let mut coefficients = Vec::new();
        match self {
            Self::BSpline { order } => {
                if order > 5 {
                    return Err(Error::invalid("B-spline order must be 0 to 5"));
                }
                coefficients = bspline_coefficients(image, order)?;
            }
            Self::WindowedSinc { radius, .. } => {
                if !(1..=16).contains(&radius) {
                    return Err(Error::invalid("sinc radius must be 1 to 16"));
                }
            }
            Self::Gaussian { sigma, alpha } | Self::LabelGaussian { sigma, alpha } => {
                let usable = |v: f64| v.is_finite() && v > 0.0;
                let finest = image
                    .geometry()
                    .spacing()
                    .iter()
                    .copied()
                    .fold(f64::MAX, f64::min);
                if !usable(sigma) || !usable(alpha) || sigma * alpha / finest > 64.0 {
                    return Err(Error::invalid(
                        "Gaussian sigma and alpha must be positive and reach at most 64 pixels",
                    ));
                }
            }
            Self::NearestNeighbor | Self::Linear => {}
        }
        Ok(Prepared {
            image,
            method: self,
            coefficients,
        })
    }
}

impl<T: Pixel> Prepared<'_, T> {
    /// The value at a continuous index, or `None` outside the image.
    #[must_use]
    pub fn evaluate(&self, index: &Point) -> Option<f64> {
        let g = self.image.geometry();
        for a in 0..g.ndim() {
            // Written so that a NaN index is outside.
            let inside = index[a] >= -0.5 && index[a] < g.size()[a] as f64 - 0.5;
            if !inside {
                return None;
            }
        }
        match self.method {
            Interpolator::NearestNeighbor => sample(self.image, index, Interpolation::Nearest),
            Interpolator::Linear => sample(self.image, index, Interpolation::Linear),
            Interpolator::BSpline { order } => Some(self.bspline(index, order)),
            Interpolator::WindowedSinc { window, radius } => Some(self.sinc(index, window, radius)),
            Interpolator::Gaussian { sigma, alpha } => Some(self.gaussian(index, sigma, alpha)),
            Interpolator::LabelGaussian { sigma, alpha } => {
                Some(self.label_gaussian(index, sigma, alpha))
            }
        }
    }

    /// Sums `weights[a][k]` products over a box of pixels. `at[a][k]` is the
    /// buffer step of the k-th pixel along axis a.
    fn separable(
        &self,
        count: [usize; MAX_DIM],
        at: &[Vec<usize>; MAX_DIM],
        weights: &[Vec<f64>; MAX_DIM],
        value: impl Fn(usize) -> f64,
    ) -> f64 {
        let ndim = self.image.geometry().ndim();
        let total: usize = count.iter().take(ndim).product();
        let mut sum = 0.0;
        for n in 0..total {
            let mut rest = n;
            let mut offset = 0;
            let mut weight = 1.0;
            for a in 0..ndim {
                let k = rest % count[a];
                rest /= count[a];
                offset += at[a][k];
                weight *= weights[a][k];
            }
            if weight != 0.0 {
                sum += weight * value(offset);
            }
        }
        sum
    }

    fn bspline(&self, index: &Point, order: u32) -> f64 {
        let g = self.image.geometry();
        let strides = g.strides();
        let mut at: [Vec<usize>; MAX_DIM] = Default::default();
        let mut weights: [Vec<f64>; MAX_DIM] = Default::default();
        let mut count = [1; MAX_DIM];
        let width = order as usize + 1;
        for a in 0..g.ndim() {
            let n = g.size()[a] as i64;
            let x = index[a];
            let half = i64::from(order / 2);
            let first = if order % 2 == 1 {
                x.floor() as i64 - half
            } else {
                (x + 0.5).floor() as i64 - half
            };
            count[a] = width;
            for k in 0..width as i64 {
                let i = first + k;
                weights[a].push(bspline(order, x - i as f64));
                at[a].push(mirror(i, n) * strides[a]);
            }
        }
        self.separable(count, &at, &weights, |o| self.coefficients[o])
    }

    fn sinc(&self, index: &Point, window: SincWindow, radius: usize) -> f64 {
        let g = self.image.geometry();
        let strides = g.strides();
        let mut at: [Vec<usize>; MAX_DIM] = Default::default();
        let mut weights: [Vec<f64>; MAX_DIM] = Default::default();
        let mut count = [1; MAX_DIM];
        let r = radius as i64;
        for a in 0..g.ndim() {
            let n = g.size()[a] as i64;
            let base = index[a].floor();
            let fraction = index[a] - base;
            count[a] = 2 * radius;
            for i in (1 - r)..=r {
                let x = fraction - i as f64;
                let weight = if fraction == 0.0 {
                    f64::from(u8::from(i == 0))
                } else {
                    window.weight(x, radius as f64) * sinc(x)
                };
                weights[a].push(weight);
                at[a].push((base as i64 + i).clamp(0, n - 1) as usize * strides[a]);
            }
        }
        let data = self.image.data();
        self.separable(count, &at, &weights, |o| data[o].to_f64())
    }

    /// The pixels within the cut-off of `index` and their integrated
    /// Gaussian weights.
    fn gaussian_box(
        &self,
        index: &Point,
        sigma: f64,
        alpha: f64,
    ) -> ([usize; MAX_DIM], [Vec<usize>; MAX_DIM], [Vec<f64>; MAX_DIM]) {
        let g = self.image.geometry();
        let strides = g.strides();
        let mut at: [Vec<usize>; MAX_DIM] = Default::default();
        let mut weights: [Vec<f64>; MAX_DIM] = Default::default();
        let mut count = [1; MAX_DIM];
        for a in 0..g.ndim() {
            let n = g.size()[a] as i64;
            let deviation = sigma / g.spacing()[a];
            let scale = 1.0 / (std::f64::consts::SQRT_2 * deviation);
            let reach = alpha * deviation;
            let first = ((index[a] + 0.5 - reach).floor() as i64).max(0);
            let end = ((index[a] + 0.5 + reach).ceil() as i64).min(n);
            let mut low = erf((first as f64 - 0.5 - index[a]) * scale);
            for i in first..end {
                let high = erf((i as f64 + 0.5 - index[a]) * scale);
                weights[a].push(high - low);
                at[a].push(i as usize * strides[a]);
                low = high;
            }
            count[a] = weights[a].len();
        }
        (count, at, weights)
    }

    fn gaussian(&self, index: &Point, sigma: f64, alpha: f64) -> f64 {
        let (count, at, weights) = self.gaussian_box(index, sigma, alpha);
        let data = self.image.data();
        let sum = self.separable(count, &at, &weights, |o| data[o].to_f64());
        let total: f64 = weights
            .iter()
            .take(self.image.geometry().ndim())
            .map(|w| w.iter().sum::<f64>())
            .product();
        sum / total
    }

    fn label_gaussian(&self, index: &Point, sigma: f64, alpha: f64) -> f64 {
        let (count, at, weights) = self.gaussian_box(index, sigma, alpha);
        let ndim = self.image.geometry().ndim();
        let total: usize = count.iter().take(ndim).product();
        let data = self.image.data();
        let mut labels: Vec<(f64, f64)> = Vec::new();
        for n in 0..total {
            let mut rest = n;
            let mut offset = 0;
            let mut weight = 1.0;
            for a in 0..ndim {
                let k = rest % count[a];
                rest /= count[a];
                offset += at[a][k];
                weight *= weights[a][k];
            }
            let label = data[offset].to_f64();
            match labels.binary_search_by(|(l, _)| l.total_cmp(&label)) {
                Ok(k) => labels[k].1 += weight,
                Err(k) => labels.insert(k, (label, weight)),
            }
        }
        labels
            .iter()
            .fold((0.0, 0.0), |best, &(label, weight)| {
                if weight > best.1 {
                    (label, weight)
                } else {
                    best
                }
            })
            .0
    }
}

/// An index reflected about the first and last pixel centres.
fn mirror(i: i64, n: i64) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * n - 2;
    let i = i.rem_euclid(period);
    (if i < n { i } else { period - i }) as usize
}

/// The centred B-spline of an order.
fn bspline(order: u32, x: f64) -> f64 {
    let a = x.abs();
    match order {
        // The support is the one pixel chosen by rounding.
        0 => 1.0,
        1 => (1.0 - a).max(0.0),
        2 => {
            if a < 0.5 {
                0.75 - a * a
            } else if a < 1.5 {
                0.5 * (1.5 - a) * (1.5 - a)
            } else {
                0.0
            }
        }
        3 => {
            if a < 1.0 {
                (4.0 - 6.0 * a * a + 3.0 * a * a * a) / 6.0
            } else if a < 2.0 {
                (2.0 - a).powi(3) / 6.0
            } else {
                0.0
            }
        }
        4 => {
            let s = a * a;
            if a < 0.5 {
                s * (s * 0.25 - 0.625) + 115.0 / 192.0
            } else if a < 1.5 {
                a * (a * (a * (5.0 / 6.0 - a / 6.0) - 1.25) + 5.0 / 24.0) + 55.0 / 96.0
            } else if a < 2.5 {
                (a - 2.5).powi(4) / 24.0
            } else {
                0.0
            }
        }
        _ => {
            let s = a * a;
            if a < 1.0 {
                s * (s * (0.25 - a / 12.0) - 0.5) + 0.55
            } else if a < 2.0 {
                a * (a * (a * (a * (a / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425
            } else if a < 3.0 {
                (3.0 - a).powi(5) / 120.0
            } else {
                0.0
            }
        }
    }
}

/// The coefficients whose B-spline passes through the pixels, with mirrored
/// boundaries, by recursive filtering (Unser, Aldroubi and Eden), as ITK's
/// `BSplineDecompositionImageFilter`.
///
/// # Errors
///
/// If the order exceeds 5 or memory cannot be allocated.
pub fn bspline_coefficients<T: Pixel>(image: &Image<T>, order: u32) -> Result<Vec<f64>> {
    let poles: &[f64] = &match order {
        0 | 1 => vec![],
        2 => vec![8f64.sqrt() - 3.0],
        3 => vec![3f64.sqrt() - 2.0],
        4 => vec![
            (664.0 - 438_976f64.sqrt()).sqrt() + 304f64.sqrt() - 19.0,
            (664.0 + 438_976f64.sqrt()).sqrt() - 304f64.sqrt() - 19.0,
        ],
        5 => vec![
            (135.0 / 2.0 - (17745.0 / 4.0f64).sqrt()).sqrt() + (105.0 / 4.0f64).sqrt() - 13.0 / 2.0,
            (135.0 / 2.0 + (17745.0 / 4.0f64).sqrt()).sqrt() - (105.0 / 4.0f64).sqrt() - 13.0 / 2.0,
        ],
        _ => return Err(Error::invalid("B-spline order must be 0 to 5")),
    };
    let g = image.geometry();
    let mut data = Vec::new();
    data.try_reserve_exact(g.len())
        .map_err(|_| Error::invalid("cannot allocate B-spline coefficients"))?;
    data.extend(image.data().iter().map(|v| v.to_f64()));
    if poles.is_empty() {
        return Ok(data);
    }
    let strides = g.strides();
    for axis in 0..g.ndim() {
        let n = g.size()[axis];
        if n == 1 {
            continue;
        }
        let stride = strides[axis];
        let mut line = vec![0.0; n];
        for block in (0..data.len()).step_by(stride * n) {
            for start in block..block + stride {
                for (k, v) in line.iter_mut().enumerate() {
                    *v = data[start + k * stride];
                }
                filter_line(&mut line, poles);
                for (k, v) in line.iter().enumerate() {
                    data[start + k * stride] = *v;
                }
            }
        }
    }
    Ok(data)
}

fn filter_line(c: &mut [f64], poles: &[f64]) {
    let n = c.len();
    let gain: f64 = poles.iter().map(|z| (1.0 - z) * (1.0 - 1.0 / z)).product();
    for v in c.iter_mut() {
        *v *= gain;
    }
    for &z in poles {
        // The causal start, summed over the mirrored signal.
        let horizon = (1e-10f64.ln() / z.abs().ln()).ceil() as usize;
        c[0] = if horizon < n {
            let mut power = 1.0;
            let mut sum = 0.0;
            for v in &c[..horizon] {
                sum += power * v;
                power *= z;
            }
            sum
        } else {
            let inverse = 1.0 / z;
            let mut power = z;
            let mut back = z.powi(n as i32 - 1);
            let mut sum = c[0] + back * c[n - 1];
            back = back * back * inverse;
            for v in &c[1..n - 1] {
                sum += (power + back) * v;
                power *= z;
                back *= inverse;
            }
            sum / (1.0 - power * power)
        };
        for k in 1..n {
            c[k] += z * c[k - 1];
        }
        c[n - 1] = z / (z * z - 1.0) * (z * c[n - 2] + c[n - 1]);
        for k in (0..n - 1).rev() {
            c[k] = z * (c[k + 1] - c[k]);
        }
    }
}

/// The error function, to about machine precision: the series of Abramowitz and
/// Stegun 7.1.6 near zero and the continued fraction 7.1.14 elsewhere.
#[must_use]
fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a < 2.0 {
        let s = 2.0 * a * a;
        let mut term = a;
        let mut sum = a;
        for k in 1..200 {
            term *= s / f64::from(2 * k + 1);
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        (2.0 / PI.sqrt() * (-a * a).exp() * sum).copysign(x)
    } else if a < 27.0 {
        // erfc, by the modified Lentz method.
        let mut f = a;
        let mut c = a;
        let mut d = 0.0;
        for k in 1..300 {
            let n = f64::from(k) / 2.0;
            d = 1.0 / (a + n * d);
            c = a + n / c;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (1.0 - (-a * a).exp() / PI.sqrt() / f).copysign(x)
    } else if x.is_nan() {
        f64::NAN
    } else {
        1.0f64.copysign(x)
    }
}
