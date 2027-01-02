//! The discrete Gaussian of T. Lindeberg, "Scale-space for discrete signals"
//! (1990), whose coefficients are `exp(-t) I_n(t)` with `I_n` the modified
//! Bessel function, and its derivatives; binomial blurring.

use itk_core::{Error, Image, MAX_DIM, Pixel, Result};

use crate::smooth::{correlate, filter_lines, per_axis, to_f32, to_f64};

/// How far the discrete Gaussian filters take their kernels. The defaults are
/// ITK's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscreteGaussianOptions {
    /// The kernel stops growing once it holds this much less than all of the
    /// Gaussian. Between 0 and 1.
    pub maximum_error: f64,
    /// The kernel also stops once one side, with the centre, exceeds this many
    /// coefficients. At most 4096.
    pub maximum_kernel_width: usize,
    /// Whether variances are in square millimetres (else in square pixels).
    pub use_image_spacing: bool,
}

impl Default for DiscreteGaussianOptions {
    fn default() -> Self {
        Self {
            maximum_error: 0.01,
            maximum_kernel_width: 32,
            use_image_spacing: true,
        }
    }
}

/// `exp(-t) I_n(t)` for `n` from 0 to `count - 1`, by Miller's downward
/// recurrence, normalised with `I_0 + 2 I_1 + 2 I_2 + ... = exp(t)`.
fn scaled_bessel(t: f64, count: usize) -> Vec<f64> {
    let mut values = vec![0.0; count];
    if t < 1e-8 {
        values[0] = 1.0 - t;
        if let Some(v) = values.get_mut(1) {
            *v = t / 2.0;
        }
        return values;
    }
    // Far enough out that the terms beyond do not matter.
    let start = count + (20.0 * t.sqrt()) as usize + 50;
    let (mut above, mut here, mut total) = (0.0, 1e-30, 0.0);
    for n in (0..=start).rev() {
        if n < count {
            values[n] = here;
        }
        total += if n == 0 { here } else { 2.0 * here };
        if n == 0 {
            break;
        }
        let below = above + 2.0 * n as f64 / t * here;
        above = here;
        here = below;
        if here > 1e100 {
            above *= 1e-100;
            here *= 1e-100;
            total *= 1e-100;
            for v in &mut values {
                *v *= 1e-100;
            }
        }
    }
    for v in &mut values {
        *v /= total;
    }
    values
}

/// The coefficients of ITK's `GaussianOperator`: the discrete Gaussian of the
/// given variance in square pixels, normalised to sum to one. The length is odd
/// and the centre is the middle element.
///
/// The kernel grows until it holds `1 - maximum_error` of the Gaussian or one
/// side exceeds `maximum_kernel_width` coefficients. ITK computes the Bessel
/// functions less accurately: above a variance of about 50 square pixels its
/// coefficients are off (by 0.1% of the peak at 100) and these are not.
///
/// # Errors
///
/// If the variance is negative or above 1e8, `maximum_error` is not between 0
/// and 1, or the width exceeds 4096.
pub fn gaussian_operator(
    variance: f64,
    maximum_error: f64,
    maximum_kernel_width: usize,
) -> Result<Vec<f64>> {
    if !(0.0..=1e8).contains(&variance) {
        return Err(Error::invalid("variance must be from 0 to 1e8 pixels"));
    }
    if !(maximum_error > 0.0 && maximum_error < 1.0) {
        return Err(Error::invalid("maximum error must be between 0 and 1"));
    }
    if maximum_kernel_width > 4096 {
        return Err(Error::invalid("maximum kernel width exceeds 4096"));
    }
    let bessel = scaled_bessel(variance, maximum_kernel_width.max(1) + 1);
    let mut half = vec![bessel[0], bessel[1]];
    let mut sum = bessel[0] + 2.0 * bessel[1];
    for &c in &bessel[2..] {
        if sum >= 1.0 - maximum_error {
            break;
        }
        half.push(c);
        sum += 2.0 * c;
        if c <= 0.0 || half.len() > maximum_kernel_width {
            break;
        }
    }
    Ok(half[1..]
        .iter()
        .rev()
        .chain(&half)
        .map(|c| c / sum)
        .collect())
}

/// The weights of ITK's `DerivativeOperator`: `weights[k]` multiplies the pixel
/// at `k - radius` from the one being computed. Order 1 is `[-0.5, 0, 0.5]` and
/// order 2 is `[1, -2, 1]`; higher orders combine them.
///
/// # Errors
///
/// If the order exceeds 16.
pub fn derivative_operator(order: usize) -> Result<Vec<f64>> {
    if order > 16 {
        return Err(Error::invalid("derivative order exceeds 16"));
    }
    let combine = |a: &[f64], b: [f64; 3]| {
        let mut out = vec![0.0; a.len() + 2];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                out[i + j] += x * y;
            }
        }
        out
    };
    let mut out = vec![1.0];
    for _ in 0..order / 2 {
        out = combine(&out, [1.0, -2.0, 1.0]);
    }
    if order % 2 == 1 {
        out = combine(&out, [-0.5, 0.0, 0.5]);
    }
    Ok(out)
}

/// A variance along `axis` in square pixels.
fn pixel_variance(variance: f64, spacing: f64, options: &DiscreteGaussianOptions) -> f64 {
    if options.use_image_spacing {
        variance / (spacing * spacing)
    } else {
        variance
    }
}

/// Gaussian smoothing by convolution with [`gaussian_operator`] along every
/// axis, as ITK's `DiscreteGaussianImageFilter`. `variance` holds one value for
/// all axes or one for each, in square millimetres unless the options say
/// otherwise.
///
/// The result is `f32`; ITK by default returns the input type, truncating.
///
/// # Errors
///
/// As [`gaussian_operator`], or if the number of variances is wrong.
pub fn discrete_gaussian<T: Pixel>(
    image: &Image<T>,
    variance: &[f64],
    options: &DiscreteGaussianOptions,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let variance = per_axis(variance, ndim, "variance")?;
    let mut data = to_f64(image);
    for (axis, &v) in variance.iter().enumerate().take(ndim) {
        let kernel = gaussian_operator(
            pixel_variance(v, geometry.spacing()[axis], options),
            options.maximum_error,
            options.maximum_kernel_width,
        )?;
        correlate(&mut data, geometry, axis, &kernel);
    }
    to_f32(geometry, &data)
}

/// A derivative of the discrete Gaussian, as ITK's
/// `DiscreteGaussianDerivativeImageFilter`: along each axis the
/// [`gaussian_operator`] kernel is differenced `order` times.
///
/// `variance` is as in [`discrete_gaussian`]. As in ITK the derivative is per
/// pixel whatever the spacing, and `normalize_across_scale` multiplies it by the
/// standard deviation in pixels to the power of the order. Unlike ITK 5.4,
/// which returns the negative of an odd derivative (a ramp that rises gets a
/// negative first derivative), the sign here is that of the derivative.
///
/// As in ITK, the differenced kernel is cut off at the width of the Gaussian, so
/// part of it is lost: with the default `maximum_error` of 0.01 the slope of a
/// ramp comes out 6 % low at variance 2. A smaller `maximum_error` reduces
/// this.
///
/// # Errors
///
/// As [`gaussian_operator`] and [`derivative_operator`], or if the number of
/// variances or orders is wrong.
pub fn discrete_gaussian_derivative<T: Pixel>(
    image: &Image<T>,
    variance: &[f64],
    order: &[usize],
    normalize_across_scale: bool,
    options: &DiscreteGaussianOptions,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let variance = per_axis(variance, ndim, "variance")?;
    if order.len() != ndim {
        return Err(Error::invalid(format!(
            "order needs {ndim} values, got {}",
            order.len()
        )));
    }
    let mut data = to_f64(image);
    let mut scale = 1.0;
    for (axis, (&v, &n)) in variance.iter().zip(order).enumerate() {
        let t = pixel_variance(v, geometry.spacing()[axis], options);
        let gaussian = gaussian_operator(t, options.maximum_error, options.maximum_kernel_width)?;
        if normalize_across_scale {
            scale *= t.powf(n as f64 / 2.0);
        }
        if n == 0 {
            correlate(&mut data, geometry, axis, &gaussian);
            continue;
        }
        let difference = derivative_operator(n)?;
        let radius = gaussian.len() / 2;
        let half = difference.len() / 2;
        let reach = radius + half.saturating_sub(1);
        let kernel: Vec<f64> = (0..=2 * reach)
            .map(|k| {
                difference
                    .iter()
                    .enumerate()
                    .map(|(j, d)| {
                        // The Gaussian at `(k - reach) - (j - half)`, its ends repeated.
                        let at = (k + radius + half).saturating_sub(reach + j);
                        d * gaussian[at.min(2 * radius)]
                    })
                    .sum()
            })
            .collect();
        correlate(&mut data, geometry, axis, &kernel);
    }
    for v in &mut data {
        *v *= scale;
    }
    to_f32(geometry, &data)
}

/// Blurs with repeated nearest-neighbour averaging, as ITK's
/// `BinomialBlurImageFilter`: each repetition averages every pixel with its
/// next neighbour and then with its previous one, along every axis.
///
/// The result is `f32`; ITK by default returns the input type, truncating.
///
/// # Errors
///
/// If there are more than 10000 repetitions.
pub fn binomial_blur<T: Pixel>(image: &Image<T>, repetitions: usize) -> Result<Image<f32>> {
    if repetitions > 10_000 {
        return Err(Error::invalid("more than 10000 repetitions"));
    }
    let geometry = image.geometry();
    let mut data = to_f64(image);
    for axis in 0..MAX_DIM.min(geometry.ndim()) {
        // The axes do not interact, so all repetitions of one can be done at once.
        filter_lines(&mut data, geometry, axis, |line, out| {
            out.copy_from_slice(line);
            for _ in 0..repetitions {
                for i in 1..out.len() {
                    out[i - 1] = (out[i - 1] + out[i]) / 2.0;
                }
                for i in (1..out.len()).rev() {
                    out[i] = (out[i - 1] + out[i]) / 2.0;
                }
            }
        });
    }
    to_f32(geometry, &data)
}
