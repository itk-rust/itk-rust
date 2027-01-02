//! Convolution, normalized correlation, and deconvolution (ITK modules
//! `ITKConvolution` and `ITKDeconvolution`).
//!
//! A kernel is an image of the same dimension whose centre is the pixel at
//! `size / 2`; only its values are used, not its spacing, origin, or
//! direction, as in ITK. Results keep the input's pixel type, rounding to
//! nearest for integers where ITK truncates; cast the input to `f32` or `f64`
//! first to keep fractions.

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};
use itk_filter::for_each_chunk;

use crate::distance_fft::{Boundary, Complex, good_length, transform};

/// Settings of [`convolution`] and [`fft_convolution`]. The defaults are ITK's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvolutionOptions {
    /// Scale the kernel to sum to one (`Normalize`).
    pub normalize: bool,
    /// What lies beyond the image's edge.
    pub boundary: Boundary,
    /// Keep only the pixels for which the whole kernel lies inside the image
    /// (`OutputRegionMode` `VALID`; otherwise `SAME`).
    pub valid: bool,
}

/// The kernel's values, as `f64`, and its size padded to four axes.
struct Kernel {
    size: [usize; MAX_DIM],
    data: Vec<f64>,
}

fn kernel_of<K: Pixel>(ndim: usize, kernel: &Image<K>, normalize: bool) -> Result<Kernel> {
    if kernel.geometry().ndim() != ndim {
        return Err(Error::invalid(format!(
            "a {}D kernel for a {ndim}D image",
            kernel.geometry().ndim()
        )));
    }
    let mut data: Vec<f64> = kernel.data().iter().map(|v| v.to_f64()).collect();
    if normalize {
        let sum: f64 = data.iter().sum();
        if sum == 0.0 || !sum.is_finite() {
            return Err(Error::invalid("a kernel that sums to zero has no scale"));
        }
        for v in &mut data {
            *v /= sum;
        }
    }
    Ok(Kernel {
        size: kernel.geometry().size4(),
        data,
    })
}

fn reserved<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| Error::invalid(format!("cannot allocate {len} pixels")))?;
    data.resize(len, value);
    Ok(data)
}

/// The position of `index` in a buffer of size `size`.
fn at(index: [usize; MAX_DIM], size: [usize; MAX_DIM]) -> usize {
    index[0] + size[0] * (index[1] + size[1] * (index[2] + size[2] * index[3]))
}

fn unravel(mut offset: usize, size: [usize; MAX_DIM]) -> [usize; MAX_DIM] {
    size.map(|s| {
        let i = offset % s;
        offset /= s;
        i
    })
}

/// The part of the image a result covers: where it starts and its grid.
fn region(
    geometry: &Geometry,
    kernel: [usize; MAX_DIM],
    valid: bool,
) -> Result<([usize; MAX_DIM], Geometry)> {
    if !valid {
        return Ok(([0; MAX_DIM], geometry.clone()));
    }
    let ndim = geometry.ndim();
    let size = geometry.size4();
    if (0..ndim).any(|a| kernel[a] > size[a]) {
        return Err(Error::invalid(
            "the kernel is larger than the image, so no pixel is valid",
        ));
    }
    let start: [usize; MAX_DIM] = std::array::from_fn(|a| (kernel[a] - 1) / 2);
    let new: Vec<usize> = (0..ndim).map(|a| size[a] - kernel[a] + 1).collect();
    let index: Vec<f64> = start[..ndim].iter().map(|&v| v as f64).collect();
    let out = Geometry::new(&new)?
        .with_spacing(geometry.spacing())?
        .with_origin(&geometry.index_to_point(&index)[..ndim])?
        .with_direction(&geometry.direction())?;
    Ok((start, out))
}

fn to_pixels<T: Pixel>(geometry: Geometry, data: &[f64]) -> Result<Image<T>> {
    Image::new(geometry, data.iter().map(|&v| T::from_f64(v)).collect())
}

/// Convolution by direct summation (ITK's `ConvolutionImageFilter`).
///
/// # Errors
///
/// If the kernel's dimension differs, it sums to zero and is to be normalized,
/// or it is larger than the image in `valid` mode.
pub fn convolution<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    options: ConvolutionOptions,
) -> Result<Image<T>> {
    let geometry = image.geometry();
    let kernel = kernel_of(geometry.ndim(), kernel, options.normalize)?;
    let (start, out) = region(geometry, kernel.size, options.valid)?;
    let size = geometry.size4();
    let out_size = out.size4();
    let centre = kernel.size.map(|k| k / 2);
    let weights = &kernel.data;
    let steps: Vec<[usize; MAX_DIM]> = (0..weights.len())
        .map(|k| unravel(k, kernel.size))
        .collect();
    let mut result = reserved(out.len(), 0.0f64)?;
    for_each_chunk(&mut result, |first, chunk| {
        for (o, value) in chunk.iter_mut().enumerate() {
            let index = unravel(first + o, out_size);
            let mut sum = 0.0;
            for (step, w) in steps.iter().zip(weights) {
                let mut from = [0; MAX_DIM];
                let mut inside = true;
                for a in 0..MAX_DIM {
                    let i = (index[a] + start[a] + centre[a]) as isize - step[a] as isize;
                    match options.boundary.index(i, size[a]) {
                        Some(i) => from[a] = i,
                        None => inside = false,
                    }
                }
                sum += w * if inside {
                    image.data()[at(from, size)].to_f64()
                } else {
                    options.boundary.outside()
                };
            }
            *value = sum;
        }
    });
    to_pixels(out, &result)
}

/// An image padded for transforming, and its kernel's transform.
struct Padded {
    size: [usize; MAX_DIM],
    lower: [usize; MAX_DIM],
    image: Vec<Complex>,
    kernel: Vec<Complex>,
}

impl Padded {
    /// ITK's padding: the image by the kernel's radius on each side, then on to
    /// a length with prime factors of at most five, half of it below.
    fn new<T: Pixel>(image: &Image<T>, kernel: &Kernel, boundary: Boundary) -> Result<Self> {
        let geometry = image.geometry();
        let ndim = geometry.ndim();
        let old = geometry.size4();
        let mut size = [1; MAX_DIM];
        for a in 0..ndim {
            let least = old[a]
                .checked_add(2 * (kernel.size[a] / 2))
                .ok_or_else(|| Error::invalid("the padded size is too large"))?;
            size[a] = good_length(least, 5)?;
        }
        let lower: [usize; MAX_DIM] = std::array::from_fn(|a| (size[a] - old[a]) / 2);
        let len = size
            .iter()
            .try_fold(1usize, |n, &s| n.checked_mul(s))
            .ok_or_else(|| Error::invalid("the padded size is too large"))?;
        let mut data = reserved(len, Complex::default())?;
        for (p, v) in data.iter_mut().enumerate() {
            let index = unravel(p, size);
            let mut from = [0; MAX_DIM];
            let mut inside = true;
            for a in 0..MAX_DIM {
                match boundary.index(index[a] as isize - lower[a] as isize, old[a]) {
                    Some(i) => from[a] = i,
                    None => inside = false,
                }
            }
            v.re = if inside {
                image.data()[at(from, old)].to_f64()
            } else {
                boundary.outside()
            };
        }
        // The kernel's centre goes to pixel zero.
        let mut weights = reserved(len, Complex::default())?;
        for (k, &w) in kernel.data.iter().enumerate() {
            let index = unravel(k, kernel.size);
            let to: [usize; MAX_DIM] =
                std::array::from_fn(|a| (index[a] + size[a] - kernel.size[a] / 2) % size[a]);
            weights[at(to, size)].re += w;
        }
        transform(&mut weights, size, false);
        Ok(Self {
            size,
            lower,
            image: data,
            kernel: weights,
        })
    }

    /// The real values of a padded buffer over the grid `out`, which starts at
    /// `start` in the unpadded image.
    fn crop<T: Pixel>(
        &self,
        data: &[Complex],
        start: [usize; MAX_DIM],
        out: Geometry,
    ) -> Result<Image<T>> {
        Image::from_fn(out, |index| {
            let from: [usize; MAX_DIM] =
                std::array::from_fn(|a| index[a] + start[a] + self.lower[a]);
            T::from_f64(data[at(from, self.size)].re)
        })
    }
}

/// [`convolution`] by multiplying spectra (ITK's `FFTConvolutionImageFilter`),
/// which is faster for large kernels and equal to it within rounding.
///
/// # Errors
///
/// As [`convolution`].
pub fn fft_convolution<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    options: ConvolutionOptions,
) -> Result<Image<T>> {
    let geometry = image.geometry();
    let kernel = kernel_of(geometry.ndim(), kernel, options.normalize)?;
    let (start, out) = region(geometry, kernel.size, options.valid)?;
    let mut padded = Padded::new(image, &kernel, options.boundary)?;
    transform(&mut padded.image, padded.size, false);
    let mut data = std::mem::take(&mut padded.image);
    for (v, h) in data.iter_mut().zip(&padded.kernel) {
        *v = v.times(*h);
    }
    transform(&mut data, padded.size, true);
    padded.crop(&data, start, out)
}

/// When [`fft_normalized_correlation`] reports zero for lack of overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CorrelationOptions {
    /// The fewest overlapping pixels (`RequiredNumberOfOverlappingPixels`).
    pub required_overlapping_pixels: usize,
    /// The smallest share of the largest overlap
    /// (`RequiredFractionOfOverlappingPixels`).
    pub required_fraction_of_overlapping_pixels: f64,
}

/// An image under a mask: which pixels count and their values less the mean.
struct Masked {
    size: [usize; MAX_DIM],
    mask: Vec<f64>,
    values: Vec<f64>,
    /// The sum of the squared values: the scale of rounding errors.
    energy: f64,
}

impl Masked {
    fn new<T: Pixel>(image: &Image<T>, mask: Option<&Image<u8>>) -> Result<Self> {
        let mask: Vec<f64> = match mask {
            None => vec![1.0; image.geometry().len()],
            Some(m) => {
                if !image.geometry().same_grid(m.geometry()) {
                    return Err(Error::invalid("a mask does not occupy its image's grid"));
                }
                m.data()
                    .iter()
                    .map(|&v| f64::from(u8::from(v != 0)))
                    .collect()
            }
        };
        let count: f64 = mask.iter().sum();
        let total: f64 = image
            .data()
            .iter()
            .zip(&mask)
            .map(|(v, m)| if *m > 0.0 { v.to_f64() } else { 0.0 })
            .sum();
        let mean = total / count.max(1.0);
        let values: Vec<f64> = image
            .data()
            .iter()
            .zip(&mask)
            .map(|(v, m)| if *m > 0.0 { v.to_f64() - mean } else { 0.0 })
            .collect();
        let energy = values.iter().map(|v| v * v).sum();
        Ok(Self {
            size: image.geometry().size4(),
            mask,
            values,
            energy,
        })
    }

    /// The spectra of the mask, the values, and their squares, zero padded.
    fn spectra(&self, size: [usize; MAX_DIM], len: usize) -> Result<[Vec<Complex>; 3]> {
        let spectrum = |f: &dyn Fn(usize) -> f64| {
            let mut data = reserved(len, Complex::default())?;
            for p in 0..self.mask.len() {
                data[at(unravel(p, self.size), size)] = Complex::new(f(p), 0.0);
            }
            transform(&mut data, size, false);
            Ok::<_, Error>(data)
        };
        Ok([
            spectrum(&|p| self.mask[p])?,
            spectrum(&|p| self.values[p])?,
            spectrum(&|p| self.values[p] * self.values[p])?,
        ])
    }
}

/// The normalized correlation of `moving` with `fixed` at every shift at which
/// they overlap, over the pixels that both masks include (ITK's
/// `MaskedFFTNormalizedCorrelationImageFilter`, after Padfield). A non-zero
/// mask value includes a pixel; no mask includes all.
///
/// The result has `fixed + moving - 1` pixels along each axis. Pixel `p` holds
/// the correlation with `moving`'s first pixel on `fixed`'s pixel
/// `p - (moving - 1)`, and lies at the physical position of the centre of
/// `moving` so placed. Where either image is constant over the overlap, or the
/// overlap is too small, the value is zero; ITK can leave rounding residue of a
/// few millionths where an image is constant.
///
/// # Errors
///
/// If the dimensions differ, the spacings or directions differ, a mask is not
/// on its image's grid, or the fraction is not within 0 to 1.
pub fn masked_fft_normalized_correlation<T: Pixel, U: Pixel>(
    fixed: &Image<T>,
    moving: &Image<U>,
    fixed_mask: Option<&Image<u8>>,
    moving_mask: Option<&Image<u8>>,
    options: CorrelationOptions,
) -> Result<Image<f64>> {
    let (a, b) = (fixed.geometry(), moving.geometry());
    let ndim = a.ndim();
    let same = |x: &[f64], y: &[f64]| {
        x.iter()
            .zip(y)
            .all(|(x, y)| (x - y).abs() <= 1e-5 * x.abs().max(1.0))
    };
    if b.ndim() != ndim || !same(a.spacing(), b.spacing()) || !same(&a.direction(), &b.direction())
    {
        return Err(Error::invalid(
            "the images need the same dimension, spacing, and direction",
        ));
    }
    let fraction = options.required_fraction_of_overlapping_pixels;
    if !(0.0..=1.0).contains(&fraction) {
        return Err(Error::invalid("the overlap fraction must be from 0 to 1"));
    }
    let fixed_part = Masked::new(fixed, fixed_mask)?;
    let moving_part = Masked::new(moving, moving_mask)?;
    let moving_size = b.size4();
    let combined: Vec<usize> = (0..ndim).map(|k| a.size()[k] + b.size()[k] - 1).collect();
    let shift: Vec<f64> = (0..ndim)
        .map(|k| -((moving_size[k] - 1) as f64) / 2.0)
        .collect();
    let out = Geometry::new(&combined)?
        .with_spacing(a.spacing())?
        .with_origin(&a.index_to_point(&shift)[..ndim])?
        .with_direction(&a.direction())?;
    let mut size = [1; MAX_DIM];
    for (s, &n) in size.iter_mut().zip(&combined) {
        *s = good_length(n, 5)?;
    }
    let len = size
        .iter()
        .try_fold(1usize, |n, &s| n.checked_mul(s))
        .ok_or_else(|| Error::invalid("the padded size is too large"))?;
    let [fm, fv, fs] = fixed_part.spectra(size, len)?;
    let [mm, mv, ms] = moving_part.spectra(size, len)?;
    // The sum over the overlap of the product, at every shift.
    let correlate = |x: &[Complex], y: &[Complex]| {
        let mut data: Vec<Complex> = x.iter().zip(y).map(|(x, y)| x.times(y.conj())).collect();
        transform(&mut data, size, true);
        data
    };
    let count = correlate(&fm, &mm);
    let sum_f = correlate(&fv, &mm);
    let sum_m = correlate(&fm, &mv);
    let squares_f = correlate(&fs, &mm);
    let squares_m = correlate(&fm, &ms);
    let products = correlate(&fv, &mv);

    // Where pixel p of the result is in the circular buffer.
    let out_size = out.size4();
    let lag = |p: usize| {
        let index = unravel(p, out_size);
        at(
            std::array::from_fn(|k| (index[k] + size[k] - (moving_size[k] - 1)) % size[k]),
            size,
        )
    };
    let largest = (0..out.len())
        .map(|p| count[lag(p)].re.round())
        .fold(0.0, f64::max);
    // ITK rounds the share of the largest overlap down to whole pixels.
    let required = (options.required_overlapping_pixels as f64)
        .max((fraction * largest).floor())
        .max(1.0);
    let mut result = reserved(out.len(), 0.0f64)?;
    for (p, value) in result.iter_mut().enumerate() {
        let q = lag(p);
        let n = count[q].re.round();
        if n < required {
            continue;
        }
        let (f, m) = (sum_f[q].re, sum_m[q].re);
        let spread_f = squares_f[q].re - f * f / n;
        let spread_m = squares_m[q].re - m * m / n;
        // Smaller spreads are rounding left over from the transforms.
        if spread_f <= 1e-11 * fixed_part.energy || spread_m <= 1e-11 * moving_part.energy {
            continue;
        }
        let numerator = products[q].re - f * m / n;
        *value = (numerator / (spread_f * spread_m).sqrt()).clamp(-1.0, 1.0);
    }
    Image::new(out, result)
}

/// [`masked_fft_normalized_correlation`] of whole images (ITK's
/// `FFTNormalizedCorrelationImageFilter`).
///
/// # Errors
///
/// As [`masked_fft_normalized_correlation`].
pub fn fft_normalized_correlation<T: Pixel, U: Pixel>(
    fixed: &Image<T>,
    moving: &Image<U>,
    options: CorrelationOptions,
) -> Result<Image<f64>> {
    masked_fft_normalized_correlation(fixed, moving, None, None, options)
}

/// Settings shared by the deconvolutions. The defaults are ITK's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeconvolutionOptions {
    /// Scale the kernel to sum to one (`Normalize`).
    pub normalize: bool,
    /// What lies beyond the image's edge.
    pub boundary: Boundary,
}

fn prepare<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    options: DeconvolutionOptions,
) -> Result<Padded> {
    let kernel = kernel_of(image.geometry().ndim(), kernel, options.normalize)?;
    Padded::new(image, &kernel, options.boundary)
}

/// A deconvolution that divides spectra: `solve(observed, kernel)`.
fn spectral<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    options: DeconvolutionOptions,
    solve: impl Fn(Complex, Complex) -> Complex,
) -> Result<Image<T>> {
    let mut padded = prepare(image, kernel, options)?;
    let mut data = std::mem::take(&mut padded.image);
    transform(&mut data, padded.size, false);
    for (g, h) in data.iter_mut().zip(&padded.kernel) {
        *g = solve(*g, *h);
    }
    transform(&mut data, padded.size, true);
    padded.crop(&data, [0; MAX_DIM], image.geometry().clone())
}

fn check_parameter(value: f64, name: &str) -> Result<()> {
    if value >= 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid(format!("{name} must be zero or positive")))
    }
}

/// Divides by the kernel's spectrum where its magnitude reaches `threshold`
/// (`KernelZeroMagnitudeThreshold`, by default 1e-4 in ITK), and gives zero
/// elsewhere (ITK's `InverseDeconvolutionImageFilter`).
///
/// # Errors
///
/// If the kernel's dimension differs, it cannot be normalized, or the threshold
/// is negative.
pub fn inverse_deconvolution<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    threshold: f64,
    options: DeconvolutionOptions,
) -> Result<Image<T>> {
    check_parameter(threshold, "the threshold")?;
    spectral(image, kernel, options, |g, h| {
        let d = h.norm();
        if d.sqrt() >= threshold && d > 0.0 {
            g.times(h.conj()).scaled(1.0 / d)
        } else {
            Complex::default()
        }
    })
}

/// `g conj(h) / denominator`, or zero for a denominator that is too small.
fn regularized(g: Complex, h: Complex, denominator: f64, threshold: f64) -> Complex {
    if denominator.abs() >= threshold && denominator != 0.0 && denominator.is_finite() {
        g.times(h.conj()).scaled(1.0 / denominator)
    } else {
        Complex::default()
    }
}

/// Least squares with a penalty of `regularization` on the result's energy
/// (ITK's `TikhonovDeconvolutionImageFilter`; `RegularizationConstant` is 0 by
/// default). Frequencies whose denominator is below `threshold` (1e-4 by
/// default in ITK) give zero.
///
/// # Errors
///
/// As [`inverse_deconvolution`], for either parameter.
pub fn tikhonov_deconvolution<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    regularization: f64,
    threshold: f64,
    options: DeconvolutionOptions,
) -> Result<Image<T>> {
    check_parameter(regularization, "the regularization")?;
    check_parameter(threshold, "the threshold")?;
    spectral(image, kernel, options, |g, h| {
        regularized(g, h, h.norm() + regularization, threshold)
    })
}

/// Wiener's filter for noise of the given variance (ITK's
/// `WienerDeconvolutionImageFilter`; `NoiseVariance` is 0 by default), with the
/// signal power estimated at each frequency as the observed power less the
/// variance, as ITK does. Frequencies whose denominator is below `threshold`
/// give zero.
///
/// # Errors
///
/// As [`inverse_deconvolution`], for either parameter.
pub fn wiener_deconvolution<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    noise_variance: f64,
    threshold: f64,
    options: DeconvolutionOptions,
) -> Result<Image<T>> {
    check_parameter(noise_variance, "the noise variance")?;
    check_parameter(threshold, "the threshold")?;
    spectral(image, kernel, options, |g, h| {
        let noise = if noise_variance == 0.0 {
            0.0
        } else {
            noise_variance / (g.norm() - noise_variance)
        };
        regularized(g, h, h.norm() + noise, threshold)
    })
}

/// `g - H f` corrections of step `alpha`, from the observed image, keeping the
/// estimate non-negative if `project`.
fn landweber<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    alpha: f64,
    iterations: usize,
    project: bool,
    options: DeconvolutionOptions,
) -> Result<Image<T>> {
    if !alpha.is_finite() {
        return Err(Error::invalid("alpha must be finite"));
    }
    let padded = prepare(image, kernel, options)?;
    let mut observed = padded.image.clone();
    transform(&mut observed, padded.size, false);
    let mut estimate = padded.image.clone();
    for _ in 0..iterations {
        let mut spectrum = estimate;
        transform(&mut spectrum, padded.size, false);
        for ((f, &g), &h) in spectrum.iter_mut().zip(&observed).zip(&padded.kernel) {
            let residual = g.minus(h.times(*f));
            *f = f.plus(h.conj().times(residual).scaled(alpha));
        }
        transform(&mut spectrum, padded.size, true);
        for v in &mut spectrum {
            v.im = 0.0;
            if project && v.re < 0.0 {
                v.re = 0.0;
            }
        }
        estimate = spectrum;
    }
    padded.crop(&estimate, [0; MAX_DIM], image.geometry().clone())
}

/// Landweber's iteration (ITK's `LandweberDeconvolutionImageFilter`; ITK's
/// defaults are `alpha` 0.1 and one iteration). It converges for
/// `0 < alpha < 2 / max|H|^2`.
///
/// # Errors
///
/// If the kernel's dimension differs, it cannot be normalized, or `alpha` is not
/// finite.
pub fn landweber_deconvolution<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    alpha: f64,
    iterations: usize,
    options: DeconvolutionOptions,
) -> Result<Image<T>> {
    landweber(image, kernel, alpha, iterations, false, options)
}

/// [`landweber_deconvolution`] with negative values set to zero after every
/// iteration (ITK's `ProjectedLandweberDeconvolutionImageFilter`).
///
/// # Errors
///
/// As [`landweber_deconvolution`].
pub fn projected_landweber_deconvolution<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    alpha: f64,
    iterations: usize,
    options: DeconvolutionOptions,
) -> Result<Image<T>> {
    landweber(image, kernel, alpha, iterations, true, options)
}

/// The Richardson-Lucy iteration, from the observed image (ITK's
/// `RichardsonLucyDeconvolutionImageFilter`; ITK's default is one iteration).
///
/// As in ITK, the ratio of the observed image to the blurred estimate is zero
/// where the latter is below 1e-5, so the result depends on the scale of very
/// small intensities and is zero where the data are negative.
///
/// # Errors
///
/// If the kernel's dimension differs or it cannot be normalized.
pub fn richardson_lucy_deconvolution<T: Pixel, K: Pixel>(
    image: &Image<T>,
    kernel: &Image<K>,
    iterations: usize,
    options: DeconvolutionOptions,
) -> Result<Image<T>> {
    let padded = prepare(image, kernel, options)?;
    let observed = padded.image.clone();
    let mut estimate = padded.image.clone();
    for _ in 0..iterations {
        let mut ratio = estimate.clone();
        transform(&mut ratio, padded.size, false);
        for (f, &h) in ratio.iter_mut().zip(&padded.kernel) {
            *f = f.times(h);
        }
        transform(&mut ratio, padded.size, true);
        for (r, &g) in ratio.iter_mut().zip(&observed) {
            let blurred = r.re;
            *r = Complex::new(if blurred < 1e-5 { 0.0 } else { g.re / blurred }, 0.0);
        }
        transform(&mut ratio, padded.size, false);
        for (f, &h) in ratio.iter_mut().zip(&padded.kernel) {
            *f = f.times(h.conj());
        }
        transform(&mut ratio, padded.size, true);
        for (e, r) in estimate.iter_mut().zip(&ratio) {
            e.re *= r.re;
        }
    }
    padded.crop(&estimate, [0; MAX_DIM], image.geometry().clone())
}
