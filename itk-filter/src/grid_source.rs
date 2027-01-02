//! Synthetic images: ITK's `ITKImageSources` module. The grid, which ITK sets
//! with `Size`, `Spacing`, `Origin`, and `Direction`, is a [`Geometry`].
//!
//! Integer results are rounded to nearest and saturated, where ITK truncates
//! them.

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

use crate::grid_common::{check_len, check_output, generate};

fn check_positive(what: &str, ndim: usize, values: &[f64]) -> Result<()> {
    check_len(what, ndim, values.len())?;
    if values.iter().all(|v| v.is_finite() && *v > 0.0) {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "{what} must be positive and finite"
        )))
    }
}

fn check_finite(what: &str, values: &[f64]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::invalid(format!("{what} must be finite")))
    }
}

/// The physical point of a pixel.
fn point(geometry: &Geometry, index: [usize; MAX_DIM]) -> [f64; MAX_DIM] {
    geometry.index_to_point(&index.map(|v| v as f64))
}

/// The sum over the axes of the squared distance from `mean` in sigmas.
fn squared(point: &[f64; MAX_DIM], sigma: &[f64], mean: &[f64]) -> f64 {
    point
        .iter()
        .zip(sigma)
        .zip(mean)
        .map(|((x, s), m)| ((x - m) / s).powi(2))
        .sum()
}

/// A Gaussian blob in physical space, as ITK's `GaussianImageSource` makes:
/// `scale * exp(-sum(((x - mean) / sigma)^2) / 2)`, divided when `normalized`
/// by `prod(sigma * sqrt(2 pi))`. The axes of the blob are the physical ones.
///
/// ITK's defaults are a sigma of 16 and a mean of 32 on each axis, and a scale
/// of 255.
///
/// # Errors
///
/// If the counts differ from the dimension, a sigma is not positive, a value is
/// not finite, or the image would have more than 2^31 pixels.
pub fn gaussian_image_source<T: Pixel>(
    geometry: &Geometry,
    sigma: &[f64],
    mean: &[f64],
    scale: f64,
    normalized: bool,
) -> Result<Image<T>> {
    let ndim = geometry.ndim();
    check_positive("sigma", ndim, sigma)?;
    check_len("mean", ndim, mean.len())?;
    check_finite("mean", mean)?;
    check_finite("scale", &[scale])?;
    let factor = if normalized {
        sigma
            .iter()
            .fold(scale, |f, s| f / (s * std::f64::consts::TAU.sqrt()))
    } else {
        scale
    };
    generate(geometry.clone(), |i| {
        let x = point(geometry, i);
        T::from_f64(factor * (-0.5 * squared(&x, sigma, mean)).exp())
    })
}

/// A Gabor kernel, as ITK's `GaborImageSource` makes: a Gaussian envelope times
/// a cosine of `frequency` cycles per physical unit along the first physical
/// axis, with its phase zero at the mean. With `imaginary_part`, a sine.
///
/// ITK's defaults are a sigma of 16 and a mean of 32 on each axis, and a
/// frequency of 0.4.
///
/// # Errors
///
/// As [`gaussian_image_source`].
pub fn gabor_image_source<T: Pixel>(
    geometry: &Geometry,
    sigma: &[f64],
    mean: &[f64],
    frequency: f64,
    imaginary_part: bool,
) -> Result<Image<T>> {
    let ndim = geometry.ndim();
    check_positive("sigma", ndim, sigma)?;
    check_len("mean", ndim, mean.len())?;
    check_finite("mean", mean)?;
    check_finite("frequency", &[frequency])?;
    generate(geometry.clone(), |i| {
        let x = point(geometry, i);
        let phase = std::f64::consts::TAU * frequency * (x[0] - mean[0]);
        let wave = if imaginary_part {
            phase.sin()
        } else {
            phase.cos()
        };
        T::from_f64((-0.5 * squared(&x, sigma, mean)).exp() * wave)
    })
}

/// Settings of [`grid_image_source`], with ITK's names. Each slice has one
/// value for each axis.
#[derive(Clone, Copy, Debug)]
pub struct GridSource<'a> {
    /// Width of the lines, physical units. ITK's default is 0.5.
    pub sigma: &'a [f64],
    /// Distance between lines, physical units. ITK's default is 4.
    pub grid_spacing: &'a [f64],
    /// Position of the first line. ITK's default is 0. A value above the grid
    /// spacing counts as the grid spacing, as in ITK.
    pub grid_offset: &'a [f64],
    /// The value away from the lines. ITK's default is 255.
    pub scale: f64,
    /// Which axes have lines. ITK's default is all of them.
    pub which_dimensions: &'a [bool],
}

/// The most line evaluations along one axis.
const GRID_LIMIT: usize = 1 << 27;

/// One axis's profile: 1 minus the Gaussian lines, scaled so that the strongest
/// pixel is 0.
fn profile(
    n: usize,
    step: f64,
    extent: f64,
    sigma: f64,
    spacing: f64,
    offset: f64,
) -> Result<Vec<f64>> {
    // ITK places lines 0 ..= ceil(extent / spacing) + 1.
    let last = (extent / spacing).ceil() + 1.0;
    // Beyond 40 sigma a line adds nothing an f64 can hold.
    let reach = 40.0 * sigma;
    let window = (2.0 * reach / spacing + 3.0).min(last + 1.0);
    if !(window.is_finite() && window * n as f64 <= GRID_LIMIT as f64) {
        return Err(Error::invalid("the grid has too many lines"));
    }
    let mut sums: Vec<f64> = (0..n)
        .map(|j| {
            let x = step * j as f64 - offset;
            let from = ((x - reach) / spacing).floor().clamp(0.0, last) as u64;
            let to = ((x + reach) / spacing).ceil().clamp(0.0, last) as u64;
            (from..=to)
                .map(|k| (-0.5 * ((x - k as f64 * spacing) / sigma).powi(2)).exp())
                .sum()
        })
        .collect();
    let peak = sums.iter().copied().fold(0.0, f64::max);
    if peak <= 0.0 {
        return Err(Error::invalid("no grid line reaches the image"));
    }
    for s in &mut sums {
        *s = 1.0 - *s / peak;
    }
    Ok(sums)
}

/// A grid of dark Gaussian lines, as ITK's `GridImageSource` makes with its
/// default Gaussian kernel. The value is `scale` times the product over the
/// chosen axes of `1 - s / max(s)`, where `s` sums the lines at
/// `offset + k * grid_spacing`, `k = 0 ..= ceil(size * spacing / grid_spacing) + 1`.
///
/// As in ITK, a pixel's position along axis *a* is
/// `index[a] * spacing[a] * direction[a][a]`: the origin does not move the
/// lines, and for a direction far from the identity they are not a picture of
/// physical space.
///
/// # Errors
///
/// If the counts differ from the dimension, a sigma or grid spacing is not
/// positive, no line reaches the image, or the work or the image would be too
/// large.
pub fn grid_image_source<T: Pixel>(geometry: &Geometry, grid: &GridSource<'_>) -> Result<Image<T>> {
    let ndim = geometry.ndim();
    check_positive("sigma", ndim, grid.sigma)?;
    check_positive("grid spacing", ndim, grid.grid_spacing)?;
    check_len("grid offset", ndim, grid.grid_offset.len())?;
    check_finite("grid offset", grid.grid_offset)?;
    check_len("which dimensions", ndim, grid.which_dimensions.len())?;
    check_finite("scale", &[grid.scale])?;
    check_output(geometry.size())?;
    let mut profiles: [Vec<f64>; MAX_DIM] = Default::default();
    for a in 0..ndim {
        if grid.which_dimensions[a] {
            let n = geometry.size()[a];
            profiles[a] = profile(
                n,
                geometry.spacing()[a] * geometry.direction_at(a, a),
                n as f64 * geometry.spacing()[a],
                grid.sigma[a],
                grid.grid_spacing[a],
                grid.grid_offset[a].min(grid.grid_spacing[a]),
            )?;
        }
    }
    generate(geometry.clone(), |i| {
        let value = profiles
            .iter()
            .zip(i)
            .filter_map(|(p, k)| p.get(k))
            .fold(grid.scale, |v, &f| v * f);
        T::from_f64(value)
    })
}

/// The physical coordinates of every pixel, as ITK's
/// `PhysicalPointImageSource` makes. ITK makes one vector image; here each
/// component is an image of its own, the first being *x*.
///
/// # Errors
///
/// If an image would have more than 2^31 pixels.
pub fn physical_point_image_source<T: Pixel>(geometry: &Geometry) -> Result<Vec<Image<T>>> {
    (0..geometry.ndim())
        .map(|a| generate(geometry.clone(), |i| T::from_f64(point(geometry, i)[a])))
        .collect()
}
