//! Derivatives, edges, sharpening, and other local features.

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

use crate::smooth::{Grid, box_offsets, correlate, tabulate, to_f32, to_f64};
use crate::smooth_gaussian::{DiscreteGaussianOptions, derivative_operator, discrete_gaussian};
use crate::smooth_recursive::smoothing_recursive_gaussian;

/// The derivative of the given order along one axis by central differences, as
/// ITK's `DerivativeImageFilter`. Order 0 copies the image.
///
/// With `use_image_spacing` the result is divided by the spacing to the power of
/// the order. ITK 5.4 divides by the spacing once whatever the order, so its
/// higher derivatives (and its order 0) differ unless the spacing is 1.
///
/// # Errors
///
/// If the axis does not exist or the order exceeds 16.
pub fn derivative<T: Pixel>(
    image: &Image<T>,
    axis: usize,
    order: usize,
    use_image_spacing: bool,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    if axis >= geometry.ndim() {
        return Err(Error::invalid(format!("no axis {axis}")));
    }
    let mut kernel = derivative_operator(order)?;
    if use_image_spacing {
        let scale = geometry.spacing()[axis].powi(-(order as i32));
        for w in &mut kernel {
            *w *= scale;
        }
    }
    let mut data = to_f64(image);
    correlate(&mut data, geometry, axis, &kernel);
    to_f32(geometry, &data)
}

/// The inner product of `kernel` with the box of the given radius around each
/// pixel, as ITK's `NeighborhoodOperatorImageFilter`. The kernel holds one
/// weight per pixel of the box, the first axis varying fastest.
///
/// # Errors
///
/// If the counts do not match the dimension and radius, or the box is larger
/// than about a million pixels.
pub fn neighborhood_operator<T: Pixel>(
    image: &Image<T>,
    radius: &[usize],
    kernel: &[f64],
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    if radius.len() != geometry.ndim() {
        return Err(Error::invalid(format!(
            "radius needs {} values, got {}",
            geometry.ndim(),
            radius.len()
        )));
    }
    let offsets = box_offsets(radius)?;
    if kernel.len() != offsets.len() {
        return Err(Error::invalid(format!(
            "kernel needs {} values, got {}",
            offsets.len(),
            kernel.len()
        )));
    }
    let grid = Grid::new(geometry);
    let data = to_f64(image);
    let out = tabulate(geometry.len(), |offset| {
        let index = grid.index(offset);
        offsets
            .iter()
            .zip(kernel)
            .map(|(delta, w)| w * data[grid.clamped(&index, delta)])
            .sum::<f64>() as f32
    });
    Image::new(geometry.clone(), out)
}

/// The magnitude of the Sobel gradient of a 2D or 3D image, as ITK's
/// `SobelEdgeDetectionImageFilter`. Spacing is ignored, as in ITK.
///
/// The smoothing weights across the differenced axis are `1 2 1` in 2D; in 3D
/// they are 6 at the centre of a face, 3 at its edges, and 1 at its corners.
///
/// # Errors
///
/// If the image is not 2D or 3D.
pub fn sobel_edge_detection<T: Pixel>(image: &Image<T>) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    if !(2..=3).contains(&ndim) {
        return Err(Error::unsupported("Sobel edge detection is for 2D and 3D"));
    }
    let offsets = box_offsets(&[1; MAX_DIM][..ndim])?;
    // The weights of each axis' operator, over the 3 x 3 (x 3) box.
    let operators: Vec<Vec<f64>> = (0..ndim)
        .map(|axis| {
            offsets
                .iter()
                .map(|delta| {
                    let off_axis = (0..ndim).filter(|&a| a != axis && delta[a] != 0).count();
                    let smooth = match (ndim, off_axis) {
                        (2, 0) => 2.0,
                        (3, 0) => 6.0,
                        (3, 1) => 3.0,
                        _ => 1.0,
                    };
                    smooth * delta[axis] as f64
                })
                .collect()
        })
        .collect();
    let grid = Grid::new(geometry);
    let data = to_f64(image);
    let out = tabulate(geometry.len(), |offset| {
        let index = grid.index(offset);
        let mut sums = [0.0; MAX_DIM];
        for (k, delta) in offsets.iter().enumerate() {
            let v = data[grid.clamped(&index, delta)];
            for (sum, operator) in sums.iter_mut().zip(&operators) {
                *sum += operator[k] * v;
            }
        }
        sums.iter().map(|s| s * s).sum::<f64>().sqrt() as f32
    });
    Image::new(geometry.clone(), out)
}

/// The sum of second differences along the image axes, each divided by the
/// spacing squared if `use_image_spacing`.
fn laplacian_values(data: &[f64], geometry: &Geometry, use_image_spacing: bool) -> Vec<f64> {
    let mut total = vec![0.0; data.len()];
    for axis in 0..geometry.ndim() {
        let w = if use_image_spacing {
            geometry.spacing()[axis].powi(-2)
        } else {
            1.0
        };
        let mut second = data.to_vec();
        correlate(&mut second, geometry, axis, &[w, -2.0 * w, w]);
        for (t, s) in total.iter_mut().zip(second) {
            *t += s;
        }
    }
    total
}

fn range(data: &[f64]) -> (f64, f64) {
    data.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| {
            (low.min(v), high.max(v))
        })
}

/// Sharpens by subtracting the Laplacian, as ITK's
/// `LaplacianSharpeningImageFilter`: the Laplacian is rescaled to the range of
/// the input and subtracted from it, the result is shifted back to the input's
/// mean and kept within the input's range.
///
/// Where the Laplacian is constant nothing is subtracted.
///
/// # Errors
///
/// If memory cannot be allocated.
pub fn laplacian_sharpening<T: Pixel>(
    image: &Image<T>,
    use_image_spacing: bool,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let mut data = to_f64(image);
    let laplacian = laplacian_values(&data, geometry, use_image_spacing);
    let (low, high) = range(&data);
    let (bottom, top) = range(&laplacian);
    let count = data.len() as f64;
    let mean = data.iter().sum::<f64>() / count;
    if top > bottom {
        let scale = (high - low) / (top - bottom);
        for (v, l) in data.iter_mut().zip(laplacian) {
            *v -= (l - bottom) * scale + low;
        }
        let shift = mean - data.iter().sum::<f64>() / count;
        for v in &mut data {
            *v = (*v + shift).max(low).min(high);
        }
    }
    to_f32(geometry, &data)
}

/// Unsharp masking, as ITK's `UnsharpMaskImageFilter`: where a pixel differs
/// from its blurred value ([`smoothing_recursive_gaussian`], `sigma` in
/// millimetres, one value for all axes or one for each) by more than
/// `threshold`, the excess times `amount` is added to it. ITK's defaults are
/// `sigma` 1, `amount` 0.5, and `threshold` 0.
///
/// Integer results are rounded to nearest and saturate, as ITK's do with
/// `Clamp` on; ITK truncates them.
///
/// # Errors
///
/// If `threshold` is negative or not a number, or as
/// [`smoothing_recursive_gaussian`].
pub fn unsharp_mask<T: Pixel>(
    image: &Image<T>,
    sigma: &[f64],
    amount: f64,
    threshold: f64,
) -> Result<Image<T>> {
    if threshold.is_nan() || threshold < 0.0 {
        return Err(Error::invalid("threshold must be zero or positive"));
    }
    let blurred = smoothing_recursive_gaussian(image, sigma)?;
    let data = image
        .data()
        .iter()
        .zip(blurred.data())
        .map(|(&v, &b)| {
            let v = v.to_f64();
            let difference = v - f64::from(b);
            let excess = difference.abs() - threshold;
            T::from_f64(if excess > 0.0 {
                v + excess.copysign(difference) * amount
            } else {
                v
            })
        })
        .collect();
    Image::new(image.geometry().clone(), data)
}

/// 1 where `data` changes sign towards a face neighbour and is the closer of the
/// two to zero; of two equally close, the one with the lower index.
fn zero_crossings(data: &[f64], grid: Grid) -> Vec<u8> {
    tabulate(data.len(), |offset| {
        let (forward, back) = grid.steps(offset);
        let v = data[offset];
        let sign = |x: f64| (x > 0.0, x < 0.0);
        let crosses = |other: usize, later: bool| {
            let w = data[other];
            sign(v) != sign(w) && (v.abs() < w.abs() || (later && v.abs() == w.abs()))
        };
        u8::from(
            (0..grid.ndim)
                .any(|a| crosses(offset - back[a], false) || crosses(offset + forward[a], true)),
        )
    })
}

/// Marks the pixels where the image crosses zero, as ITK's
/// `ZeroCrossingImageFilter`: 1 where a face neighbour has another sign (zero
/// being a sign of its own) and the pixel is the closer of the two to zero, and
/// 0 elsewhere. Of two equally close the one with the lower index is marked.
///
/// # Errors
///
/// If memory cannot be allocated.
pub fn zero_crossing<T: Pixel>(image: &Image<T>) -> Result<Image<u8>> {
    let geometry = image.geometry();
    let out = zero_crossings(&to_f64(image), Grid::new(geometry));
    Image::new(geometry.clone(), out)
}

/// Gaussian smoothing as the edge detectors want it, at single precision.
fn edge_smoothing<T: Pixel>(
    image: &Image<T>,
    variance: &[f64],
    maximum_error: f64,
) -> Result<Vec<f64>> {
    let options = DiscreteGaussianOptions {
        maximum_error,
        ..DiscreteGaussianOptions::default()
    };
    Ok(to_f64(&discrete_gaussian(image, variance, &options)?))
}

/// Edges where the Laplacian of the smoothed image crosses zero, as ITK's
/// `ZeroCrossingBasedEdgeDetectionImageFilter`: [`discrete_gaussian`], the
/// Laplacian, then [`zero_crossing`]. ITK's defaults are a variance of 1 and a
/// maximum error of 0.01.
///
/// # Errors
///
/// As [`discrete_gaussian`].
pub fn zero_crossing_based_edge_detection<T: Pixel>(
    image: &Image<T>,
    variance: &[f64],
    maximum_error: f64,
) -> Result<Image<u8>> {
    let geometry = image.geometry();
    let smooth = edge_smoothing(image, variance, maximum_error)?;
    let laplacian: Vec<f64> = laplacian_values(&smooth, geometry, true)
        .into_iter()
        .map(|v| f64::from(v as f32))
        .collect();
    Image::new(
        geometry.clone(),
        zero_crossings(&laplacian, Grid::new(geometry)),
    )
}

/// The parameters of [`canny_edge_detection`]. The defaults are ITK's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CannyOptions {
    /// The variance of the Gaussian smoothing, in square millimetres.
    pub variance: f64,
    /// As [`DiscreteGaussianOptions::maximum_error`].
    pub maximum_error: f64,
    /// A weaker edge pixel is kept if it is connected to a strong one and its
    /// gradient magnitude exceeds this.
    pub lower_threshold: f64,
    /// An edge pixel is strong if its gradient magnitude exceeds this.
    pub upper_threshold: f64,
}

impl Default for CannyOptions {
    fn default() -> Self {
        Self {
            variance: 0.0,
            maximum_error: 0.01,
            lower_threshold: 0.0,
            upper_threshold: 0.0,
        }
    }
}

/// Central first differences along every axis, in pixels.
fn differences(data: &[f64], grid: &Grid, offset: usize) -> [f64; MAX_DIM] {
    let (forward, back) = grid.steps(offset);
    let mut out = [0.0; MAX_DIM];
    for (a, o) in out.iter_mut().enumerate().take(grid.ndim) {
        *o = 0.5 * (data[offset + forward[a]] - data[offset - back[a]]);
    }
    out
}

/// The second derivative of the image along its gradient, in pixels.
fn second_directional_derivative(data: &[f64], grid: &Grid, offset: usize) -> f64 {
    let (forward, back) = grid.steps(offset);
    let d = differences(data, grid, offset);
    let mut sum = 0.0;
    // 0.0001 keeps the division defined, as in ITK.
    let mut squared = 0.0001;
    for i in 0..grid.ndim {
        let second = data[offset + forward[i]] - 2.0 * data[offset] + data[offset - back[i]];
        sum += d[i] * d[i] * second;
        squared += d[i] * d[i];
        for j in i + 1..grid.ndim {
            let up = offset + forward[i];
            let down = offset - back[i];
            let mixed = 0.25
                * (data[up + forward[j]] - data[up - back[j]] - data[down + forward[j]]
                    + data[down - back[j]]);
            sum += 2.0 * d[i] * d[j] * mixed;
        }
    }
    sum / squared
}

/// Marks 1 every pixel above `upper` and every pixel above `lower` connected to
/// one through such pixels, corners included.
fn hysteresis(strength: &[f32], grid: &Grid, lower: f64, upper: f64) -> Result<Vec<u8>> {
    let neighbours: Vec<[isize; MAX_DIM]> = box_offsets(&[1; MAX_DIM][..grid.ndim])?
        .into_iter()
        .filter(|d| d.iter().any(|&v| v != 0))
        .collect();
    let mut out = vec![0u8; strength.len()];
    let mut stack = Vec::new();
    for seed in 0..strength.len() {
        if out[seed] != 0 || f64::from(strength[seed]) <= upper {
            continue;
        }
        out[seed] = 1;
        stack.push(seed);
        while let Some(at) = stack.pop() {
            let index = grid.index(at);
            for delta in &neighbours {
                let next = grid.clamped(&index, delta);
                if out[next] == 0 && f64::from(strength[next]) > lower {
                    out[next] = 1;
                    stack.push(next);
                }
            }
        }
    }
    Ok(out)
}

/// Canny's edge detector (1986), as ITK's `CannyEdgeDetectionImageFilter`:
/// Gaussian smoothing, zero crossings of the second derivative along the
/// gradient where it falls, and hysteresis thresholding of the gradient
/// magnitude. Edges are 1 and everything else 0.
///
/// As in ITK the derivatives and thresholds are per pixel, whatever the spacing;
/// only the smoothing uses it.
///
/// # Errors
///
/// As [`discrete_gaussian`], or if a threshold is not a number.
pub fn canny_edge_detection<T: Pixel>(
    image: &Image<T>,
    options: &CannyOptions,
) -> Result<Image<u8>> {
    let (lower, upper) = (options.lower_threshold, options.upper_threshold);
    if lower.is_nan() || upper.is_nan() {
        return Err(Error::invalid("a threshold is not a number"));
    }
    let geometry = image.geometry();
    let grid = Grid::new(geometry);
    let smooth = edge_smoothing(image, &[options.variance], options.maximum_error)?;
    // Single precision, as in ITK, decides which of near-equal values is zero.
    let second = tabulate(geometry.len(), |offset| {
        f64::from(second_directional_derivative(&smooth, &grid, offset) as f32)
    });
    let crossing = zero_crossings(&second, grid);
    let strength = tabulate(geometry.len(), |offset| {
        if crossing[offset] == 0 {
            return 0.0f32;
        }
        let d = differences(&smooth, &grid, offset);
        let third = differences(&second, &grid, offset);
        let magnitude = (0.0001 + d.iter().map(|v| v * v).sum::<f64>()).sqrt();
        let along: f64 = d.iter().zip(third).map(|(a, b)| a / magnitude * b).sum();
        if along <= 0.0 { magnitude as f32 } else { 0.0 }
    });
    Image::new(
        geometry.clone(),
        hysteresis(&strength, &grid, lower, upper)?,
    )
}

/// The standard deviation (divided by one less than the count) of the box of
/// `2 * radius + 1` pixels on each side, as ITK's `NoiseImageFilter`.
///
/// The result is `f32`; ITK by default returns the input type, truncating.
///
/// # Errors
///
/// If the radius is zero or the box is larger than about a million pixels.
pub fn noise<T: Pixel>(image: &Image<T>, radius: usize) -> Result<Image<f32>> {
    if radius == 0 {
        return Err(Error::invalid("radius must be at least 1"));
    }
    let geometry = image.geometry();
    let offsets = box_offsets(&[radius; MAX_DIM][..geometry.ndim()])?;
    let grid = Grid::new(geometry);
    let data = to_f64(image);
    let out = tabulate(geometry.len(), |offset| {
        let index = grid.index(offset);
        let (mut mean, mut squares) = (0.0, 0.0);
        for (k, delta) in offsets.iter().enumerate() {
            let v = data[grid.clamped(&index, delta)];
            let step = v - mean;
            mean += step / (k + 1) as f64;
            squares += step * (v - mean);
        }
        (squares / (offsets.len() - 1) as f64).sqrt() as f32
    });
    Image::new(geometry.clone(), out)
}

/// The outline of the objects of a binary image, as ITK's
/// `SimpleContourExtractorImageFilter`: 1 where the pixel is `foreground` and a
/// pixel of the box of the given radius around it is `background`, else 0.
///
/// # Errors
///
/// If the box is larger than about a million pixels.
pub fn simple_contour_extractor<T: Pixel>(
    image: &Image<T>,
    foreground: T,
    background: T,
    radius: usize,
) -> Result<Image<u8>> {
    let geometry = image.geometry();
    let offsets = box_offsets(&[radius; MAX_DIM][..geometry.ndim()])?;
    let grid = Grid::new(geometry);
    let data = image.data();
    let out = tabulate(geometry.len(), |offset| {
        let index = grid.index(offset);
        u8::from(
            data[offset] == foreground
                && offsets
                    .iter()
                    .any(|delta| data[grid.clamped(&index, delta)] == background),
        )
    });
    Image::new(geometry.clone(), out)
}
