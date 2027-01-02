//! Geodesic reconstruction and the filters built on it.
//!
//! All of these refuse images that contain NaN. Where a function takes a
//! [`Connectivity`], `Face` is ITK's `FullyConnected = false`.

use std::collections::VecDeque;

use itk_core::{Error, Image, Pixel, Result};

use crate::components::Connectivity;
use crate::morphology_grayscale::{difference, grayscale_dilate, grayscale_erode};
use crate::morphology_grid::{
    Grid, Step, buffer, check_ordered, highest, lowest, neighbor_steps, push, seed_offset,
};
use crate::morphology_kernel::FlatStructuringElement;

/// Which way a reconstruction moves the marker.
#[derive(Clone, Copy, PartialEq)]
enum Direction {
    /// Values rise towards the mask from below.
    Dilation,
    /// Values fall towards the mask from above.
    Erosion,
}

impl Direction {
    /// Whether `a` is further along than `b`.
    fn beyond<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Self::Dilation => a > b,
            Self::Erosion => a < b,
        }
    }
}

fn check_pair<T: Pixel>(marker: &Image<T>, mask: &Image<T>, direction: Direction) -> Result<()> {
    check_ordered(marker)?;
    check_ordered(mask)?;
    if !marker.geometry().same_grid(mask.geometry()) {
        return Err(Error::invalid(
            "the marker and the mask do not occupy the same physical grid",
        ));
    }
    if marker
        .data()
        .iter()
        .zip(mask.data())
        .any(|(&m, &limit)| direction.beyond(m, limit))
    {
        return Err(Error::invalid(match direction {
            Direction::Dilation => "the marker exceeds the mask somewhere",
            Direction::Erosion => "the marker is below the mask somewhere",
        }));
    }
    Ok(())
}

/// The hybrid algorithm of Vincent (1993): two raster sweeps, then a queue.
fn reconstruct<T: Pixel>(
    marker: &Image<T>,
    mask: &Image<T>,
    connectivity: Connectivity,
    direction: Direction,
) -> Result<Image<T>> {
    check_pair(marker, mask, direction)?;
    let grid = Grid::new(mask.geometry());
    let steps = neighbor_steps(grid.ndim, connectivity);
    // The first half of the neighbours come before the pixel in raster order.
    let (before, after) = steps.split_at(steps.len() / 2);
    let limit = mask.data();
    let mut out = buffer(grid.len, T::default())?;
    out.copy_from_slice(marker.data());

    let spread = |out: &[T], p: usize, side: &[Step]| {
        let mut value = out[p];
        grid.neighbors(p, side, |q| {
            if direction.beyond(out[q], value) {
                value = out[q];
            }
        });
        if direction.beyond(value, limit[p]) {
            limit[p]
        } else {
            value
        }
    };
    for p in 0..grid.len {
        out[p] = spread(&out, p, before);
    }
    let mut queue = VecDeque::new();
    for p in (0..grid.len).rev() {
        out[p] = spread(&out, p, after);
        let mut unfinished = false;
        grid.neighbors(p, after, |q| {
            unfinished |= direction.beyond(out[p], out[q]) && direction.beyond(limit[q], out[q]);
        });
        if unfinished {
            queue
                .try_reserve(1)
                .map_err(|_| Error::invalid("out of memory"))?;
            queue.push_back(p);
        }
    }
    while let Some(p) = queue.pop_front() {
        let index = grid.index(p);
        for step in &steps {
            let Some(q) = grid.step(&index, step) else {
                continue;
            };
            if direction.beyond(out[p], out[q]) && out[q] != limit[q] {
                out[q] = if direction.beyond(out[p], limit[q]) {
                    limit[q]
                } else {
                    out[p]
                };
                queue
                    .try_reserve(1)
                    .map_err(|_| Error::invalid("out of memory"))?;
                queue.push_back(q);
            }
        }
    }
    Image::new(mask.geometry().clone(), out)
}

/// Dilates the marker, never above the mask, until nothing changes (ITK's
/// `ReconstructionByDilationImageFilter`).
///
/// # Errors
///
/// If the images occupy different grids, the marker exceeds the mask anywhere,
/// either contains NaN, or memory runs out.
pub fn reconstruction_by_dilation<T: Pixel>(
    marker: &Image<T>,
    mask: &Image<T>,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    reconstruct(marker, mask, connectivity, Direction::Dilation)
}

/// Erodes the marker, never below the mask, until nothing changes (ITK's
/// `ReconstructionByErosionImageFilter`).
///
/// # Errors
///
/// If the images occupy different grids, the marker is below the mask anywhere,
/// either contains NaN, or memory runs out.
pub fn reconstruction_by_erosion<T: Pixel>(
    marker: &Image<T>,
    mask: &Image<T>,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    reconstruct(marker, mask, connectivity, Direction::Erosion)
}

fn geodesic<T: Pixel>(
    marker: &Image<T>,
    mask: &Image<T>,
    connectivity: Connectivity,
    direction: Direction,
) -> Result<Image<T>> {
    check_pair(marker, mask, direction)?;
    let grid = Grid::new(mask.geometry());
    let steps = neighbor_steps(grid.ndim, connectivity);
    let mut out = buffer(grid.len, T::default())?;
    for (p, o) in out.iter_mut().enumerate() {
        let mut value = marker.data()[p];
        grid.neighbors(p, &steps, |q| {
            if direction.beyond(marker.data()[q], value) {
                value = marker.data()[q];
            }
        });
        let limit = mask.data()[p];
        *o = if direction.beyond(value, limit) {
            limit
        } else {
            value
        };
    }
    Image::new(mask.geometry().clone(), out)
}

/// One step of geodesic dilation: each pixel takes the largest of itself and
/// its neighbours, but no more than the mask (ITK's
/// `GrayscaleGeodesicDilateImageFilter` with `RunOneIteration` on). Run to
/// convergence it is [`reconstruction_by_dilation`].
///
/// With [`Connectivity::Full`], ITK's filter leaves a pixel out of its own
/// neighbourhood, so neither its single step nor its converged result (its
/// default) matches. This one always includes the pixel.
///
/// # Errors
///
/// As [`reconstruction_by_dilation`].
pub fn grayscale_geodesic_dilate<T: Pixel>(
    marker: &Image<T>,
    mask: &Image<T>,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    geodesic(marker, mask, connectivity, Direction::Dilation)
}

/// One step of geodesic erosion (ITK's `GrayscaleGeodesicErodeImageFilter`
/// with `RunOneIteration` on). Run to convergence it is
/// [`reconstruction_by_erosion`]. ITK differs with full connectivity, as
/// described for [`grayscale_geodesic_dilate`].
///
/// # Errors
///
/// As [`reconstruction_by_erosion`].
pub fn grayscale_geodesic_erode<T: Pixel>(
    marker: &Image<T>,
    mask: &Image<T>,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    geodesic(marker, mask, connectivity, Direction::Erosion)
}

/// An image that equals `image` where `keep` says so and `other` elsewhere.
fn marker_of<T: Pixel>(
    image: &Image<T>,
    other: T,
    keep: impl Fn(usize) -> bool,
) -> Result<Image<T>> {
    let mut data = buffer(image.geometry().len(), other)?;
    for (p, o) in data.iter_mut().enumerate() {
        if keep(p) {
            *o = image.data()[p];
        }
    }
    Image::new(image.geometry().clone(), data)
}

/// Raises every dark region that does not reach the image border to the level of
/// its rim (ITK's `GrayscaleFillholeImageFilter`).
///
/// # Errors
///
/// If the image contains NaN or memory runs out.
pub fn grayscale_fillhole<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    check_ordered(image)?;
    let grid = Grid::new(image.geometry());
    let top = image
        .data()
        .iter()
        .fold(lowest::<T>(), |a, &b| if b > a { b } else { a });
    let marker = marker_of(image, top, |p| grid.on_border(p))?;
    reconstruction_by_erosion(&marker, image, connectivity)
}

/// Lowers every bright region that does not reach the image border (ITK's
/// `GrayscaleGrindPeakImageFilter`).
///
/// # Errors
///
/// As [`grayscale_fillhole`].
pub fn grayscale_grind_peak<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    check_ordered(image)?;
    let grid = Grid::new(image.geometry());
    let bottom = image
        .data()
        .iter()
        .fold(highest::<T>(), |a, &b| if b < a { b } else { a });
    let marker = marker_of(image, bottom, |p| grid.on_border(p))?;
    reconstruction_by_dilation(&marker, image, connectivity)
}

/// The image with `h` added to every pixel, saturating in the pixel type.
fn shifted<T: Pixel>(image: &Image<T>, h: f64, sign: f64) -> Result<Image<T>> {
    let integral = !matches!(T::TYPE, itk_core::PixelType::F32 | itk_core::PixelType::F64);
    if !(h >= 0.0 && h.is_finite()) || (integral && h.fract() != 0.0) {
        return Err(Error::invalid(format!(
            "the height {h} must be zero or positive, and whole for integer pixels"
        )));
    }
    check_ordered(image)?;
    // The height is a value of the pixel type, as in ITK.
    let h = if integral { h } else { T::from_f64(h).to_f64() };
    Ok(image.map(|v| T::from_f64(v.to_f64() + sign * h)))
}

/// Removes bright peaks lower than `h` above their surroundings, and lowers
/// the others by `h` (ITK's `HMaximaImageFilter`).
///
/// # Errors
///
/// If `h` is negative, not finite, or fractional for an integer image, the
/// image contains NaN, or memory runs out.
pub fn h_maxima<T: Pixel>(
    image: &Image<T>,
    h: f64,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    reconstruction_by_dilation(&shifted(image, h, -1.0)?, image, connectivity)
}

/// Removes dark pits shallower than `h`, and raises the others by `h` (ITK's
/// `HMinimaImageFilter`).
///
/// # Errors
///
/// As [`h_maxima`].
pub fn h_minima<T: Pixel>(
    image: &Image<T>,
    h: f64,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    reconstruction_by_erosion(&shifted(image, h, 1.0)?, image, connectivity)
}

/// The image minus its [`h_maxima`]: the tops of the peaks (ITK's
/// `HConvexImageFilter`).
///
/// # Errors
///
/// As [`h_maxima`].
pub fn h_convex<T: Pixel>(
    image: &Image<T>,
    h: f64,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    difference(image, &h_maxima(image, h, connectivity)?)
}

/// The [`h_minima`] of the image minus the image: the bottoms of the pits
/// (ITK's `HConcaveImageFilter`).
///
/// # Errors
///
/// As [`h_maxima`].
pub fn h_concave<T: Pixel>(
    image: &Image<T>,
    h: f64,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    difference(&h_minima(image, h, connectivity)?, image)
}

fn by_reconstruction<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    connectivity: Connectivity,
    preserve_intensities: bool,
    direction: Direction,
) -> Result<Image<T>> {
    let start = match direction {
        Direction::Dilation => grayscale_erode(image, kernel)?,
        Direction::Erosion => grayscale_dilate(image, kernel)?,
    };
    let out = reconstruct(&start, image, connectivity, direction)?;
    if !preserve_intensities {
        return Ok(out);
    }
    let other = match direction {
        Direction::Dilation => lowest::<T>(),
        Direction::Erosion => highest::<T>(),
    };
    let marker = marker_of(image, other, |p| start.data()[p] == out.data()[p])?;
    reconstruct(&marker, image, connectivity, direction)
}

/// Erosion followed by reconstruction by dilation under the image: removes
/// bright objects that the element does not fit in, and keeps the shape of the
/// others (ITK's `OpeningByReconstructionImageFilter`).
///
/// `preserve_intensities` is ITK's `PreserveIntensities`: a second
/// reconstruction restores the original values of the objects kept.
///
/// # Errors
///
/// If the element's number of axes differs from the image's, the image
/// contains NaN, or memory runs out.
pub fn opening_by_reconstruction<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    connectivity: Connectivity,
    preserve_intensities: bool,
) -> Result<Image<T>> {
    by_reconstruction(
        image,
        kernel,
        connectivity,
        preserve_intensities,
        Direction::Dilation,
    )
}

/// Dilation followed by reconstruction by erosion above the image (ITK's
/// `ClosingByReconstructionImageFilter`), the dual of
/// [`opening_by_reconstruction`].
///
/// # Errors
///
/// As [`opening_by_reconstruction`].
pub fn closing_by_reconstruction<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    connectivity: Connectivity,
    preserve_intensities: bool,
) -> Result<Image<T>> {
    by_reconstruction(
        image,
        kernel,
        connectivity,
        preserve_intensities,
        Direction::Erosion,
    )
}

/// Keeps the bright structure that holds the seed and flattens other peaks
/// (ITK's `GrayscaleConnectedOpeningImageFilter`).
///
/// # Errors
///
/// If the seed is outside the image, the image contains NaN, or memory runs
/// out.
pub fn grayscale_connected_opening<T: Pixel>(
    image: &Image<T>,
    seed: &[usize],
    connectivity: Connectivity,
) -> Result<Image<T>> {
    check_ordered(image)?;
    let seed = seed_offset(image.geometry(), seed)?;
    let bottom = image
        .data()
        .iter()
        .fold(highest::<T>(), |a, &b| if b < a { b } else { a });
    let marker = marker_of(image, bottom, |p| p == seed)?;
    reconstruction_by_dilation(&marker, image, connectivity)
}

/// Keeps the dark structure that holds the seed and fills other pits (ITK's
/// `GrayscaleConnectedClosingImageFilter`).
///
/// # Errors
///
/// As [`grayscale_connected_opening`].
pub fn grayscale_connected_closing<T: Pixel>(
    image: &Image<T>,
    seed: &[usize],
    connectivity: Connectivity,
) -> Result<Image<T>> {
    check_ordered(image)?;
    let seed = seed_offset(image.geometry(), seed)?;
    let top = image
        .data()
        .iter()
        .fold(lowest::<T>(), |a, &b| if b > a { b } else { a });
    let marker = marker_of(image, top, |p| p == seed)?;
    reconstruction_by_erosion(&marker, image, connectivity)
}

/// Hysteresis thresholding (ITK's `DoubleThresholdImageFilter`): the pixels in
/// `[t1, t4]` that are connected, through pixels in that range, to a pixel in
/// `[t2, t3]`. The mask holds 1 where ITK writes its `InsideValue`.
///
/// # Errors
///
/// Unless `t1 <= t2 <= t3 <= t4`, or if memory runs out.
pub fn double_threshold<T: Pixel>(
    image: &Image<T>,
    thresholds: [f64; 4],
    connectivity: Connectivity,
) -> Result<Image<u8>> {
    let [t1, t2, t3, t4] = thresholds;
    if !(t1 <= t2 && t2 <= t3 && t3 <= t4) {
        return Err(Error::invalid(format!(
            "thresholds {thresholds:?} must be in ascending order"
        )));
    }
    let within = |low: f64, high: f64| image.map(|v| u8::from((low..=high).contains(&v.to_f64())));
    reconstruction_by_dilation(&within(t2, t3), &within(t1, t4), connectivity)
}

/// The pixels of the flat zones that have no neighbour beyond them, and whether
/// the whole image is one flat zone.
fn extrema<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
    direction: Direction,
) -> Result<(Vec<u8>, bool)> {
    check_ordered(image)?;
    let grid = Grid::new(image.geometry());
    let steps = neighbor_steps(grid.ndim, connectivity);
    let data = image.data();
    let flat = data.iter().all(|&v| v == data[0]);
    let mut out = buffer(grid.len, 1u8)?;
    let mut stack = Vec::new();
    for seed in 0..grid.len {
        if out[seed] == 0 {
            continue;
        }
        let mut beaten = false;
        grid.neighbors(seed, &steps, |q| {
            beaten |= direction.beyond(data[q], data[seed]);
        });
        if !beaten {
            continue;
        }
        out[seed] = 0;
        stack.push(seed);
        while let Some(p) = stack.pop() {
            let index = grid.index(p);
            for step in &steps {
                if let Some(q) = grid.step(&index, step)
                    && out[q] != 0
                    && data[q] == data[seed]
                {
                    out[q] = 0;
                    push(&mut stack, q)?;
                }
            }
        }
    }
    Ok((out, flat))
}

fn regional<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
    flat_is_extremum: bool,
    direction: Direction,
) -> Result<Image<u8>> {
    let (mut mask, flat) = extrema(image, connectivity, direction)?;
    if flat && !flat_is_extremum {
        mask.fill(0);
    }
    Image::new(image.geometry().clone(), mask)
}

/// A mask of the regional maxima: flat zones with no higher neighbour (ITK's
/// `RegionalMaximaImageFilter`). The mask holds 1 where ITK writes its
/// `ForegroundValue`. `flat_is_maxima` (ITK's default is on) says what a
/// constant image is.
///
/// # Errors
///
/// If the image contains NaN or memory runs out.
pub fn regional_maxima<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
    flat_is_maxima: bool,
) -> Result<Image<u8>> {
    regional(image, connectivity, flat_is_maxima, Direction::Dilation)
}

/// A mask of the regional minima (ITK's `RegionalMinimaImageFilter`).
///
/// # Errors
///
/// As [`regional_maxima`].
pub fn regional_minima<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
    flat_is_minima: bool,
) -> Result<Image<u8>> {
    regional(image, connectivity, flat_is_minima, Direction::Erosion)
}

fn valued<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
    direction: Direction,
    other: T,
) -> Result<Image<T>> {
    let (mask, _) = extrema(image, connectivity, direction)?;
    marker_of(image, other, |p| mask[p] != 0)
}

/// The regional maxima with their values; every other pixel is the smallest
/// value of the type (ITK's `ValuedRegionalMaximaImageFilter`).
///
/// # Errors
///
/// As [`regional_maxima`].
pub fn valued_regional_maxima<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    valued(image, connectivity, Direction::Dilation, lowest::<T>())
}

/// The regional minima with their values; every other pixel is the largest
/// value of the type (ITK's `ValuedRegionalMinimaImageFilter`).
///
/// # Errors
///
/// As [`regional_maxima`].
pub fn valued_regional_minima<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
) -> Result<Image<T>> {
    valued(image, connectivity, Direction::Erosion, highest::<T>())
}
