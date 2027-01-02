//! Distances between two binary images: Hausdorff and contour mean distances.
//!
//! Both images must occupy the same grid, and every non-zero pixel is
//! foreground. Distances are between pixel centres, in millimetres unless
//! `use_image_spacing` is off. With spacing, the axes must be perpendicular
//! unit vectors.

use itk_core::{Error, Image, Pixel, Result};

use crate::distance_lines::distance_spacing;
use crate::distance_map::{contour, nearest_sites};

/// The outputs of [`hausdorff_distance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hausdorff {
    /// The largest distance (`HausdorffDistance`).
    pub distance: f64,
    /// The mean distance (`AverageHausdorffDistance`).
    pub average: f64,
}

fn foreground<T: Pixel, U: Pixel>(a: &Image<T>, b: &Image<U>) -> Result<(Vec<bool>, Vec<bool>)> {
    if !a.geometry().same_grid(b.geometry()) {
        return Err(Error::invalid("the two images do not occupy the same grid"));
    }
    let first: Vec<bool> = a.data().iter().map(|&v| v != T::default()).collect();
    let second: Vec<bool> = b.data().iter().map(|&v| v != U::default()).collect();
    for (name, set) in [("first", &first), ("second", &second)] {
        if !set.iter().any(|&v| v) {
            return Err(Error::invalid(format!(
                "the {name} image has no foreground"
            )));
        }
    }
    Ok((first, second))
}

/// The distances from the foreground of `a` to the foreground of `b` (ITK's
/// `DirectedHausdorffDistanceImageFilter`): a pixel of `a` inside `b` is at
/// distance zero.
///
/// # Errors
///
/// If the grids differ or either image has no foreground. ITK returns about
/// `1.3e154` when the second is empty.
pub fn directed_hausdorff_distance<T: Pixel, U: Pixel>(
    a: &Image<T>,
    b: &Image<U>,
    use_image_spacing: bool,
) -> Result<Hausdorff> {
    let (first, second) = foreground(a, b)?;
    let geometry = a.geometry();
    let spacing = distance_spacing(geometry, use_image_spacing)?;
    let nearest = nearest_sites(geometry, spacing, |o| second[o]);
    let mut largest = 0.0f64;
    let mut sum = 0.0;
    let mut count = 0u64;
    for (n, _) in nearest.iter().zip(&first).filter(|(_, f)| **f) {
        let d = n.squared.sqrt();
        largest = largest.max(d);
        sum += d;
        count += 1;
    }
    Ok(Hausdorff {
        distance: largest,
        average: sum / count as f64,
    })
}

/// The Hausdorff distance (ITK's `HausdorffDistanceImageFilter`): the larger of
/// the two directed distances, and the mean of the two directed averages.
///
/// # Errors
///
/// As [`directed_hausdorff_distance`].
pub fn hausdorff_distance<T: Pixel, U: Pixel>(
    a: &Image<T>,
    b: &Image<U>,
    use_image_spacing: bool,
) -> Result<Hausdorff> {
    let ab = directed_hausdorff_distance(a, b, use_image_spacing)?;
    let ba = directed_hausdorff_distance(b, a, use_image_spacing)?;
    Ok(Hausdorff {
        distance: ab.distance.max(ba.distance),
        average: (ab.average + ba.average) / 2.0,
    })
}

/// The mean distance from the contour of `a` to the contour of `b` (ITK's
/// `ContourDirectedMeanDistanceImageFilter`). A contour is the foreground
/// pixels that touch background by a face, edge, or corner; the edge of the
/// image is not background.
///
/// # Errors
///
/// If the grids differ, or either image has no contour because it is empty or
/// entirely foreground. ITK returns zero or about `1.3e154` in those cases.
pub fn contour_directed_mean_distance<T: Pixel, U: Pixel>(
    a: &Image<T>,
    b: &Image<U>,
    use_image_spacing: bool,
) -> Result<f64> {
    let (first, second) = foreground(a, b)?;
    let geometry = a.geometry();
    let spacing = distance_spacing(geometry, use_image_spacing)?;
    let from = contour(geometry, &first);
    let to = contour(geometry, &second);
    if !from.iter().any(|&v| v) || !to.iter().any(|&v| v) {
        return Err(Error::invalid("an image without background has no contour"));
    }
    let nearest = nearest_sites(geometry, spacing, |o| to[o]);
    let (sum, count) = nearest
        .iter()
        .zip(&from)
        .filter(|(_, f)| **f)
        .fold((0.0, 0u64), |(s, c), (n, _)| (s + n.squared.sqrt(), c + 1));
    Ok(sum / count as f64)
}

/// The larger of the two directed contour mean distances (ITK's
/// `ContourMeanDistanceImageFilter`).
///
/// # Errors
///
/// As [`contour_directed_mean_distance`].
pub fn contour_mean_distance<T: Pixel, U: Pixel>(
    a: &Image<T>,
    b: &Image<U>,
    use_image_spacing: bool,
) -> Result<f64> {
    let ab = contour_directed_mean_distance(a, b, use_image_spacing)?;
    let ba = contour_directed_mean_distance(b, a, use_image_spacing)?;
    Ok(ab.max(ba))
}
