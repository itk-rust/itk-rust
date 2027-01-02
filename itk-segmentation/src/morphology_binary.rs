//! Morphology of one object in an image, marked by a foreground value.
//!
//! [`dilate`](crate::dilate) and its companions work on whole masks with an
//! isotropic box or ball. These take any [`FlatStructuringElement`] and leave
//! other values in the image alone, as ITK's binary filters do.

use itk_core::{Image, Pixel, Result};

use crate::components::Connectivity;
use crate::morphology_grayscale::{cropped, padded};
use crate::morphology_grid::buffer;
use crate::morphology_kernel::FlatStructuringElement;
use crate::morphology_labels::connected_component;

/// 1 where the image holds `value`, 0 elsewhere.
fn holding<T: Pixel>(image: &Image<T>, value: T) -> Image<u8> {
    image.map(|v| u8::from(v == value))
}

fn grown(set: &Image<u8>, kernel: &FlatStructuringElement) -> Result<Vec<u8>> {
    kernel.extreme(set, 0, |a, b| a > b)
}

/// Pixels past the border count as members of the set.
fn shrunk(set: &Image<u8>, kernel: &FlatStructuringElement) -> Result<Vec<u8>> {
    kernel.extreme(set, 1, |a, b| a < b)
}

/// The image with each pixel replaced by `f(value, in_set)`.
fn paint<T: Pixel>(image: &Image<T>, set: &[u8], f: impl Fn(T, bool) -> T) -> Result<Image<T>> {
    let mut data = buffer(set.len(), T::default())?;
    for ((out, &v), &s) in data.iter_mut().zip(image.data()).zip(set) {
        *out = f(v, s != 0);
    }
    Image::new(image.geometry().clone(), data)
}

/// Grows the pixels equal to `foreground` over whatever the element reaches
/// (ITK's `BinaryDilateImageFilter`). Other pixels keep their values.
///
/// # Errors
///
/// If the element's number of axes differs from the image's, or memory runs
/// out.
pub fn binary_dilate<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    foreground: T,
) -> Result<Image<T>> {
    let set = grown(&holding(image, foreground), kernel)?;
    paint(image, &set, |v, inside| if inside { foreground } else { v })
}

/// Shrinks the pixels equal to `foreground`, setting those removed to
/// `background` (ITK's `BinaryErodeImageFilter`). Other pixels keep their
/// values. Pixels past the border count as foreground.
///
/// # Errors
///
/// As [`binary_dilate`].
pub fn binary_erode<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    foreground: T,
    background: T,
) -> Result<Image<T>> {
    let set = shrunk(&holding(image, foreground), kernel)?;
    paint(image, &set, |v, inside| {
        if inside {
            foreground
        } else if v == foreground {
            background
        } else {
            v
        }
    })
}

/// [`binary_erode`] then [`binary_dilate`] (ITK's
/// `BinaryMorphologicalOpeningImageFilter`).
///
/// # Errors
///
/// As [`binary_dilate`].
pub fn binary_morphological_opening<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    foreground: T,
    background: T,
) -> Result<Image<T>> {
    let eroded = binary_erode(image, kernel, foreground, background)?;
    binary_dilate(&eroded, kernel, foreground)
}

/// Dilation then erosion of the pixels equal to `foreground` (ITK's
/// `BinaryMorphologicalClosingImageFilter` with its default `SafeBorder`).
/// Pixels gained become `foreground`; all others keep their values.
///
/// # Errors
///
/// As [`binary_dilate`].
pub fn binary_morphological_closing<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    foreground: T,
) -> Result<Image<T>> {
    kernel.check_dimension(image.geometry().ndim())?;
    let margin = kernel.radius();
    let wide = padded(&holding(image, foreground), margin, 0)?;
    let dilated = Image::new(wide.geometry().clone(), grown(&wide, kernel)?)?;
    let closed = Image::new(wide.geometry().clone(), shrunk(&dilated, kernel)?)?;
    let set = cropped(&closed, margin, image.geometry())?;
    paint(
        image,
        set.data(),
        |v, inside| {
            if inside { foreground } else { v }
        },
    )
}

/// For each pixel of `set`, whether its connected object holds a pixel of
/// `marker`.
fn touched(set: &Image<u8>, marker: &[u8], connectivity: Connectivity) -> Result<Vec<u8>> {
    let objects = connected_component(set, connectivity)?;
    let mut keep = buffer(objects.count + 1, 0u8)?;
    for (&label, &m) in objects.labels.data().iter().zip(marker) {
        if m != 0 {
            keep[label as usize] = 1;
        }
    }
    keep[0] = 0;
    let mut out = buffer(marker.len(), 0u8)?;
    for (o, &label) in out.iter_mut().zip(objects.labels.data()) {
        *o = keep[label as usize];
    }
    Ok(out)
}

/// Keeps, whole, the foreground objects in which the element fits, and sets the
/// others to `background` (ITK's
/// `BinaryOpeningByReconstructionImageFilter`).
///
/// # Errors
///
/// As [`binary_dilate`].
pub fn binary_opening_by_reconstruction<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    connectivity: Connectivity,
    foreground: T,
    background: T,
) -> Result<Image<T>> {
    let set = holding(image, foreground);
    let kept = touched(&set, &shrunk(&set, kernel)?, connectivity)?;
    paint(image, &kept, |v, inside| {
        if v == foreground && !inside {
            background
        } else {
            v
        }
    })
}

/// Fills the holes and gaps that dilation by the element closes completely
/// (ITK's `BinaryClosingByReconstructionImageFilter`): background regions with
/// no pixel left after the dilation become `foreground`.
///
/// # Errors
///
/// As [`binary_dilate`].
pub fn binary_closing_by_reconstruction<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
    connectivity: Connectivity,
    foreground: T,
) -> Result<Image<T>> {
    let set = holding(image, foreground);
    let outside = set.map(|s| u8::from(s == 0));
    let mut left = grown(&set, kernel)?;
    for l in &mut left {
        *l = u8::from(*l == 0);
    }
    let kept = touched(&outside, &left, connectivity)?;
    paint(
        image,
        &kept,
        |v, background| {
            if background { v } else { foreground }
        },
    )
}

/// The eight neighbours of a pixel of a 2D image, clockwise from the one before
/// it along axis 1. Past the border the edge pixel repeats.
fn ring(size: [usize; 2], data: &[u8], offset: usize) -> [u8; 8] {
    let [width, height] = size;
    let (x, y) = (offset % width, offset / width);
    let (west, east) = (x.saturating_sub(1), (x + 1).min(width - 1));
    let (north, south) = (y.saturating_sub(1), (y + 1).min(height - 1));
    [
        (x, north),
        (east, north),
        (east, y),
        (east, south),
        (x, south),
        (west, south),
        (west, y),
        (west, north),
    ]
    .map(|(i, j)| data[j * width + i])
}

fn two_dimensional<T: Pixel>(image: &Image<T>) -> Result<[usize; 2]> {
    match image.geometry().size() {
        &[width, height] => Ok([width, height]),
        _ => Err(itk_core::Error::unsupported(
            "thinning and pruning need a 2D image, as in ITK",
        )),
    }
}

/// Thins the non-zero region of a 2D image to lines one pixel wide, returned as
/// a mask of 0 and 1 (ITK's `BinaryThinningImageFilter`, after Gonzalez and
/// Woods).
///
/// Each pass has four sub-steps. A sub-step removes at once every pixel with 2
/// to 6 neighbours in one run, provided that (1) the neighbours after it along
/// both axes are not both set; (2) the neighbours before it along both axes are
/// both clear; (3) those two are not both set; (4) the two after it are both
/// clear. Passes repeat until one removes nothing. This reproduces ITK's
/// output, which differs from the two-step textbook method.
///
/// # Errors
///
/// If the image is not 2D or memory runs out.
pub fn binary_thinning<T: Pixel>(image: &Image<T>) -> Result<Image<u8>> {
    let size = two_dimensional(image)?;
    let mut data = buffer(image.geometry().len(), 0u8)?;
    for (out, &v) in data.iter_mut().zip(image.data()) {
        *out = u8::from(v != T::default());
    }
    let mut removed = buffer(data.len(), false)?;
    loop {
        let mut changed = false;
        for step in 0..4 {
            for (p, remove) in removed.iter_mut().enumerate() {
                *remove = false;
                if data[p] == 0 {
                    continue;
                }
                let n = ring(size, &data, p);
                let count: u8 = n.iter().sum();
                let runs = (0..8).filter(|&i| n[i] == 0 && n[(i + 1) % 8] == 1).count();
                let [north, _, east, _, south, _, west, _] = n.map(|v| v != 0);
                *remove = (2..=6).contains(&count)
                    && runs == 1
                    && match step {
                        0 => !(east && south),
                        1 => !north && !west,
                        2 => !(north && west),
                        _ => !east && !south,
                    };
            }
            for (v, &remove) in data.iter_mut().zip(&removed) {
                if remove {
                    *v = 0;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    Image::new(image.geometry().clone(), data)
}

/// Removes spurs from a thinned 2D image: `iterations` times, scanning in
/// raster order, a pixel with fewer than two of its eight neighbours set is
/// cleared at once (ITK's `BinaryPruningImageFilter`, whose default is 3).
/// Pixels that are kept keep their values.
///
/// ITK adds up the neighbours' values, so it only prunes images of 0 and 1;
/// this counts the non-zero neighbours, which agrees for those.
///
/// # Errors
///
/// If the image is not 2D or memory runs out.
pub fn binary_pruning<T: Pixel>(image: &Image<T>, iterations: usize) -> Result<Image<T>> {
    let size = two_dimensional(image)?;
    let mut set = buffer(image.geometry().len(), 0u8)?;
    for (out, &v) in set.iter_mut().zip(image.data()) {
        *out = u8::from(v != T::default());
    }
    for _ in 0..iterations {
        let mut changed = false;
        for p in 0..set.len() {
            if set[p] != 0 && ring(size, &set, p).iter().sum::<u8>() < 2 {
                set[p] = 0;
                changed = true;
            }
        }
        // Once a pass removes nothing, no later one will.
        if !changed {
            break;
        }
    }
    paint(image, &set, |v, keep| if keep { v } else { T::default() })
}
